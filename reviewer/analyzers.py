"""Specialized multimodal review passes, VLM client adapters, and critic/deduplication pass."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reviewer.env import load_dotenv_if_present
from reviewer.schema import (
    AudioAnalysisResult,
    CandidateIssue,
    DecompositionResult,
    IssueCategory,
    IssueSeverity,
    PassTelemetry,
    ReviewIssue,
    ShotInfo,
    TranscriptSegment,
    format_timecode,
    normalize_category,
    normalize_severity,
)

logger = logging.getLogger(__name__)

try:
    import requests  # type: ignore
except ImportError:  # pragma: no cover
    requests = None  # type: ignore


# Approximate per-1M token pricing (USD) for cost telemetry
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-3.7-flash": (0.30, 2.50),
    "gemini-3.6-flash": (0.30, 2.50),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-flash-latest": (0.30, 2.50),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-3.1-pro-preview": (1.25, 10.00),
    "gemini-pro-latest": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
}

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


def estimate_token_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call from input/output token counts."""
    key = model.lower()
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(key, (0.50, 2.00))
    for known, rates in MODEL_PRICING_PER_1M.items():
        if key.startswith(known):
            in_rate, out_rate = rates
            break
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


def extract_json_payload(text: str) -> Any:
    """Robustly extract a JSON object or array from model output text."""
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Look inside fenced ```json ... ``` blocks
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Fallback: locate first outermost { ... } or [ ... ]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = stripped.find(open_ch)
        end = stripped.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(stripped[start : end + 1])
            except json.JSONDecodeError:
                continue
    return {}


@dataclass
class ModelResponse:
    """Standardized response and cost/latency telemetry from a VLM call."""

    text: str
    parsed_json: Any
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    model: str = "offline"


class VisionLanguageClient(ABC):
    """Protocol for multimodal vision/audio/video/text LLM clients."""

    provider_name: str = "base"
    model_name: str = "unknown"
    supports_audio: bool = False
    supports_video: bool = False
    is_offline: bool = False

    @abstractmethod
    def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[str] | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse:
        """Run a multimodal JSON analysis call."""

    def analyze_video(
        self,
        system_prompt: str,
        user_prompt: str,
        video_path: str,
        *,
        video_fps: float = 1.5,
        images: list[str] | None = None,
        thinking_budget: int | None = None,
    ) -> ModelResponse:
        """Run a native video+audio multimodal JSON analysis call."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support native video ingestion")


class OfflineHeuristicClient(VisionLanguageClient):
    """Zero-network client used for offline/heuristic runs and deterministic tests."""

    provider_name = "offline"
    model_name = "heuristic-v1"
    supports_audio = False
    is_offline = True

    def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[str] | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse:
        return ModelResponse(
            text='{"issues": []}',
            parsed_json={"issues": []},
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            elapsed_seconds=0.0,
            model=self.model_name,
        )


class GeminiClient(VisionLanguageClient):
    """Google Gemini multimodal client (native video + audio + images) with inline & Files API support."""

    provider_name = "gemini"
    supports_audio = True
    supports_video = True
    is_offline = False

    INLINE_MEDIA_LIMIT_BYTES = 14 * 1024 * 1024  # 14 MB safe threshold for inline base64

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_GEMINI_MODEL) -> None:
        load_dotenv_if_present()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        self.model_name = model

    def _upload_file_api(self, file_path: Path, mime_type: str) -> tuple[str, str]:
        """Upload a media file via Gemini Files API and wait until ACTIVE. Returns (file_uri, file_name)."""
        assert requests is not None
        raw_bytes = file_path.read_bytes()
        init_url = "https://generativelanguage.googleapis.com/upload/v1beta/files"
        init_headers = {
            "x-goog-api-key": self.api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(raw_bytes)),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        }
        init_resp = requests.post(
            init_url,
            headers=init_headers,
            json={"file": {"display_name": file_path.name}},
            timeout=60,
        )
        init_resp.raise_for_status()
        upload_url = init_resp.headers.get("X-Goog-Upload-URL") or init_resp.headers.get("x-goog-upload-url")
        if not upload_url:
            raise RuntimeError("Gemini Files API did not return X-Goog-Upload-URL")

        up_resp = requests.post(
            upload_url,
            headers={
                "Content-Length": str(len(raw_bytes)),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            data=raw_bytes,
            timeout=180,
        )
        up_resp.raise_for_status()
        file_obj = up_resp.json().get("file", {})
        file_name = str(file_obj.get("name", ""))
        file_uri = str(file_obj.get("uri", ""))
        state = str(file_obj.get("state", "ACTIVE"))

        deadline = time.monotonic() + 120.0
        while state == "PROCESSING" and time.monotonic() < deadline:
            time.sleep(1.5)
            poll = requests.get(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}",
                headers={"x-goog-api-key": self.api_key},
                timeout=30,
            )
            poll.raise_for_status()
            info = poll.json()
            state = str(info.get("state", "ACTIVE"))
            file_uri = str(info.get("uri", file_uri))
            if state == "FAILED":
                raise RuntimeError(f"Gemini Files API processing failed for {file_path.name}")

        if not file_uri:
            raise RuntimeError(f"Gemini Files API returned empty URI for {file_path.name}")
        return file_uri, file_name

    def _delete_file_api(self, file_name: str) -> None:
        if not file_name or requests is None:
            return
        try:
            requests.delete(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}",
                headers={"x-goog-api-key": self.api_key},
                timeout=20,
            )
        except Exception:
            pass

    def _post_generate_content(
        self,
        system_prompt: str,
        parts: list[dict[str, Any]],
        *,
        thinking_budget: int | None = 1024,
        max_output_tokens: int = 8192,
        temperature: float = 0.15,
        media_resolution: str | None = None,
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY must be set for GeminiClient")
        if requests is None:
            raise RuntimeError("requests package is required for GeminiClient")

        t0 = time.monotonic()
        active_model = self.model_name
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        }
        if media_resolution:
            gen_cfg["mediaResolution"] = media_resolution
        if thinking_budget is not None and "flash-lite" not in active_model.lower():
            gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        last_exc: Exception | None = None
        data: dict[str, Any] = {}
        for attempt in range(5):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{active_model}:generateContent"
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=240)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    # On persistent 429 against a preview/Pro model, gracefully fall back to Flash
                    if resp.status_code == 429 and attempt >= 2 and active_model != DEFAULT_GEMINI_MODEL:
                        logger.warning(
                            "Gemini %s rate-limited (HTTP 429); falling back to %s for resilience.",
                            active_model,
                            DEFAULT_GEMINI_MODEL,
                        )
                        active_model = DEFAULT_GEMINI_MODEL
                        time.sleep(2.0)
                        continue
                    if attempt < 4:
                        wait_s = min(20.0, 2.0 * (2 ** attempt))
                        logger.warning(
                            "Gemini %s returned HTTP %d (attempt %d/5); retrying in %.1fs",
                            active_model,
                            resp.status_code,
                            attempt + 1,
                            wait_s,
                        )
                        time.sleep(wait_s)
                        continue
                if resp.status_code == 400 and ("thinkingConfig" in gen_cfg or "mediaResolution" in gen_cfg):
                    gen_cfg.pop("thinkingConfig", None)
                    gen_cfg.pop("mediaResolution", None)
                    resp = requests.post(url, headers=headers, json=payload, timeout=240)
                resp.raise_for_status()
                data = resp.json()
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt < 4:
                    time.sleep(min(15.0, 2.0 * (2 ** attempt)))
                    continue
                raise

        if last_exc is not None:
            raise last_exc

        elapsed = round(time.monotonic() - t0, 3)
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        cand_tok = int(usage.get("candidatesTokenCount", 0))
        thought_tok = int(usage.get("thoughtsTokenCount", 0))
        out_tok = cand_tok + thought_tok
        cost = estimate_token_cost(active_model, in_tok, out_tok)

        text_chunks: list[str] = []
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if part.get("thought"):
                    continue
                if "text" in part:
                    text_chunks.append(str(part["text"]))
        raw_text = "\n".join(text_chunks).strip()
        return ModelResponse(
            text=raw_text,
            parsed_json=extract_json_payload(raw_text),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            elapsed_seconds=elapsed,
            model=active_model,
        )

    def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[str] | None = None,
        audio_path: str | None = None,
        *,
        thinking_budget: int | None = 1024,
        media_resolution: str | None = None,
    ) -> ModelResponse:
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for img_path in images or []:
            p = Path(img_path)
            if p.exists():
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                parts.append({"inline_data": {"mime_type": mime, "data": b64}})

        uploaded_names: list[str] = []
        try:
            if audio_path and Path(audio_path).exists():
                ap = Path(audio_path)
                if ap.stat().st_size <= self.INLINE_MEDIA_LIMIT_BYTES:
                    b64_a = base64.b64encode(ap.read_bytes()).decode("ascii")
                    parts.append({"inline_data": {"mime_type": "audio/wav", "data": b64_a}})
                else:
                    uri, fname = self._upload_file_api(ap, "audio/wav")
                    uploaded_names.append(fname)
                    parts.append({"file_data": {"mime_type": "audio/wav", "file_uri": uri}})
            return self._post_generate_content(
                system_prompt,
                parts,
                thinking_budget=thinking_budget,
                media_resolution=media_resolution,
            )
        finally:
            for fname in uploaded_names:
                self._delete_file_api(fname)

    def analyze_video(
        self,
        system_prompt: str,
        user_prompt: str,
        video_path: str,
        *,
        video_fps: float = 1.5,
        images: list[str] | None = None,
        thinking_budget: int | None = 1536,
        media_resolution: str | None = None,
    ) -> ModelResponse:
        vp = Path(video_path)
        if not vp.exists():
            raise FileNotFoundError(f"Video file not found for GeminiClient.analyze_video: {video_path}")

        parts: list[dict[str, Any]] = []
        uploaded_names: list[str] = []
        try:
            if vp.stat().st_size <= self.INLINE_MEDIA_LIMIT_BYTES:
                b64_v = base64.b64encode(vp.read_bytes()).decode("ascii")
                vid_part: dict[str, Any] = {
                    "inline_data": {"mime_type": "video/mp4", "data": b64_v},
                }
            else:
                uri, fname = self._upload_file_api(vp, "video/mp4")
                uploaded_names.append(fname)
                vid_part = {
                    "file_data": {"mime_type": "video/mp4", "file_uri": uri},
                }
            if video_fps and video_fps > 0:
                vid_part["videoMetadata"] = {"fps": round(float(video_fps), 2)}
            parts.append(vid_part)

            for img_path in images or []:
                p = Path(img_path)
                if p.exists():
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                    parts.append({"inline_data": {"mime_type": mime, "data": b64}})

            parts.append({"text": user_prompt})
            return self._post_generate_content(
                system_prompt,
                parts,
                thinking_budget=thinking_budget,
                max_output_tokens=8192,
                temperature=0.15,
                media_resolution=media_resolution,
            )
        finally:
            for fname in uploaded_names:
                self._delete_file_api(fname)


class OpenAIClient(VisionLanguageClient):
    """OpenAI Vision Chat Completions client via REST API."""

    provider_name = "openai"
    supports_audio = False
    is_offline = False

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o") -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model_name = model

    def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[str] | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY must be set for OpenAIClient")
        if requests is None:
            raise RuntimeError("requests package is required for OpenAIClient")

        t0 = time.monotonic()
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for img_path in images or []:
            p = Path(img_path)
            if p.exists():
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"},
                    }
                )

        body = {
            "model": self.model_name,
            "temperature": 0.15,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed = round(time.monotonic() - t0, 3)

        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        cost = estimate_token_cost(self.model_name, in_tok, out_tok)
        raw_text = str(data.get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
        return ModelResponse(
            text=raw_text,
            parsed_json=extract_json_payload(raw_text),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            elapsed_seconds=elapsed,
            model=self.model_name,
        )


def create_vlm_client(provider: str = "auto", model: str | None = None) -> VisionLanguageClient:
    """Instantiate the appropriate VisionLanguageClient based on provider and environment."""
    load_dotenv_if_present()
    prov = provider.strip().lower()
    if prov in {"offline", "heuristic", "none"}:
        return OfflineHeuristicClient()
    if prov == "gemini":
        return GeminiClient(model=model or DEFAULT_GEMINI_MODEL)
    if prov == "openai":
        return OpenAIClient(model=model or "gpt-4o")

    # Auto-detect credentials
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return GeminiClient(model=model or DEFAULT_GEMINI_MODEL)
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIClient(model=model or "gpt-4o")
    return OfflineHeuristicClient()


# --- Shared prompt & formatting helpers ---


def _shot_dialogue_map(shots: list[ShotInfo], transcript: list[TranscriptSegment]) -> dict[int, str]:
    mapping: dict[int, list[str]] = {s.shot_id: [] for s in shots}
    for seg in transcript:
        if seg.shot_ids:
            for sid in seg.shot_ids:
                if sid in mapping:
                    mapping[sid].append(seg.text)
        else:
            for s in shots:
                if s.end_time > seg.start and s.start_time < seg.end:
                    mapping[s.shot_id].append(seg.text)
    return {sid: " / ".join(lines) for sid, lines in mapping.items()}


def format_shot_table(shots: list[ShotInfo], transcript: list[TranscriptSegment]) -> str:
    """Render a compact, structured shot timeline table for VLM grounding."""
    dlg_map = _shot_dialogue_map(shots, transcript)
    lines: list[str] = []
    for s in shots:
        static_flag = "STATIC" if s.is_static else f"mot={s.mean_motion:.2f}"
        dlg = dlg_map.get(s.shot_id, "")
        dlg_str = f' | dialogue: "{dlg[:90]}"' if dlg else " | (no dialogue)"
        lines.append(
            f"S{s.shot_id:02d} [{format_timecode(s.start_time)}-{format_timecode(s.end_time)}] "
            f"dur={s.duration:.2f}s scale={s.shot_scale} {static_flag} "
            f"luma={s.brightness_mean:.0f} (dLuma={s.brightness_delta_prev:+.0f}, dHist={s.histogram_delta_prev:.2f}) "
            f"faces={len(s.faces)}{dlg_str}"
        )
    return "\n".join(lines)


def format_transcript(transcript: list[TranscriptSegment]) -> str:
    if not transcript:
        return "(No spoken dialogue transcript available)"
    rows: list[str] = []
    for seg in transcript:
        lufs_s = f" [{seg.loudness_lufs:.1f} LUFS]" if seg.loudness_lufs is not None else ""
        wps_s = f" [{seg.speech_rate_wps:.1f} wps]" if seg.speech_rate_wps is not None else ""
        rows.append(
            f"[{format_timecode(seg.start)}-{format_timecode(seg.end)}]{lufs_s}{wps_s} {seg.text}"
        )
    return "\n".join(rows)


def _parse_model_candidates(
    parsed: Any,
    default_category: str,
    source_pass: str,
    default_snap_mode: str = "shot",
) -> list[CandidateIssue]:
    """Parse candidate issues returned by a VLM pass into strongly typed CandidateIssue objects."""
    if isinstance(parsed, dict):
        raw_list = parsed.get("issues") or parsed.get("findings") or []
    elif isinstance(parsed, list):
        raw_list = parsed
    else:
        return []

    candidates: list[CandidateIssue] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or "").strip()
        if not desc:
            continue
        try:
            t_val = float(item.get("time", 0.0))
        except (TypeError, ValueError):
            t_val = 0.0
        try:
            cat = normalize_category(str(item.get("category") or default_category))
        except ValueError:
            cat = default_category
        try:
            sev = normalize_severity(str(item.get("severity") or "minor"))
        except ValueError:
            sev = IssueSeverity.MINOR.value
        try:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.75))))
        except (TypeError, ValueError):
            conf = 0.75
        shot_id_raw = item.get("shot_id")
        shot_id: int | None = None
        if shot_id_raw is not None:
            try:
                shot_id = int(str(shot_id_raw).lstrip("Ss"))
            except ValueError:
                shot_id = None
        snap = str(item.get("snap_mode") or default_snap_mode)
        if snap not in {"boundary", "shot", "exact"}:
            snap = default_snap_mode
        candidates.append(
            CandidateIssue(
                time=max(0.0, t_val),
                category=cat,
                severity=sev,
                description=desc,
                confidence=conf,
                source_pass=source_pass,
                shot_id=shot_id,
                snap_mode=snap,
                evidence=str(item.get("evidence") or ""),
            )
        )
    return candidates


# --- Pass 1: Character Consistency ---


class CharacterConsistencyAnalyzer:
    """Detects face, hair, outfit, age, and persona drift across clustered and adjacent shots."""

    name = "character_consistency"

    SYSTEM_PROMPT = (
        "You are a senior AI microdrama content strategist inspecting CHARACTER CONSISTENCY. "
        "You are shown recurring character appearance strips across shots and adjacent shot-pair comparisons. "
        "Flag ONLY concrete, visually verifiable issues where a recurring character's face identity, hair, outfit, "
        "accessories, age/makeup (e.g., disappearing eye bags/scars), or persona/expression abruptly changes between shots. "
        "Do NOT flag normal angle changes or lighting shifts unless the character genuinely looks different. "
        "Return strict JSON: "
        '{"issues": [{"time": 12.4, "shot_id": 5, "category": "character_consistency", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "shot|boundary", '
        '"description": "One crisp, actionable sentence naming the shot/change."}]}'
    )

    def run(
        self,
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        candidates: list[CandidateIssue] = []

        # Deterministic signal: unusually high intra-cluster visual drift across shots
        for cluster in decomp.character_clusters:
            if len(cluster.shot_ids) >= 2 and cluster.appearance_variance >= 0.28:
                target_sid = cluster.shot_ids[-1]
                target_t = cluster.timestamps[-1]
                candidates.append(
                    CandidateIssue(
                        time=target_t,
                        category=IssueCategory.CHARACTER_CONSISTENCY.value,
                        severity=IssueSeverity.MINOR.value,
                        description=(
                            f"Recurring character ({cluster.cluster_id}) shows noticeable visual appearance/outfit "
                            f"drift in shot {target_sid} compared to earlier shots {cluster.shot_ids[:-1]}."
                        ),
                        confidence=min(0.85, 0.52 + cluster.appearance_variance),
                        source_pass=self.name,
                        shot_id=target_sid,
                        snap_mode="shot",
                        evidence=f"cluster_variance={cluster.appearance_variance:.3f}",
                    )
                )

        if client.is_offline:
            elapsed = round(time.monotonic() - t0, 3)
            return candidates, PassTelemetry(
                name=self.name,
                elapsed_seconds=elapsed,
                candidates_produced=len(candidates),
                model=client.model_name,
            )

        images: list[str] = []
        for cl in decomp.character_clusters[:4]:
            if cl.strip_image_path and os.path.exists(cl.strip_image_path):
                images.append(cl.strip_image_path)
        images.extend(decomp.grouped_pair_sheet_paths[:4])

        cluster_summary = "\n".join(
            f"- {c.cluster_id}: shots={c.shot_ids}, times={[format_timecode(t) for t in c.timestamps]}, "
            f"variance={c.appearance_variance:.3f}"
            for c in decomp.character_clusters
        ) or "(No multi-shot face clusters detected automatically; inspect the shot-pair sheets directly.)"

        user_prompt = (
            f"Episode duration: {decomp.metadata.duration:.2f}s ({len(decomp.shots)} shots).\n"
            f"Character clusters:\n{cluster_summary}\n\n"
            f"Shot timeline:\n{format_shot_table(decomp.shots, audio.transcript)}\n\n"
            "Inspect the character strips and shot-pair sheets carefully and report only genuine character consistency issues."
        )
        resp = client.analyze(self.SYSTEM_PROMPT, user_prompt, images=images)
        model_cands = _parse_model_candidates(
            resp.parsed_json,
            default_category=IssueCategory.CHARACTER_CONSISTENCY.value,
            source_pass=self.name,
            default_snap_mode="shot",
        )
        # Prefer VLM findings over purely statistical variance hints when VLM is active
        all_cands = model_cands if model_cands else [c for c in candidates if c.confidence >= 0.78]
        elapsed = round(time.monotonic() - t0, 3)
        return all_cands, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(all_cands),
            model=resp.model,
        )


# --- Pass 2: Cross-Shot Continuity & Dialogue-Visual Alignment ---


class ContinuityAnalyzer:
    """Detects prop/location/lighting jumps, rough transitions, and dialogue-visual mismatches."""

    name = "continuity"

    SYSTEM_PROMPT = (
        "You are a senior AI microdrama content strategist inspecting CROSS-SHOT CONTINUITY and DIALOGUE-VISUAL ALIGNMENT. "
        "You are shown side-by-side adjacent shot-pair comparison grids (Shot N end -> Shot N+1 start) plus the spoken transcript aligned to shots. "
        "Flag concrete issues in two areas:\n"
        "1. Visual continuity: props vanishing/moving, wet/dry or physical state flipping, abrupt dark/bright lighting jumps between shots in the same scene, impossible physics, jarring front-to-back camera jumps.\n"
        "2. Dialogue-visual alignment: when a character speaks about a specific object, person, room, door, or action, but the visuals fail to show it or contradict it.\n"
        "For cut/transition issues, set snap_mode='boundary' and use the exact shot start time. "
        "Return strict JSON: "
        '{"issues": [{"time": 4.4, "shot_id": 2, "category": "continuity", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "boundary|shot", '
        '"description": "One crisp, actionable sentence."}]}'
    )

    def run(
        self,
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        candidates: list[CandidateIssue] = []

        # Deterministic signal: flicker / abrupt lighting flip-flop (dark then immediately back to bright or vice-versa)
        shots = decomp.shots
        for i in range(1, len(shots)):
            s = shots[i]
            # Strong sudden exposure/lighting jump where color histogram is moderately similar (same location!)
            # OR dark/bright bounce-back across consecutive shots
            bounces_back = (
                i + 1 < len(shots)
                and abs(s.brightness_delta_prev) >= 48.0
                and (s.brightness_delta_prev * shots[i + 1].brightness_delta_prev) < 0
                and abs(shots[i + 1].brightness_delta_prev) >= 40.0
            )
            same_scene_luma_jump = abs(s.brightness_delta_prev) >= 58.0 and s.histogram_delta_prev < 0.45
            if bounces_back or same_scene_luma_jump:
                direction = "darker" if s.brightness_delta_prev < 0 else "brighter"
                desc = (
                    f"Abrupt lighting continuity jump at shot {s.shot_id}: scene suddenly turns much {direction} "
                    f"({s.brightness_delta_prev:+.0f} luma) and then shifts back."
                    if bounces_back
                    else f"Noticeable exposure/lighting jump at shot {s.shot_id} cut ({s.brightness_delta_prev:+.0f} luma) within the same scene."
                )
                candidates.append(
                    CandidateIssue(
                        time=s.start_time,
                        category=IssueCategory.CONTINUITY.value,
                        severity=IssueSeverity.CRITICAL.value if bounces_back else IssueSeverity.MINOR.value,
                        description=desc,
                        confidence=0.84 if bounces_back else 0.70,
                        source_pass=self.name,
                        shot_id=s.shot_id,
                        snap_mode="boundary",
                        evidence=f"dLuma={s.brightness_delta_prev:+.1f}, dHist={s.histogram_delta_prev:.2f}",
                    )
                )

        if client.is_offline:
            elapsed = round(time.monotonic() - t0, 3)
            return candidates, PassTelemetry(
                name=self.name,
                elapsed_seconds=elapsed,
                candidates_produced=len(candidates),
                model=client.model_name,
            )

        images = decomp.grouped_pair_sheet_paths[:6]
        if not images:
            images = [g.image_path for g in decomp.shot_pair_grids[:6]]

        det_hints = "\n".join(
            f"- {format_timecode(c.time)} (S{c.shot_id}): {c.description}" for c in candidates
        ) or "(None)"

        user_prompt = (
            f"Episode duration: {decomp.metadata.duration:.2f}s ({len(shots)} shots).\n"
            f"Shot timeline with aligned dialogue:\n{format_shot_table(shots, audio.transcript)}\n\n"
            f"Automated lighting-jump hints:\n{det_hints}\n\n"
            "Inspect the adjacent shot-pair grids and transcript alignment carefully. Report only high-signal continuity "
            "or dialogue-visual mismatches."
        )
        resp = client.analyze(self.SYSTEM_PROMPT, user_prompt, images=images)
        model_cands = _parse_model_candidates(
            resp.parsed_json,
            default_category=IssueCategory.CONTINUITY.value,
            source_pass=self.name,
            default_snap_mode="boundary",
        )
        all_cands = candidates + model_cands
        elapsed = round(time.monotonic() - t0, 3)
        return all_cands, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(all_cands),
            model=resp.model,
        )


# --- Pass 3: Visual Defects & OCR Legibility ---


class VisualDefectsAnalyzer:
    """Detects distorted anatomy, AI artifacts, illegible/misspelled on-screen text, and lip-sync issues."""

    name = "visual_defects"

    SYSTEM_PROMPT = (
        "You are a senior AI microdrama content strategist inspecting VISUAL DEFECTS and ON-SCREEN TEXT (OCR) LEGIBILITY. "
        "You are shown high-resolution keyframes from individual shots along with shot numbers, timestamps, and dialogue. "
        "Flag concrete, viewer-noticeable issues:\n"
        "1. Anatomy/AI glitches: distorted hands/extra fingers, warped faces/eyes, plastic/uncanny AI look, floating/impossible objects.\n"
        "2. On-screen text / OCR: typos (e.g. misspelled captions/titles), garbled AI text, illegible letters/envelopes/phone screens that the viewer needs to read, awkwardly elongated text layouts.\n"
        "3. Lip-sync & framing defects: character supposedly speaking in dialogue while visibly static/mouth shut, or empty off-center composition where nothing is in the center of the frame.\n"
        "Return strict JSON: "
        '{"issues": [{"time": 56.2, "shot_id": 12, "category": "visual_defects", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "shot", '
        '"description": "One crisp, actionable sentence specifying what is defective or illegible."}]}'
    )

    def _select_keyframes(self, shots: list[ShotInfo], max_images: int = 12) -> list[tuple[ShotInfo, str]]:
        """Select high-value keyframes prioritizing faces, low sharpness, and uniform episode coverage."""
        if not shots:
            return []
        selected: dict[int, tuple[ShotInfo, str]] = {}

        def _mid_path(s: ShotInfo) -> str | None:
            for kf in s.keyframes:
                if kf.get("role") == "mid" and os.path.exists(str(kf.get("path", ""))):
                    return str(kf["path"])
            if s.keyframes and os.path.exists(str(s.keyframes[0].get("path", ""))):
                return str(s.keyframes[0]["path"])
            return None

        # Always prioritize shots with faces or unusually low sharpness / saliency
        ranked = sorted(
            shots,
            key=lambda s: (
                0 if s.faces else 1,
                s.sharpness,
                s.center_saliency,
            ),
        )
        for s in ranked[: max_images // 2]:
            p = _mid_path(s)
            if p:
                selected[s.shot_id] = (s, p)

        # Fill remaining budget with evenly spaced coverage across the episode
        if len(selected) < max_images:
            step = max(1, len(shots) // max(1, max_images - len(selected)))
            for idx in range(0, len(shots), step):
                s = shots[idx]
                if s.shot_id not in selected:
                    p = _mid_path(s)
                    if p:
                        selected[s.shot_id] = (s, p)
                if len(selected) >= max_images:
                    break

        return [selected[sid] for sid in sorted(selected.keys())]

    def run(
        self,
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        candidates: list[CandidateIssue] = []
        shots = decomp.shots

        # Deterministic signal: severe relative blur/defocus or empty center framing
        sharp_vals = sorted(s.sharpness for s in shots if s.sharpness > 0)
        median_sharp = sharp_vals[len(sharp_vals) // 2] if sharp_vals else 0.0
        for s in shots:
            if (
                median_sharp > 120.0
                and s.sharpness < min(40.0, median_sharp * 0.12)
                and s.brightness_mean > 28.0
                and s.brightness_std > 10.0
            ):
                candidates.append(
                    CandidateIssue(
                        time=s.mid_time,
                        category=IssueCategory.VISUAL_DEFECTS.value,
                        severity=IssueSeverity.MINOR.value,
                        description=(
                            f"Shot {s.shot_id} appears severely blurry or out of focus "
                            f"(sharpness {s.sharpness:.0f} vs episode median {median_sharp:.0f})."
                        ),
                        confidence=0.68,
                        source_pass=self.name,
                        shot_id=s.shot_id,
                        snap_mode="shot",
                        evidence=f"sharpness={s.sharpness:.1f}",
                    )
                )
            elif (
                s.center_saliency < 0.14
                and not s.faces
                and s.brightness_mean > 20.0
                and s.brightness_std > 12.0
                and s.duration >= 1.2
            ):
                candidates.append(
                    CandidateIssue(
                        time=s.mid_time,
                        category=IssueCategory.VISUAL_DEFECTS.value,
                        severity=IssueSeverity.MINOR.value,
                        description=(
                            f"Shot {s.shot_id} has weak composition with almost no visual focal point "
                            "in the center of the vertical frame."
                        ),
                        confidence=0.62,
                        source_pass=self.name,
                        shot_id=s.shot_id,
                        snap_mode="shot",
                        evidence=f"center_saliency={s.center_saliency:.3f}",
                    )
                )

        if client.is_offline:
            elapsed = round(time.monotonic() - t0, 3)
            return candidates, PassTelemetry(
                name=self.name,
                elapsed_seconds=elapsed,
                candidates_produced=len(candidates),
                model=client.model_name,
            )

        selected = self._select_keyframes(shots, max_images=12)
        images = [path for _, path in selected]
        kf_index_str = "\n".join(
            f"Image {idx + 1}: Shot S{s.shot_id:02d} at {format_timecode(s.mid_time)} "
            f"(span {format_timecode(s.start_time)}-{format_timecode(s.end_time)}, scale={s.shot_scale})"
            for idx, (s, _) in enumerate(selected)
        )
        user_prompt = (
            f"Episode duration: {decomp.metadata.duration:.2f}s.\n"
            f"High-res keyframes attached in order:\n{kf_index_str}\n\n"
            f"Shot & dialogue context:\n{format_shot_table(shots, audio.transcript)}\n\n"
            "Inspect every attached keyframe carefully for visual defects, distorted hands/faces, "
            "illegible/misspelled on-screen text, or lip-sync mismatches."
        )
        resp = client.analyze(self.SYSTEM_PROMPT, user_prompt, images=images)
        model_cands = _parse_model_candidates(
            resp.parsed_json,
            default_category=IssueCategory.VISUAL_DEFECTS.value,
            source_pass=self.name,
            default_snap_mode="shot",
        )
        all_cands = candidates + model_cands
        elapsed = round(time.monotonic() - t0, 3)
        return all_cands, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(all_cands),
            model=resp.model,
        )


# --- Pass 4: Audio & Delivery Quality ---


class AudioDeliveryAnalyzer:
    """Combines deterministic DSP anomalies with multimodal audio/delivery review."""

    name = "audio_delivery"

    SYSTEM_PROMPT = (
        "You are a senior AI microdrama content strategist inspecting AUDIO and VOICE DELIVERY QUALITY. "
        "You are given DSP loudness/silence/cut telemetry, the timestamped transcript, and (when available) the episode audio track. "
        "Flag concrete issues: wrong or missing voice, abrupt audio cuts, sudden volume jumps, quiet/inaudible voice-over, "
        "robotic AI cadence with no natural pauses, rushed unintelligible speech, wrong emotional intonation/accent, or jarring clipping. "
        "Return strict JSON: "
        '{"issues": [{"time": 76.6, "shot_id": 15, "category": "audio", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "exact|boundary", '
        '"description": "One crisp, actionable sentence describing the audio or delivery problem."}]}'
    )

    def run(
        self,
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        candidates: list[CandidateIssue] = []

        # Convert high-precision DSP anomalies directly into grounded candidates.
        # In offline heuristic mode (no LLM Critic stage), enforce a stricter severity floor
        # so normal dramatic dialogue/score dynamics do not flood the review with false positives.
        for anom in audio.anomalies:
            if client.is_offline and anom.kind != "missing_audio" and anom.severity_score < 0.78:
                continue
            if anom.kind == "missing_audio":
                sev = IssueSeverity.CRITICAL.value
                snap = "exact"
            elif anom.kind in {"loudness_jump", "abrupt_cut", "quiet_voice", "clipping"}:
                sev = IssueSeverity.CRITICAL.value if anom.severity_score >= 0.72 else IssueSeverity.MINOR.value
                snap = "boundary" if anom.kind == "abrupt_cut" else "exact"
            else:
                sev = IssueSeverity.MINOR.value
                snap = "exact"

            candidates.append(
                CandidateIssue(
                    time=anom.time,
                    category=IssueCategory.AUDIO.value,
                    severity=sev,
                    description=anom.description,
                    confidence=round(min(0.95, max(0.55, anom.severity_score)), 3),
                    source_pass=self.name,
                    shot_id=anom.shot_id,
                    snap_mode=snap,
                    evidence=f"{anom.kind}={anom.metric_value}",
                )
            )

        if client.is_offline or not audio.has_audio:
            elapsed = round(time.monotonic() - t0, 3)
            return candidates, PassTelemetry(
                name=self.name,
                elapsed_seconds=elapsed,
                candidates_produced=len(candidates),
                model=client.model_name,
            )

        dsp_summary = (
            f"Integrated loudness: {audio.integrated_lufs} LUFS | Speech ratio: {audio.speech_ratio:.2f} | "
            f"Mean interior pause: {audio.mean_pause_duration:.2f}s\n"
            "Automated DSP anomalies:\n"
            + (
                "\n".join(
                    f"- [{format_timecode(a.time)}] ({a.kind}, score={a.severity_score:.2f}): {a.description}"
                    for a in audio.anomalies
                )
                or "(None)"
            )
        )
        user_prompt = (
            f"Episode duration: {decomp.metadata.duration:.2f}s.\n\n"
            f"Audio DSP summary:\n{dsp_summary}\n\n"
            f"Timestamped transcript:\n{format_transcript(audio.transcript)}\n\n"
            "Identify audio mix defects and voice delivery/intonation/AI-cadence problems."
        )
        audio_arg = audio.wav_path if (client.supports_audio and audio.wav_path and os.path.exists(audio.wav_path)) else None
        resp = client.analyze(self.SYSTEM_PROMPT, user_prompt, images=None, audio_path=audio_arg)
        model_cands = _parse_model_candidates(
            resp.parsed_json,
            default_category=IssueCategory.AUDIO.value,
            source_pass=self.name,
            default_snap_mode="exact",
        )
        all_cands = candidates + model_cands
        elapsed = round(time.monotonic() - t0, 3)
        return all_cands, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(all_cands),
            model=resp.model,
        )


# --- Pass 5: Microdrama Pacing & Story Structure ---


class StoryPacingAnalyzer:
    """Detects weak opening 3s hook, dead filler shots, consecutive wide shots, and weak ending payoff."""

    name = "story_pacing"

    SYSTEM_PROMPT = (
        "You are a senior vertical microdrama content strategist inspecting PACING and STORY STRUCTURE. "
        "Microdramas are fast-paced 1-2 minute phone episodes where every shot must hook attention and communicate clearly.\n"
        "You are given episode storyboard contact sheets, per-shot timing/scale/motion metrics, and the full transcript. "
        "Flag concrete issues in:\n"
        "1. Opening 3s hook: slow, confusing, or static opening that fails to grab the viewer immediately.\n"
        "2. Dead filler shots: static or overly long shots that communicate nothing and drag pacing.\n"
        "3. Consecutive wide shots / framing rhythm: multiple wide shots in a row that distance the viewer instead of using close-ups for emotion.\n"
        "4. Visual storytelling gaps & choppy beats: confusing action where the viewer cannot tell what is happening, or reaction frames cut too fast to land.\n"
        "5. Ending cliffhanger / payoff: flat, casual, or premature ending that does not hook the next episode.\n"
        "Return strict JSON: "
        '{"issues": [{"time": 5.6, "shot_id": 2, "category": "story", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "shot", '
        '"description": "One crisp, actionable sentence."}]}'
    )

    def _has_speech_overlap(self, start: float, end: float, audio: AudioAnalysisResult) -> bool:
        for seg in audio.transcript:
            if seg.end > start and seg.start < end:
                return True
        if not audio.transcript:
            for sp in audio.speech_spans:
                if sp["end"] > start and sp["start"] < end:
                    return True
        return False

    def run(
        self,
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        candidates: list[CandidateIssue] = []
        shots = decomp.shots
        duration = decomp.metadata.duration

        if shots:
            # 1. Opening 3s hook detector
            first_3s_shots = [s for s in shots if s.start_time < 3.0]
            first_shot = shots[0]
            has_early_speech = self._has_speech_overlap(0.0, 2.5, audio)
            if (
                duration >= 4.0
                and len(first_3s_shots) == 1
                and first_shot.duration >= 3.0
                and first_shot.is_static
                and not has_early_speech
            ):
                candidates.append(
                    CandidateIssue(
                        time=0.0,
                        category=IssueCategory.STORY.value,
                        severity=IssueSeverity.CRITICAL.value,
                        description=(
                            f"Weak opening 3s hook: the episode opens on a static {first_shot.duration:.1f}s "
                            f"{first_shot.shot_scale} shot with no dialogue or immediate visual motion."
                        ),
                        confidence=0.84,
                        source_pass=self.name,
                        shot_id=first_shot.shot_id,
                        snap_mode="shot",
                        evidence="opening_3s_static_no_speech",
                    )
                )

            # 2. Dead filler shots (long static shot without dialogue)
            for s in shots:
                if s.shot_id == 1 and s.duration >= 3.0 and s.is_static and not has_early_speech:
                    continue  # Already covered by opening hook check
                if s.duration >= 3.2 and s.is_static and not self._has_speech_overlap(s.start_time, s.end_time, audio):
                    candidates.append(
                        CandidateIssue(
                            time=s.start_time,
                            category=IssueCategory.STORY.value,
                            severity=IssueSeverity.MINOR.value if s.duration < 5.0 else IssueSeverity.CRITICAL.value,
                            description=(
                                f"Shot {s.shot_id} lingers as a static {s.duration:.1f}s dead filler frame "
                                "with no dialogue or motion, slowing the episode pacing."
                            ),
                            confidence=min(0.88, 0.65 + (s.duration - 3.2) * 0.08),
                            source_pass=self.name,
                            shot_id=s.shot_id,
                            snap_mode="shot",
                            evidence=f"dead_filler_dur={s.duration:.2f}s",
                        )
                    )

            # 3. Consecutive wide shots detector
            run_start = 0
            while run_start < len(shots):
                if shots[run_start].shot_scale != "wide":
                    run_start += 1
                    continue
                run_end = run_start
                while run_end + 1 < len(shots) and shots[run_end + 1].shot_scale == "wide":
                    run_end += 1
                run_len = run_end - run_start + 1
                run_dur = sum(s.duration for s in shots[run_start : run_end + 1])
                if run_len >= 2 and run_dur >= 3.0:
                    second_shot = shots[run_start + 1]
                    candidates.append(
                        CandidateIssue(
                            time=second_shot.start_time,
                            category=IssueCategory.STORY.value,
                            severity=IssueSeverity.MINOR.value if run_len == 2 else IssueSeverity.CRITICAL.value,
                            description=(
                                f"{run_len} consecutive wide shots in a row (shots "
                                f"{shots[run_start].shot_id}-{shots[run_end].shot_id}, {run_dur:.1f}s total) "
                                "distance the viewer; break them up with a close-up."
                            ),
                            confidence=min(0.86, 0.66 + 0.08 * (run_len - 2)),
                            source_pass=self.name,
                            shot_id=second_shot.shot_id,
                            snap_mode="boundary",
                            evidence=f"consecutive_wide={run_len}",
                        )
                    )
                run_start = run_end + 1

            # 4. Ultra-short jarring flash shots
            for idx in range(1, len(shots) - 1):
                s = shots[idx]
                if s.duration < 0.35 and shots[idx - 1].duration >= 1.0 and shots[idx + 1].duration >= 1.0:
                    candidates.append(
                        CandidateIssue(
                            time=s.start_time,
                            category=IssueCategory.STORY.value,
                            severity=IssueSeverity.MINOR.value,
                            description=(
                                f"Shot {s.shot_id} lasts only {s.duration:.2f}s, making the cut feel jarring "
                                "and too brief for viewers to register."
                            ),
                            confidence=0.72,
                            source_pass=self.name,
                            shot_id=s.shot_id,
                            snap_mode="boundary",
                            evidence=f"flash_shot_dur={s.duration:.2f}s",
                        )
                    )

            # 5. Weak ending payoff detector
            last_shot = shots[-1]
            if duration >= 6.0 and last_shot.duration >= 2.5 and last_shot.is_static and last_shot.shot_scale == "wide":
                tail_has_speech = self._has_speech_overlap(max(0.0, duration - 2.0), duration, audio)
                if not tail_has_speech:
                    candidates.append(
                        CandidateIssue(
                            time=last_shot.start_time,
                            category=IssueCategory.STORY.value,
                            severity=IssueSeverity.MINOR.value,
                            description=(
                                f"Ending payoff feels flat: the final shot (S{last_shot.shot_id}) holds on a "
                                f"static {last_shot.duration:.1f}s wide frame without a closing dramatic beat."
                            ),
                            confidence=0.74,
                            source_pass=self.name,
                            shot_id=last_shot.shot_id,
                            snap_mode="shot",
                            evidence="weak_static_wide_ending",
                        )
                    )

        if client.is_offline:
            elapsed = round(time.monotonic() - t0, 3)
            return candidates, PassTelemetry(
                name=self.name,
                elapsed_seconds=elapsed,
                candidates_produced=len(candidates),
                model=client.model_name,
            )

        images = decomp.contact_sheet_paths[:4]
        det_hints = "\n".join(
            f"- [{format_timecode(c.time)}] S{c.shot_id}: {c.description}" for c in candidates
        ) or "(None)"
        user_prompt = (
            f"Episode duration: {duration:.2f}s ({len(shots)} shots).\n\n"
            f"Shot timeline:\n{format_shot_table(shots, audio.transcript)}\n\n"
            f"Full transcript:\n{format_transcript(audio.transcript)}\n\n"
            f"Automated pacing/structure signals:\n{det_hints}\n\n"
            "Review the storyboard contact sheets and transcript to identify actionable microdrama pacing and story structure issues."
        )
        resp = client.analyze(self.SYSTEM_PROMPT, user_prompt, images=images)
        model_cands = _parse_model_candidates(
            resp.parsed_json,
            default_category=IssueCategory.STORY.value,
            source_pass=self.name,
            default_snap_mode="shot",
        )
        all_cands = candidates + model_cands
        elapsed = round(time.monotonic() - t0, 3)
        return all_cands, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(all_cands),
            model=resp.model,
        )


# --- Pass 6: Critic, Confidence Calibration, Deduplication & Timestamp Snapping ---


_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "this",
        "that",
        "it",
        "its",
        "shot",
        "frame",
        "scene",
        "very",
        "too",
    }
)

_VAGUE_PATTERNS = (
    re.compile(r"^(maybe|perhaps|possibly|could be better|looks slightly off)\b", re.IGNORECASE),
    re.compile(r"\bno issues? (found|detected)\b", re.IGNORECASE),
    re.compile(r"\blooks (good|fine|okay|acceptable)\b", re.IGNORECASE),
)

_BOUNDARY_KEYWORDS = (
    "transition",
    "cut",
    "between shots",
    "next shot",
    "previous shot",
    "abrupt",
    "jump",
    "consecutive",
)


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / float(union) if union else 0.0


def _normalize_one_sentence(text: str) -> str:
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return cleaned
    # Keep first 1-2 tight clauses as a single crisp sentence <= 240 chars
    if len(cleaned) > 240:
        cut = cleaned[:237].rsplit(" ", 1)[0].rstrip(",;:")
        cleaned = cut + "."
    if cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


class CriticDeduplicator:
    """Calibrates confidence, eliminates low-actionability false positives, deduplicates, and snaps timestamps."""

    name = "critic_dedup"

    SYSTEM_PROMPT = (
        "You are the lead vertical-microdrama content strategist running the final MERGE, DEDUPLICATION & PRECISION FILTER pass.\n"
        "You receive pre-vetted candidate issues from FIVE specialized passes that ALREADY inspected the footage at high resolution and uncompressed audio:\n"
        "- `dedicated_audio_voice`: listened to uncompressed 16kHz WAV for robotic AI voices, rushed/mumbled/dropped words, "
        "wrong word stress/intonation/tone, accent drift, and quiet/buried VO or names.\n"
        "- `character_timeline_pro`: inspected chronological high-res face portrait sheets for face/identity drift, "
        "disappearing dark eye bags/wounds/wet skin, and within-scene hair/outfit changes.\n"
        "- `visual_craft_chunk`: watched 2fps medium-res HUD chunks for visual flaws, AI-gen/VFX realism, illegible text, and physical/lighting continuity.\n"
        "- `microdrama_director` / `global_episode_video`: watched HUD video+audio for visual storytelling clarity ('show don't tell'), "
        "wide/distant framing, consecutive wide shots, back-of-head shots, empty center framing, slow/unnecessary filler frames, choppy cuts, acting emotion, opening hook, and ending.\n\n"
        "CRITICAL RETENTION & PRECISION RULES:\n"
        "1. MERGE duplicates: combine candidates within ~2.5s that describe the SAME shot, line, or defect across overlapping chunks or passes into ONE sharpest, most concrete sentence.\n"
        "2. PRESERVE ALL CONCRETE SPECIALIST CATCHES ACROSS EVERY CATEGORY:\n"
        "   - `story` / `microdrama_director` issues (unclear visuals, dialogue-visual mismatch, wide framing, back-of-head shots, "
        "empty center frame, dead filler frames, choppy cuts, flat emotion, weak ending) are PRIMARY strategist notes — ALWAYS KEEP concrete ones with `confidence` 0.72-0.92!\n"
        "   - `audio` / `dedicated_audio_voice` issues citing a concrete line/word (robotic TTS, dropped/mumbled word, quiet VO, wrong accent/intonation) — ALWAYS KEEP with `confidence` 0.75-0.95!\n"
        "   - `character_consistency`, `continuity`, and `visual_defects` issues naming a specific visible flaw — KEEP with `confidence` 0.72-0.95!\n"
        "   - Do NOT arbitrarily cap or shrink the list down to 8-10 items! After merging overlapping chunk duplicates, retain ALL remaining distinct, concrete issues (typically 55-75% of raw candidates on a rough cut).\n"
        "3. DROP ONLY CLEAR FALSE POSITIVES:\n"
        "   - Dip-to-black transitions, brief dark/black frames between scenes, or end-of-episode black/title cards (intentional style)\n"
        "   - Normal voice-over (VO) / J-cuts continuing over cutaways falsely called audio bleed or lip-sync errors\n"
        "   - Normal scene-to-scene location, time-of-day, or wardrobe transitions across DIFFERENT scenes\n"
        "   - Truly vague remarks with no concrete shot, object, or spoken line referenced\n"
        "4. CALIBRATE SEVERITY: 'critical' for viewer-breaking identity, continuity, visual/OCR, audio, or major clarity/hook/ending issues; 'minor' for secondary polish.\n"
        "5. Keep exact episode timestamps from the HUD/transcript and write ONE crisp, concrete, actionable sentence per issue.\n"
        'Return strict JSON: {"issues": [{"time": 4.4, "shot_id": 2, '
        '"category": "character_consistency|continuity|visual_defects|audio|story", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "boundary|shot|exact", '
        '"description": "One crisp actionable sentence."}]}'
    )

    def __init__(
        self,
        min_confidence: float = 0.55,
        dedup_window_sec: float = 2.0,
        boundary_snap_window_sec: float = 1.25,
        max_issues_per_shot: int = 2,
        enable_llm_critic: bool = True,
    ) -> None:
        self.min_confidence = min_confidence
        self.dedup_window_sec = dedup_window_sec
        self.boundary_snap_window_sec = boundary_snap_window_sec
        self.max_issues_per_shot = max_issues_per_shot
        self.enable_llm_critic = enable_llm_critic

    def _is_low_actionability(self, cand: CandidateIssue) -> bool:
        desc = cand.description.strip()
        if len(desc) < 12:
            return True
        for pat in _VAGUE_PATTERNS:
            if pat.search(desc):
                return True
        if cand.confidence < self.min_confidence:
            return True
        return False

    def _snap_timestamp(self, cand: CandidateIssue, shots: list[ShotInfo], duration: float) -> tuple[float, int | None]:
        """Snap candidate timestamp to exact shot boundary or in-shot moment."""
        clamped = max(0.0, min(duration, float(cand.time))) if duration > 0 else max(0.0, float(cand.time))
        if not shots:
            return round(clamped, 2), cand.shot_id

        shot_by_id = {s.shot_id: s for s in shots}
        desc_lower = cand.description.lower()
        wants_boundary = cand.snap_mode == "boundary" or (
            cand.category == IssueCategory.CONTINUITY.value
            and any(k in desc_lower for k in _BOUNDARY_KEYWORDS)
        )

        # Boundary snapping (shot transitions start at shot_id >= 2)
        if wants_boundary and len(shots) >= 2:
            boundaries = [(s.start_time, s.shot_id) for s in shots[1:]]
            nearest_b_time, nearest_b_sid = min(boundaries, key=lambda pair: abs(pair[0] - clamped))
            if abs(nearest_b_time - clamped) <= self.boundary_snap_window_sec:
                return round(nearest_b_time, 2), nearest_b_sid

        # If shot_id is known, verify timestamp falls inside the shot
        if cand.shot_id is not None and cand.shot_id in shot_by_id:
            target = shot_by_id[cand.shot_id]
            if target.start_time <= clamped <= target.end_time:
                return round(clamped, 2), target.shot_id
            # If slightly outside, snap to boundary (for transitions) or shot midpoint/nearest edge
            if wants_boundary:
                return round(target.start_time, 2), target.shot_id
            if abs(clamped - target.start_time) < abs(clamped - target.end_time):
                return round(target.start_time, 2), target.shot_id
            return round(target.mid_time, 2), target.shot_id

        # Infer owning shot from timestamp
        for s in shots:
            if s.start_time <= clamped <= s.end_time:
                return round(clamped, 2), s.shot_id
        nearest_s = min(shots, key=lambda s: abs(s.mid_time - clamped))
        return round(clamped, 2), nearest_s.shot_id

    def run(
        self,
        candidates: list[CandidateIssue],
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
        *,
        full_video_path: str | None = None,
    ) -> tuple[list[ReviewIssue], PassTelemetry]:
        t0 = time.monotonic()
        working = list(candidates)
        cost_usd = 0.0
        in_tok = 0
        out_tok = 0
        model_used = client.model_name

        # Stage A: Optional LLM Critic pass (media-grounded when native video client + full HUD video exist)
        if self.enable_llm_critic and not client.is_offline and working:
            cand_payload = [
                {
                    "time": round(c.time, 2),
                    "timecode": format_timecode(c.time),
                    "shot_id": c.shot_id,
                    "category": c.category,
                    "severity": c.severity,
                    "confidence": round(c.confidence, 2),
                    "snap_mode": c.snap_mode,
                    "source_pass": c.source_pass,
                    "description": c.description,
                }
                for c in working
            ]
            user_prompt = (
                f"Episode duration: {decomp.metadata.duration:.2f}s ({len(decomp.shots)} shots).\n"
                "The attached video has a top HUD showing exact episode timecode (M:SS.s) and shot ID (S##).\n\n"
                f"Shot boundaries:\n{format_shot_table(decomp.shots, audio.transcript)}\n\n"
                f"Candidate issues ({len(cand_payload)}):\n{json.dumps(cand_payload, indent=2)}\n\n"
                "Verify every candidate directly against the video and audio. DROP any hallucinated, "
                "unverified, redundant, or low-actionability nitpicks (keep only issues a human content "
                "strategist would genuinely flag to an editor). MERGE duplicates from overlapping chunks/passes. "
                "Ensure each surviving timestamp matches the exact HUD timecode of the issue and each description "
                "is one crisp, actionable sentence."
            )
            if full_video_path and client.supports_video and os.path.exists(full_video_path):
                resp = client.analyze_video(
                    self.SYSTEM_PROMPT,
                    user_prompt,
                    video_path=full_video_path,
                    video_fps=1.0,
                    thinking_budget=2048,
                )
            else:
                resp = client.analyze(self.SYSTEM_PROMPT, user_prompt)
            cost_usd = resp.cost_usd
            in_tok = resp.input_tokens
            out_tok = resp.output_tokens
            model_used = resp.model
            critic_cands = _parse_model_candidates(
                resp.parsed_json,
                default_category=IssueCategory.CONTINUITY.value,
                source_pass=self.name,
                default_snap_mode="shot",
            )
            if isinstance(resp.parsed_json, dict) and "issues" in resp.parsed_json:
                # Guard against accidental catastrophic over-pruning of an entire specialist category
                # (e.g., Critic dropping all `story` or `audio` catches from dedicated high-res specialists).
                kept_cats = {c.category for c in critic_cands}
                rescued: list[CandidateIssue] = []
                for cat in (IssueCategory.STORY.value, IssueCategory.AUDIO.value):
                    if cat not in kept_cats:
                        cat_cands = [
                            c for c in working
                            if c.category == cat
                            and c.confidence >= 0.72
                            and not any(kw in c.description.lower() for kw in ("black screen", "black frame", "end card"))
                        ]
                        rescued.extend(cat_cands[:6])
                working = critic_cands + rescued

        # Stage B: Deterministic filtering, timestamp snapping, semantic deduplication & density guard
        filtered: list[tuple[float, int | None, CandidateIssue]] = []
        for cand in working:
            if self._is_low_actionability(cand):
                continue
            snapped_t, owning_sid = self._snap_timestamp(cand, decomp.shots, decomp.metadata.duration)
            filtered.append((snapped_t, owning_sid, cand))

        # Prioritize criticals, higher confidence, and more specific descriptions before deduplicating
        filtered.sort(
            key=lambda item: (
                0 if item[2].severity == IssueSeverity.CRITICAL.value else 1,
                -item[2].confidence,
                -len(item[2].description),
                item[0],
            )
        )

        kept: list[tuple[float, int | None, CandidateIssue, set[str]]] = []
        shot_counts: dict[int, int] = {}

        for snapped_t, owning_sid, cand in filtered:
            tokens = _tokenize(cand.description)
            is_dup = False
            for k_time, k_sid, k_cand, k_tokens in kept:
                dt = abs(snapped_t - k_time)
                sim = _jaccard(tokens, k_tokens)
                same_cat = cand.category == k_cand.category
                same_shot = owning_sid is not None and owning_sid == k_sid
                if same_cat and dt <= self.dedup_window_sec and (dt <= 1.0 or sim >= 0.30):
                    is_dup = True
                    break
                if same_shot and dt <= 1.5 and sim >= 0.50:
                    is_dup = True
                    break
            if is_dup:
                continue

            if owning_sid is not None:
                if shot_counts.get(owning_sid, 0) >= self.max_issues_per_shot:
                    continue
                shot_counts[owning_sid] = shot_counts.get(owning_sid, 0) + 1

            kept.append((snapped_t, owning_sid, cand, tokens))

        # Chronological sort and emit strict ReviewIssue schema objects
        kept.sort(key=lambda item: (item[0], 0 if item[2].severity == IssueSeverity.CRITICAL.value else 1))
        final_issues: list[ReviewIssue] = []
        for snapped_t, _sid, cand, _toks in kept:
            final_issues.append(
                ReviewIssue(
                    time=snapped_t,
                    timecode=format_timecode(snapped_t),
                    category=cand.category,
                    severity=cand.severity,
                    description=_normalize_one_sentence(cand.description),
                )
            )

        elapsed = round(time.monotonic() - t0, 3)
        return final_issues, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=cost_usd,
            input_tokens=in_tok,
            output_tokens=out_tok,
            candidates_produced=len(final_issues),
            model=model_used,
        )


# --- Native Video+Audio Hybrid Analyzers (HUD-Grounded Multi-Pass) ---


def _parse_time_field(item: dict[str, Any]) -> float:
    """Parse float seconds or M:SS.s string timecode from model JSON."""
    raw_t = item.get("time")
    if isinstance(raw_t, (int, float)):
        return max(0.0, float(raw_t))
    if isinstance(raw_t, str) and raw_t.strip():
        s = raw_t.strip()
        if ":" in s:
            parts = s.split(":")
            try:
                if len(parts) == 2:
                    return max(0.0, int(parts[0]) * 60.0 + float(parts[1]))
                if len(parts) == 3:
                    return max(0.0, int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2]))
            except ValueError:
                pass
        try:
            return max(0.0, float(s))
        except ValueError:
            pass
    raw_tc = item.get("timecode")
    if isinstance(raw_tc, str) and ":" in raw_tc:
        parts = raw_tc.strip().split(":")
        try:
            if len(parts) == 2:
                return max(0.0, int(parts[0]) * 60.0 + float(parts[1]))
        except ValueError:
            pass
    return 0.0


def _parse_video_candidates(
    parsed: Any,
    source_pass: str,
    *,
    min_time: float = 0.0,
    max_time: float | None = None,
) -> list[CandidateIssue]:
    """Parse video-analyzer JSON into CandidateIssue objects with M:SS.s fallback & bounds check."""
    if isinstance(parsed, dict):
        raw_list = parsed.get("issues") or parsed.get("findings") or []
    elif isinstance(parsed, list):
        raw_list = parsed
    else:
        return []

    out: list[CandidateIssue] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        desc = str(item.get("description") or "").strip()
        if not desc:
            continue
        t_val = _parse_time_field(item)
        if max_time is not None and t_val > max_time + 1.5:
            # Handle rare case where model emitted chunk-local seconds instead of HUD global time
            if min_time > 0.0 and (t_val + min_time) <= max_time + 1.5:
                t_val = t_val + min_time
            else:
                t_val = min(max_time, t_val)
        elif min_time > 2.0 and t_val < min_time - 1.5 and (t_val + min_time) <= (max_time or 1e9) + 1.5:
            t_val = t_val + min_time

        try:
            cat = normalize_category(str(item.get("category") or "story"))
        except ValueError:
            cat = IssueCategory.STORY.value
        try:
            sev = normalize_severity(str(item.get("severity") or "minor"))
        except ValueError:
            sev = IssueSeverity.MINOR.value
        try:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.78))))
        except (TypeError, ValueError):
            conf = 0.78

        shot_id: int | None = None
        if item.get("shot_id") is not None:
            try:
                shot_id = int(str(item["shot_id"]).lstrip("Ss"))
            except ValueError:
                shot_id = None

        snap = str(item.get("snap_mode") or "exact")
        if snap not in {"boundary", "shot", "exact"}:
            snap = "exact"

        out.append(
            CandidateIssue(
                time=round(max(0.0, t_val), 2),
                category=cat,
                severity=sev,
                description=desc,
                confidence=conf,
                source_pass=source_pass,
                shot_id=shot_id,
                snap_mode=snap,
                evidence=str(item.get("evidence") or ""),
            )
        )
    return out


class DedicatedAudioVoiceAnalyzer:
    """Zero-video audio specialist listening to uncompressed 16kHz WAV + per-line LUFS/WPS telemetry."""

    name = "dedicated_audio_voice"

    SYSTEM_PROMPT = (
        "You are an expert vertical-microdrama AUDIO & VOICE ACTING DIRECTOR listening to an episode's "
        "uncompressed audio track before release. Microdramas use AI-generated TTS voices mixed with music and SFX.\n\n"
        "Listen carefully to EVERY spoken line, voice-over (VO), and word delivery. Flag ONLY concrete, clearly audible "
        "problems a human content strategist would ask the editor to fix:\n"
        "1. Robotic / AI-sounding speech: unnatural synthetic cadence, flat/monotone TTS delivery, no natural pauses between sentences.\n"
        "2. Delivery speed & intelligibility: spoken too fast to understand without captions, swallowed/mumbled words or names, "
        "dropped words (e.g. missing 'the'), or mispronounced words.\n"
        "3. Intonation, word emphasis & emotional tone: stressing the wrong word in a phrase, wrong intonation, or voice emotion "
        "mismatched to the scene (e.g. sounding too upbeat/positive/casual instead of concerned/angry/urgent).\n"
        "4. Accent or voice drift: a character suddenly shifts accent (e.g. unexpected British/English accent) or changes voice.\n"
        "5. Mix & volume: voice-over (VO) or a key line is too quiet/weak/buried under music and hard to hear clearly, or abrupt audio cuts.\n\n"
        "ANCHORING RULES:\n"
        "- Use the timestamped transcript (with LUFS loudness and words/sec) to output exact global episode time in seconds "
        "(e.g. `1:41.9` -> `101.9`).\n"
        "- Quote the exact spoken phrase or word in your one-sentence description.\n"
        "- Do NOT invent issues on clean, natural lines. If the audio is clean, return few or zero issues.\n"
        'Return strict JSON: {"issues": [{"time": 76.5, "timecode": "1:16.5", "category": "audio", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "exact", '
        '"description": "One crisp actionable sentence quoting the line/word and the exact delivery or mix flaw."}]}'
    )

    def _slice_wav_chunk(
        self,
        wav_path: str,
        out_path: str,
        start_sec: float,
        end_sec: float,
    ) -> str | None:
        import wave as _wave

        try:
            with _wave.open(wav_path, "rb") as src:
                sr = src.getframerate()
                nch = src.getnchannels()
                sw = src.getsampwidth()
                nframes = src.getnframes()
                s_f = max(0, min(nframes, int(round(start_sec * sr))))
                e_f = max(s_f, min(nframes, int(round(end_sec * sr))))
                if e_f - s_f < sr // 2:
                    return None
                src.setpos(s_f)
                raw = src.readframes(e_f - s_f)
            with _wave.open(out_path, "wb") as dst:
                dst.setnchannels(nch)
                dst.setsampwidth(sw)
                dst.setframerate(sr)
                dst.writeframes(raw)
            return out_path
        except Exception as exc:
            logger.warning("Failed to slice WAV chunk [%.1f-%.1f]: %s", start_sec, end_sec, exc)
            return None

    def run(
        self,
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
        *,
        work_dir: str | None = None,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        if client.is_offline or not client.supports_audio or not audio.has_audio or not audio.wav_path or not os.path.exists(audio.wav_path):
            return [], PassTelemetry(name=self.name, elapsed_seconds=0.0, model=client.model_name)

        dur = max(audio.duration, decomp.metadata.duration)
        # Split long episodes into overlapping ~65s WAV windows so every spoken line gets full attention
        windows: list[tuple[float, float]] = []
        if dur <= 80.0 or not work_dir:
            windows.append((0.0, dur))
        else:
            step = 58.0
            win_len = 66.0
            st = 0.0
            while st < dur - 5.0:
                en = min(dur, st + win_len)
                if dur - en < 14.0:
                    en = dur
                windows.append((round(st, 2), round(en, 2)))
                if en >= dur - 0.1:
                    break
                st += step

        all_cands: list[CandidateIssue] = []
        total_cost = 0.0
        total_in = 0
        total_out = 0
        model_used = client.model_name

        def _run_window(idx: int, w_start: float, w_end: float) -> tuple[list[CandidateIssue], ModelResponse]:
            wav_arg = audio.wav_path
            if len(windows) > 1 and work_dir:
                chunk_wav = str(Path(work_dir) / f"audio_voice_chunk_{idx:02d}.wav")
                sliced = self._slice_wav_chunk(audio.wav_path, chunk_wav, w_start, w_end)
                if sliced:
                    wav_arg = sliced

            win_segs = [
                seg for seg in audio.transcript if seg.end >= w_start - 0.5 and seg.start <= w_end + 0.5
            ]
            user_prompt = (
                f"Episode duration: {dur:.1f}s. Integrated loudness: {audio.integrated_lufs} LUFS.\n"
                f"This audio window covers global episode timestamps {format_timecode(w_start)} ({w_start:.1f}s) "
                f"to {format_timecode(w_end)} ({w_end:.1f}s).\n"
                "IMPORTANT: Output GLOBAL episode timestamps (matching the transcript below, NOT 0-based offsets).\n\n"
                f"Timestamped transcript with per-line loudness (LUFS) and speech rate (words/sec):\n"
                f"{format_transcript(win_segs)}\n\n"
                "Listen carefully to this uncompressed audio clip and flag every genuine robotic AI voice, "
                "rushed/mumbled/dropped/mispronounced word, wrong word stress/intonation/emotional tone, "
                "accent drift, or quiet/buried VO or dialogue line."
            )
            resp = client.analyze(self.SYSTEM_PROMPT, user_prompt, images=None, audio_path=wav_arg)
            cands = _parse_video_candidates(
                resp.parsed_json,
                source_pass=self.name,
                min_time=w_start,
                max_time=w_end,
            )
            for c in cands:
                c.category = IssueCategory.AUDIO.value
                c.snap_mode = "exact"
            return cands, resp

        if len(windows) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(4, len(windows))) as pool:
                futs = [
                    pool.submit(_run_window, idx, ws, we)
                    for idx, (ws, we) in enumerate(windows, start=1)
                ]
                results = [f.result() for f in futs]
        else:
            results = [_run_window(1, windows[0][0], windows[0][1])]

        for cands, resp in results:
            all_cands.extend(cands)
            total_cost += resp.cost_usd
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            model_used = resp.model

        elapsed = round(time.monotonic() - t0, 3)
        return all_cands, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=round(total_cost, 6),
            input_tokens=total_in,
            output_tokens=total_out,
            candidates_produced=len(all_cands),
            model=model_used,
        )


class MicrodramaDirectorAnalyzer:
    """Watches HUD video+audio strictly as a vertical microdrama content strategist (storytelling, framing, pacing, acting)."""

    name = "microdrama_director"

    SYSTEM_PROMPT = (
        "You are a senior vertical microdrama CONTENT STRATEGIST (TikTok/ReelShort 9:16 phone dramas) reviewing "
        "a rough cut BEFORE release. Another pass already handles audio mixing and pixel glitches — YOUR job is "
        "visual storytelling, short-form pacing, framing, staging, and acting performance.\n\n"
        "Watch every shot carefully (reading exact episode timecode M:SS.s on top-left HUD and shot ID S## on top-right HUD) "
        "and flag concrete editorial problems an editor needs to re-cut or re-generate:\n"
        "1. Visual storytelling & dialogue-visual clarity ('show, don't tell'):\n"
        "   - Dialogue mentions a specific object, clue, person, door, letter, box, ring pulsing, or action, but the shot fails to clearly show it.\n"
        "   - The viewer cannot tell what is happening, what object/room is being shown, who is being introduced, or whose camera/POV we are watching.\n"
        "2. Short-form vertical framing & shot grammar:\n"
        "   - Subject/character stands too far away in a wide shot so we can't see who it is or feel micro-emotions (needs close-ups first, then wide).\n"
        "   - Multiple wide shots in a row, too many back-of-head shots, or empty/off-center composition with nothing in the center of the vertical frame.\n"
        "   - Dialogue shot only from a distant side angle instead of close-up reaction shots.\n"
        "3. Pacing, unnecessary frames & transitions:\n"
        "   - Elongated, slow, or boring static frames that drag momentum in short-form content.\n"
        "   - Unnecessary filler frames that communicate nothing new to the story.\n"
        "   - Rough, abrupt, or choppy scene transitions; jarring front-to-back camera jumps; reaction beats cut too fast to land.\n"
        "4. Acting & emotional continuity:\n"
        "   - Character's facial expression or body language is too casual, blank, or emotionless for a tense/dramatic line.\n"
        "   - Emotional continuity breaks between adjacent shots (e.g. panicked/intense in one shot, suddenly calm/casual in the next).\n\n"
        "DO NOT FLAG THESE INTENTIONAL MICRODRAMA CONVENTIONS (FALSE POSITIVES):\n"
        "- Dip-to-black / brief black frames between scenes, or end-of-episode black/title cards (100% intentional).\n"
        "- Normal voice-over (VO) / J-cuts continuing across a cutaway or different location.\n"
        "- Normal fast montage cuts or rapid B-roll unless the visual content itself is genuinely confusing/unreadable.\n"
        "- Normal wardrobe/lighting changes across DIFFERENT scenes/times of day.\n\n"
        "Scan chronologically across EVERY shot in this ~16s clip and report EVERY genuine, distinct editorial issue you observe "
        "(do not stop after just 1-2 items if multiple distinct shots have real problems; return 0 if the segment is clean).\n"
        "Output exact HUD timestamps (`time` in total seconds, e.g. `1:51.1` -> `111.1`) and ONE crisp actionable sentence per issue.\n"
        'Return strict JSON: {"issues": [{"time": 111.1, "timecode": "1:51.1", "shot_id": 42, '
        '"category": "story|continuity", "severity": "critical|minor", "confidence": 0.0-1.0, '
        '"snap_mode": "shot|boundary", "description": "One crisp actionable sentence."}]}'
    )

    def run_chunk(
        self,
        chunk_path: str,
        chunk_index: int,
        start_time: float,
        end_time: float,
        chunk_shots: list[ShotInfo],
        audio: AudioAnalysisResult,
        decomp: DecompositionResult,
        client: VisionLanguageClient,
        *,
        video_fps: float = 1.5,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        chunk_transcript = [
            seg for seg in audio.transcript if seg.end >= start_time - 0.5 and seg.start <= end_time + 0.5
        ]
        user_prompt = (
            f"Episode duration: {decomp.metadata.duration:.2f}s. "
            f"Segment {chunk_index}: {format_timecode(start_time)} to {format_timecode(end_time)}.\n"
            "Read exact episode timecode (M:SS.s) and shot ID (S##) from the top HUD bar.\n\n"
            f"Shots & dialogue in this segment:\n{format_shot_table(chunk_shots, chunk_transcript)}\n\n"
            "Watch like a vertical microdrama content strategist and flag concrete visual storytelling clarity, "
            "framing/wide-shot, pacing/filler, transition, and acting/emotional-continuity issues."
        )
        t_budget = 512 if "pro" in client.model_name.lower() else 1536
        resp = client.analyze_video(
            self.SYSTEM_PROMPT,
            user_prompt,
            video_path=chunk_path,
            video_fps=video_fps,
            thinking_budget=t_budget,
            media_resolution="MEDIA_RESOLUTION_MEDIUM",
        )
        cands = _parse_video_candidates(
            resp.parsed_json,
            source_pass=f"{self.name}_{chunk_index:02d}",
            min_time=start_time,
            max_time=end_time,
        )
        elapsed = round(time.monotonic() - t0, 3)
        return cands, PassTelemetry(
            name=f"{self.name}_{chunk_index:02d}",
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(cands),
            model=resp.model,
        )


class VideoChunkAuditAnalyzer:
    """Visual Craft, Character Consistency & Physical Continuity Specialist on overlapping HUD MP4 chunks."""

    name = "visual_craft_chunk"

    SYSTEM_PROMPT = (
        "You are a senior visual QA supervisor for AI-generated vertical microdramas inspecting ONLY "
        "CHARACTER CONSISTENCY, PHYSICAL/LIGHTING CONTINUITY, AND VISUAL/OCR DEFECTS.\n"
        "(Separate specialists already handle audio/voice acting and story pacing — do NOT flag audio mix, "
        "voice-overs/J-cuts, or normal fast montage cuts.)\n\n"
        "You are watching a ~28s HUD-annotated clip (exact episode timecode M:SS.s top-left, shot ID S## top-right).\n"
        "Carefully inspect EVERY shot and cut for:\n"
        "1. character_consistency: A character's face identity, hair, outfit, age, or facial details (e.g. dark bags "
        "under eyes, scars, dirt, blood) changing abruptly between shots so they look like a different person or break look continuity.\n"
        "2. continuity: Physical state flips (e.g. wet face/hair suddenly completely dry in the next shot, prop moving/vanishing, "
        "floating/impossible physics like paper hanging in mid-air), lighting flipping dark->light->dark in the same scene, "
        "or impossible spatial movement (walking through an unshown door, characters suddenly not dancing in a dance scene).\n"
        "3. visual_defects: Shots that look noticeably synthetic/plastic/'very AI-generated' compared to cinematic shots, "
        "unrealistic/overly sharp/pasted-on VFX (e.g. fake ghosts, unblended overlays, weak opening VFX), distorted hands/fingers/faces, "
        "visible lip-sync failure on an on-screen speaker, or illegible/too-small/garbled/misspelled on-screen text "
        "(phone screens, letters, envelopes, awkwardly elongated/poorly proportioned name-and-role title overlays).\n\n"
        "DO NOT FLAG:\n"
        "- Dip-to-black transitions, brief black frames between scenes, or end-of-episode black/title cards (intentional).\n"
        "- Normal lighting/location/wardrobe changes across DIFFERENT scenes or flashbacks.\n\n"
        "Read exact episode timecode (M:SS.s) and shot ID (S##) from the top HUD bar (`time` in total seconds).\n"
        "Scan chronologically across EVERY shot in this ~16s clip and report every genuine, viewer-noticeable visual defect, "
        "character look drift, text/OCR flaw, or physical/lighting continuity break (return 0 if the segment is visually clean).\n"
        'Return strict JSON: {"issues": [{"time": 98.7, "timecode": "1:38.7", "shot_id": 28, '
        '"category": "character_consistency|continuity|visual_defects", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "boundary|shot|exact", '
        '"description": "One crisp actionable sentence."}]}'
    )

    def run_chunk(
        self,
        chunk_path: str,
        chunk_index: int,
        start_time: float,
        end_time: float,
        chunk_shots: list[ShotInfo],
        audio: AudioAnalysisResult,
        decomp: DecompositionResult,
        client: VisionLanguageClient,
        *,
        video_fps: float = 2.0,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        chunk_transcript = [
            seg for seg in audio.transcript if seg.end >= start_time - 0.5 and seg.start <= end_time + 0.5
        ]
        user_prompt = (
            f"Episode duration: {decomp.metadata.duration:.2f}s. "
            f"This clip covers {format_timecode(start_time)} to {format_timecode(end_time)} "
            f"(Chunk {chunk_index}).\n"
            "Read the exact episode timecode (M:SS.s) and shot ID (S##) directly from the top HUD bar.\n\n"
            f"Shots in this window:\n{format_shot_table(chunk_shots, chunk_transcript)}\n\n"
            "Watch and listen carefully to every shot and transition in this clip and return ONLY genuine, "
            "actionable issues in strict JSON."
        )
        t_budget = 512 if "pro" in client.model_name.lower() else 1536
        resp = client.analyze_video(
            self.SYSTEM_PROMPT,
            user_prompt,
            video_path=chunk_path,
            video_fps=video_fps,
            thinking_budget=t_budget,
            media_resolution="MEDIA_RESOLUTION_MEDIUM",
        )
        cands = _parse_video_candidates(
            resp.parsed_json,
            source_pass=f"{self.name}_{chunk_index:02d}",
            min_time=start_time,
            max_time=end_time,
        )
        elapsed = round(time.monotonic() - t0, 3)
        return cands, PassTelemetry(
            name=f"{self.name}_{chunk_index:02d}",
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(cands),
            model=resp.model,
        )


class GlobalEpisodeVideoAnalyzer:
    """Watches the complete HUD-annotated episode end-to-end for cross-scene & structural issues."""

    name = "global_episode_video"

    SYSTEM_PROMPT = (
        "You are a lead vertical microdrama content strategist watching a COMPLETE 1-2 minute episode cut end-to-end "
        "with synchronized audio and a burned-in top HUD (M:SS.s timecode on top-left, S## shot ID on top-right).\n\n"
        "A separate pass already inspects local shot-by-shot details. Focus specifically on GLOBAL and CROSS-SCENE issues "
        "that require watching the entire episode:\n"
        "1. Opening hook (first 0-5s): Is the opening frame weak, confusing, static, or failing to hook immediately?\n"
        "2. Ending cliffhanger/payoff (final 5-10s): Is the ending too flat, casual, abrupt, or lacking emotional punch?\n"
        "3. Cross-scene character & voice consistency: Does a character's face, hair, outfit, age/makeup, acting persona, "
        "or voice/accent drift noticeably between early and late scenes?\n"
        "4. Narrative clarity & setup/payoff: Does a later moment feel confusing because an object, room, door, camera POV, "
        "or motivation was never visually established earlier? Does a whole scene drag slowly?\n\n"
        "IMPORTANT: Do NOT flag dip-to-black scene transitions or end-of-episode title/black cards as defects.\n"
        "Read exact episode timestamps (M:SS.s) and shot IDs (S##) from the top HUD bar. "
        "Report ONLY high-signal, genuinely actionable issues (typically 2-8 global findings, or fewer if the cut is strong).\n"
        'Return strict JSON: {"issues": [{"time": 86.8, "timecode": "1:26.8", "shot_id": 34, '
        '"category": "character_consistency|continuity|visual_defects|audio|story", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "shot|boundary|exact", '
        '"description": "One crisp actionable sentence."}]}'
    )

    def run(
        self,
        full_video_path: str,
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
        *,
        video_fps: float = 1.0,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        # Include character strips if available so the global pass can also cross-check recurring faces
        strip_imgs = [
            cl.strip_image_path
            for cl in decomp.character_clusters[:3]
            if cl.strip_image_path and os.path.exists(cl.strip_image_path)
        ]
        user_prompt = (
            f"Complete episode duration: {decomp.metadata.duration:.2f}s ({len(decomp.shots)} shots).\n"
            "Read exact episode timecodes (M:SS.s) and shot IDs (S##) directly from the top HUD bar.\n\n"
            f"Episode shot timeline:\n{format_shot_table(decomp.shots, audio.transcript)}\n\n"
            "Identify only high-signal global/cross-scene issues (opening hook, ending payoff, cross-scene character/voice drift, "
            "narrative setup/clarity gaps, or scene-level pacing drag)."
        )
        resp = client.analyze_video(
            self.SYSTEM_PROMPT,
            user_prompt,
            video_path=full_video_path,
            video_fps=video_fps,
            images=strip_imgs or None,
            thinking_budget=768,
        )
        cands = _parse_video_candidates(
            resp.parsed_json,
            source_pass=self.name,
            min_time=0.0,
            max_time=decomp.metadata.duration,
        )
        elapsed = round(time.monotonic() - t0, 3)
        return cands, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(cands),
            model=resp.model,
        )


class CharacterTimelineProAnalyzer:
    """Dedicated high-res chronological face-sheet specialist for character & facial detail consistency."""

    name = "character_timeline_pro"

    SYSTEM_PROMPT = (
        "You are a senior AI-microdrama visual continuity supervisor inspecting CHRONOLOGICAL HIGH-RES FACE PORTRAIT SHEETS.\n"
        "Each tile is labeled with its exact shot ID and episode timestamp (e.g. `S24 1:07.6`) in chronological order.\n\n"
        "Compare the SAME character across consecutive and recurring shots and flag ONLY unmistakable, clearly visible issues:\n"
        "1. character_consistency: A recurring character's facial identity/structure, age, hairstyle, or look changes so "
        "they look like a different actor/person in specific shots (e.g. during action/dancing scenes or close-ups).\n"
        "2. character_consistency (facial details/makeup/wardrobe within the same scene): Prominent facial features like "
        "heavy dark bags under the eyes, facial wounds/blood/dirt, glasses, or shirt/collar abruptly vanishing or appearing "
        "between shots in the same continuous scene.\n"
        "3. continuity (physical skin/hair state): A character's face/hair is visibly wet with water in one shot and "
        "completely dry in the very next shot of the same scene.\n"
        "4. visual_defects: A close-up portrait exhibits severe uncanny/plastic 'obviously AI-generated' warping or distorted eyes/mouth.\n\n"
        "STRICT ANTI-FALSE-POSITIVE RULES:\n"
        "- Do NOT confuse two DIFFERENT characters in the cast as an identity change.\n"
        "- Do NOT flag normal camera angle, head turn, or lighting/shadow differences across different scenes.\n"
        "- Only flag genuine, clearly visible look breaks (typically 0-4 findings per episode; return `{\"issues\": []}` if consistent).\n"
        'Return strict JSON: {"issues": [{"time": 67.6, "timecode": "1:07.6", "shot_id": 24, '
        '"category": "character_consistency|continuity|visual_defects", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "shot", '
        '"description": "One crisp actionable sentence naming the shot(s) and exact visual change."}]}'
    )

    def run(
        self,
        decomp: DecompositionResult,
        audio: AudioAnalysisResult,
        client: VisionLanguageClient,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        images: list[str] = [p for p in decomp.face_timeline_sheet_paths if os.path.exists(p)][:3]
        if not images:
            images = [
                cl.strip_image_path
                for cl in decomp.character_clusters[:4]
                if cl.strip_image_path and os.path.exists(cl.strip_image_path)
            ]
        if client.is_offline or not images:
            return [], PassTelemetry(name=self.name, elapsed_seconds=0.0, model=client.model_name)

        user_prompt = (
            f"Episode duration: {decomp.metadata.duration:.2f}s ({len(decomp.shots)} shots).\n"
            "Inspect the attached chronological high-res face portrait sheets carefully. "
            "Every tile header shows `S## M:SS.s`. Flag ONLY unmistakable character identity drift, "
            "disappearing facial details (dark eye bags, wounds, wet skin->dry), within-scene outfit breaks, "
            "or severe synthetic AI-face defects."
        )
        if isinstance(client, GeminiClient):
            resp = client.analyze(
                self.SYSTEM_PROMPT,
                user_prompt,
                images=images,
                thinking_budget=512,
                media_resolution="MEDIA_RESOLUTION_HIGH",
            )
        else:
            resp = client.analyze(self.SYSTEM_PROMPT, user_prompt, images=images)

        cands = _parse_video_candidates(
            resp.parsed_json,
            source_pass=self.name,
            min_time=0.0,
            max_time=decomp.metadata.duration,
        )
        elapsed = round(time.monotonic() - t0, 3)
        return cands, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(cands),
            model=resp.model,
        )


class UnifiedProStrategistChunkAnalyzer:
    """Unified high-capability Pro specialist auditing both visual craft and microdrama editorial craft per ~22s chunk."""

    name = "pro_strategist_chunk"

    SYSTEM_PROMPT = (
        "You are a senior vertical AI-microdrama CONTENT STRATEGIST & VISUAL QA LEAD reviewing a rough cut BEFORE release.\n"
        "You are watching a ~22s HUD-annotated clip (exact episode timecode `M:SS.s` on top-left, shot ID `S##` on top-right) "
        "with synchronized audio. (Separate passes already inspect uncompressed WAV voice delivery and full-episode character portrait sheets.)\n\n"
        "Scan CHRONOLOGICALLY across every shot and cut in this window across ALL 4 visual & editorial pillars:\n"
        "1. VISUAL DEFECTS & AI REALISM (`visual_defects`):\n"
        "   - Shots that look noticeably synthetic/plastic/'very AI-generated' compared to cinematic shots, or unrealistic/too-sharp/pasted-on VFX (e.g. fake ghosts, unblended glows).\n"
        "   - Distorted hands/fingers/faces or obvious lip-sync failure when an on-screen character speaks.\n"
        "   - Garbled, misspelled, illegible, or too-small on-screen text (phones, letters, envelopes, awkwardly elongated/poorly proportioned name/role title cards).\n"
        "2. CONTINUITY, SPATIAL LOGIC & TRANSITIONS (`continuity`):\n"
        "   - Physical state flips (wet face/hair suddenly dry, props vanishing/moving, floating/impossible physics like paper hanging in mid-air), or abrupt dark<->light lighting flips within the same scene.\n"
        "   - Jarring front-to-back camera jumps, choppy/abrupt cuts, confusing camera POV (unclear whose camera is filming), or broken physical/scene logic (e.g. characters suddenly not dancing in a dance scene, walking through an unshown door).\n"
        "3. CHARACTER CONSISTENCY (`character_consistency`):\n"
        "   - Character's face, hair, outfit, or key facial details (e.g. dark eye bags, wounds) changing noticeably between shots in this window.\n"
        "4. VISUAL STORYTELLING, FRAMING, RHYTHM & ACTING (`story`):\n"
        "   - Dialogue-visual disconnect ('show, don't tell'): dialogue mentions a specific object/clue/action/person (letter, box, clerk, door, ring pulsing, salt lines) that the visuals fail to show clearly, or viewer cannot tell what is happening / who is being introduced.\n"
        "   - Vertical framing: subject too far away in wide shots instead of close-ups, consecutive wide shots, excessive back-of-head shots, empty/off-center composition, or dialogue stuck on distant side angles.\n"
        "   - Short-form rhythm & acting: elongated/slow static frames, unnecessary dead filler frames that add nothing, reaction beats cut too fast to land, or flat/casual facial emotion that breaks emotional continuity.\n\n"
        "STRICT ANTI-FALSE-POSITIVE RULES (DO NOT FLAG):\n"
        "- Dip-to-black transitions, brief black frames between scenes, or end-of-episode black/title cards (intentional microdrama style!).\n"
        "- Normal voice-over (VO) / J-cuts continuing over cutaways (do NOT call them audio bleed or lip-sync errors!).\n"
        "- Normal wardrobe/lighting/location changes across DIFFERENT scenes or flashbacks.\n"
        "- Pure audio/TTS/volume issues (handled by the dedicated uncompressed-WAV Audio Specialist).\n"
        "- If this ~22s window is clean and well-edited, return `{\"issues\": []}`.\n\n"
        "Always read exact episode timecode (`M:SS.s`) and shot ID (`S##`) from the top HUD (`time` in total seconds, e.g. `1:38.7` -> `98.7`). "
        "Write each description as ONE crisp, concrete, actionable sentence.\n"
        'Return strict JSON: {"issues": [{"time": 18.5, "timecode": "0:18.5", "shot_id": 8, '
        '"category": "character_consistency|continuity|visual_defects|story", '
        '"severity": "critical|minor", "confidence": 0.0-1.0, "snap_mode": "boundary|shot|exact", '
        '"description": "One crisp actionable sentence."}]}'
    )

    def run_chunk(
        self,
        chunk_path: str,
        chunk_index: int,
        start_time: float,
        end_time: float,
        chunk_shots: list[ShotInfo],
        audio: AudioAnalysisResult,
        decomp: DecompositionResult,
        client: VisionLanguageClient,
        *,
        video_fps: float = 2.0,
    ) -> tuple[list[CandidateIssue], PassTelemetry]:
        t0 = time.monotonic()
        chunk_transcript = [
            seg for seg in audio.transcript if seg.end >= start_time - 0.5 and seg.start <= end_time + 0.5
        ]
        user_prompt = (
            f"Episode duration: {decomp.metadata.duration:.2f}s. "
            f"Chunk {chunk_index}: {format_timecode(start_time)} to {format_timecode(end_time)}.\n"
            "Read exact episode timecode (M:SS.s) and shot ID (S##) from the top HUD bar.\n\n"
            f"Shots & aligned dialogue in this window:\n{format_shot_table(chunk_shots, chunk_transcript)}\n\n"
            "Scan every shot chronologically and report ONLY genuine, concrete, editor-actionable visual, "
            "continuity, character, storytelling, framing, rhythm, or acting issues."
        )
        t_budget = 768 if "pro" in client.model_name.lower() else 1536
        resp = client.analyze_video(
            self.SYSTEM_PROMPT,
            user_prompt,
            video_path=chunk_path,
            video_fps=video_fps,
            thinking_budget=t_budget,
            media_resolution="MEDIA_RESOLUTION_MEDIUM",
        )
        cands = _parse_video_candidates(
            resp.parsed_json,
            source_pass=f"{self.name}_{chunk_index:02d}",
            min_time=start_time,
            max_time=end_time,
        )
        elapsed = round(time.monotonic() - t0, 3)
        return cands, PassTelemetry(
            name=f"{self.name}_{chunk_index:02d}",
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(cands),
            model=resp.model,
        )


class NaiveWholeVideoAnalyzer:
    """Single-pass baseline: sends the raw video once with a single prompt (for A/B benchmarking)."""

    name = "naive_single_pass"

    SYSTEM_PROMPT = (
        "You are reviewing a vertical AI-generated microdrama episode before release. "
        "Watch the video and return a JSON list of timecoded issues across character_consistency, "
        "continuity, visual_defects, audio, and story. Each issue needs time (seconds), timecode (M:SS.s), "
        "category, severity (critical or minor), and a one-sentence description.\n"
        'Return strict JSON: {"issues": [{"time": 12.4, "timecode": "0:12.4", '
        '"category": "continuity", "severity": "critical", "description": "One sentence."}]}'
    )

    def run(
        self,
        video_path: str,
        duration: float,
        client: VisionLanguageClient,
        *,
        video_fps: float = 1.0,
    ) -> tuple[list[ReviewIssue], PassTelemetry]:
        t0 = time.monotonic()
        user_prompt = (
            f"This episode is {duration:.2f} seconds long. Watch the entire video and list all concrete "
            "issues a content strategist should flag."
        )
        resp = client.analyze_video(
            self.SYSTEM_PROMPT,
            user_prompt,
            video_path=video_path,
            video_fps=video_fps,
            thinking_budget=1024,
        )
        cands = _parse_video_candidates(
            resp.parsed_json,
            source_pass=self.name,
            min_time=0.0,
            max_time=duration,
        )
        issues = [
            ReviewIssue(
                time=min(duration, max(0.0, c.time)),
                timecode=format_timecode(min(duration, max(0.0, c.time))),
                category=c.category,
                severity=c.severity,
                description=_normalize_one_sentence(c.description),
            )
            for c in sorted(cands, key=lambda x: x.time)
        ]
        elapsed = round(time.monotonic() - t0, 3)
        return issues, PassTelemetry(
            name=self.name,
            elapsed_seconds=elapsed,
            cost_usd=resp.cost_usd,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            candidates_produced=len(issues),
            model=resp.model,
        )
