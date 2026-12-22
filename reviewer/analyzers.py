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
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
}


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
    """Protocol for multimodal vision/audio/text LLM clients."""

    provider_name: str = "base"
    model_name: str = "unknown"
    supports_audio: bool = False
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
    """Google Gemini multimodal client (native vision + audio) using google-genai SDK or REST."""

    provider_name = "gemini"
    supports_audio = True
    is_offline = False

    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        self.model_name = model

    def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[str] | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY must be set for GeminiClient")
        if requests is None:
            raise RuntimeError("requests package is required for GeminiClient")

        t0 = time.monotonic()
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for img_path in images or []:
            p = Path(img_path)
            if p.exists():
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                parts.append({"inline_data": {"mime_type": mime, "data": b64}})

        if audio_path and Path(audio_path).exists():
            b64_a = base64.b64encode(Path(audio_path).read_bytes()).decode("ascii")
            parts.append({"inline_data": {"mime_type": "audio/wav", "data": b64_a}})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.15,
                "responseMimeType": "application/json",
            },
        }
        resp = requests.post(url, params={"key": self.api_key}, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        elapsed = round(time.monotonic() - t0, 3)

        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0))
        cost = estimate_token_cost(self.model_name, in_tok, out_tok)

        text_chunks: list[str] = []
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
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
            model=self.model_name,
        )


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
    prov = provider.strip().lower()
    if prov in {"offline", "heuristic", "none"}:
        return OfflineHeuristicClient()
    if prov == "gemini":
        return GeminiClient(model=model or "gemini-2.5-flash")
    if prov == "openai":
        return OpenAIClient(model=model or "gpt-4o")

    # Auto-detect credentials
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return GeminiClient(model=model or "gemini-2.5-flash")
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
        "You are the lead microdrama QA editor running the final CRITIC & DEDUPLICATION pass. "
        "You receive candidate issues from 5 specialized analyzers along with the shot boundary table. "
        "Your job is to maximize precision (eliminate false positives!) while keeping every genuine, actionable issue:\n"
        "1. DROP vague, speculative, redundant, or low-actionability nitpicks.\n"
        "2. MERGE duplicate candidates describing the same moment across passes.\n"
        "3. CALIBRATE severity: 'critical' for viewer-breaking character drift, clear continuity/prop breaks, "
        "bad anatomy/illegible key text, inaudible/broken audio, or dead opening/ending; 'minor' for secondary polish.\n"
        "4. SNAP each timestamp precisely to the exact shot boundary (for cuts/transitions) or moment inside the shot.\n"
        "5. REWRITE each description as one concise, concrete, actionable sentence.\n"
        "Return strict JSON: "
        '{"issues": [{"time": 4.4, "shot_id": 2, "category": "character_consistency|continuity|visual_defects|audio|story", '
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
    ) -> tuple[list[ReviewIssue], PassTelemetry]:
        t0 = time.monotonic()
        working = list(candidates)
        cost_usd = 0.0
        in_tok = 0
        out_tok = 0
        model_used = client.model_name

        # Stage A: Optional LLM Critic pass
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
                f"Episode duration: {decomp.metadata.duration:.2f}s.\n\n"
                f"Shot boundaries:\n{format_shot_table(decomp.shots, audio.transcript)}\n\n"
                f"Candidate issues ({len(cand_payload)}):\n{json.dumps(cand_payload, indent=2)}\n\n"
                "Calibrate confidence, eliminate false positives, deduplicate, snap timestamps, and return the final issue list."
            )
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
                working = critic_cands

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
