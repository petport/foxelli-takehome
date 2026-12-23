"""Pluggable review engine adapter for the Episode Inspector web application.

Dynamically discovers and invokes `reviewer.pipeline` or `reviewer.cli` when
present in the Python environment, and falls back (or switches explicitly) to
a deterministic fixture/mock backend for standalone local runs and tests.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional, Protocol, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

SeverityType = Literal["critical", "minor"]

STANDARD_CATEGORIES: tuple[str, ...] = (
    "Character consistency",
    "Continuity",
    "Visual defects",
    "Audio",
    "Story",
)

_CATEGORY_ALIASES: dict[str, str] = {
    "character consistency": "Character consistency",
    "character_consistency": "Character consistency",
    "character-consistency": "Character consistency",
    "character": "Character consistency",
    "face consistency": "Character consistency",
    "continuity": "Continuity",
    "prop continuity": "Continuity",
    "lighting continuity": "Continuity",
    "visual defects": "Visual defects",
    "visual_defects": "Visual defects",
    "visual-defects": "Visual defects",
    "visual defect": "Visual defects",
    "visual_defect": "Visual defects",
    "visual": "Visual defects",
    "artifact": "Visual defects",
    "glitch": "Visual defects",
    "lip-sync": "Visual defects",
    "lipsync": "Visual defects",
    "audio": "Audio",
    "sound": "Audio",
    "voice": "Audio",
    "music": "Audio",
    "story": "Story",
    "pacing": "Story",
    "narrative": "Story",
    "hook": "Story",
}

_SEVERITY_ALIASES: dict[str, SeverityType] = {
    "critical": "critical",
    "high": "critical",
    "major": "critical",
    "severe": "critical",
    "blocker": "critical",
    "error": "critical",
    "minor": "minor",
    "low": "minor",
    "medium": "minor",
    "moderate": "minor",
    "warning": "minor",
    "warn": "minor",
    "info": "minor",
    "nit": "minor",
}

ProgressCallback = Callable[[int, str], Union[None, Awaitable[None]]]


class ReviewEngineError(RuntimeError):
    """Base error raised when a review engine execution fails."""


class ReviewEngineUnavailableError(ReviewEngineError):
    """Raised when an explicitly requested review engine is not available."""


def format_timecode(seconds: float) -> str:
    """Format non-negative seconds into canonical M:SS.s (or H:MM:SS.s) timecode."""
    clamped = max(0.0, float(seconds))
    total_tenths = int(round(clamped * 10.0))
    total_minutes, rem_tenths = divmod(total_tenths, 600)
    whole_seconds, tenths = divmod(rem_tenths, 10)
    if total_minutes >= 60:
        hours, minutes = divmod(total_minutes, 60)
        return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{tenths}"
    return f"{total_minutes}:{whole_seconds:02d}.{tenths}"


def parse_timecode_to_seconds(value: Union[str, int, float]) -> float:
    """Parse M:SS.s, MM:SS, HH:MM:SS.ms, or numeric string/number into seconds."""
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(f"Timestamp must be non-negative, got {value}")
        return float(value)

    raw = str(value).strip().replace(",", ".")
    if not raw:
        raise ValueError("Empty timecode value")

    if ":" not in raw:
        parsed = float(raw)
        if parsed < 0:
            raise ValueError(f"Timestamp must be non-negative, got {parsed}")
        return parsed

    parts = raw.split(":")
    if len(parts) == 2:
        minutes = int(parts[0])
        sec = float(parts[1])
        total = minutes * 60.0 + sec
    elif len(parts) == 3:
        hours = int(parts[0])
        minutes = int(parts[1])
        sec = float(parts[2])
        total = hours * 3600.0 + minutes * 60.0 + sec
    else:
        raise ValueError(f"Invalid timecode format: {value!r}")

    if total < 0:
        raise ValueError(f"Timestamp must be non-negative, got {total}")
    return total


def normalize_category(raw_category: Any) -> str:
    """Normalize an issue category to standard labels while preserving custom names."""
    text = str(raw_category or "").strip()
    if not text:
        return "Visual defects"
    key = re.sub(r"\s+", " ", text.lower())
    if key in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[key]
    cleaned = re.sub(r"[_-]+", " ", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[0].upper() + cleaned[1:]


def normalize_severity(raw_severity: Any, *, strict: bool = False) -> SeverityType:
    """Normalize severity strings into 'critical' or 'minor'."""
    text = str(raw_severity or "").strip().lower()
    if strict:
        if text not in ("critical", "minor"):
            raise ValueError(f"Severity must be 'critical' or 'minor', got {raw_severity!r}")
        return "critical" if text == "critical" else "minor"

    if text in _SEVERITY_ALIASES:
        return _SEVERITY_ALIASES[text]
    return "minor"


_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\betc\.)(?<=[.!?])\s+(?=[A-Za-z0-9\"'(])",
    re.IGNORECASE,
)


def normalize_one_sentence(raw_text: Any) -> str:
    """Normalize a raw note into a clean, non-empty single-sentence description."""
    text = str(raw_text or "").strip()
    text = re.sub(r"^[\-\*\u2022]+\s*", "", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.rstrip("\\").strip()
    if not text:
        raise ValueError("Issue description must not be empty")

    parts = _SENTENCE_SPLIT_RE.split(text)
    first = parts[0].strip() if parts else text
    if not first:
        first = text

    if first[-1] not in ".!?":
        first = f"{first}."
    return first


def probe_mp4_duration_sec(video_path: Path) -> Optional[float]:
    """Extract duration in seconds from an ISO-BMFF / MP4 `mvhd` atom without external binaries."""
    try:
        file_size = video_path.stat().st_size
        if file_size < 16:
            return None
        with video_path.open("rb") as fp:
            return _scan_boxes_for_mvhd(fp, 0, file_size)
    except OSError:
        return None


def _read_box_header(fp: Any, offset: int, limit: int) -> Optional[tuple[str, int, int]]:
    """Read an MP4 box header at `offset`, returning (box_type, payload_start, box_end)."""
    if offset + 8 > limit:
        return None
    fp.seek(offset)
    header = fp.read(8)
    if len(header) < 8:
        return None
    size, raw_type = struct.unpack(">I4s", header)
    box_type = raw_type.decode("latin1", errors="replace")
    header_len = 8

    if size == 1:
        if offset + 16 > limit:
            return None
        ext = fp.read(8)
        if len(ext) < 8:
            return None
        (size,) = struct.unpack(">Q", ext)
        header_len = 16
    elif size == 0:
        size = limit - offset

    if size < header_len or offset + size > limit:
        return None
    return box_type, offset + header_len, offset + size


def _scan_boxes_for_mvhd(fp: Any, start: int, end: int) -> Optional[float]:
    offset = start
    while offset + 8 <= end:
        box = _read_box_header(fp, offset, end)
        if box is None:
            return None
        box_type, payload_start, box_end = box
        if box_type == "moov":
            found = _scan_boxes_for_mvhd(fp, payload_start, box_end)
            if found is not None:
                return found
        elif box_type == "mvhd":
            return _parse_mvhd_payload(fp, payload_start, box_end)
        offset = box_end
    return None


def _parse_mvhd_payload(fp: Any, start: int, end: int) -> Optional[float]:
    length = end - start
    if length < 20:
        return None
    fp.seek(start)
    version_flags = fp.read(4)
    if len(version_flags) < 4:
        return None
    version = version_flags[0]
    if version == 0:
        data = fp.read(16)
        if len(data) < 16:
            return None
        _, _, timescale, duration = struct.unpack(">IIII", data)
    elif version == 1:
        if length < 32:
            return None
        data = fp.read(28)
        if len(data) < 28:
            return None
        _, _, timescale, duration = struct.unpack(">QQIQ", data)
    else:
        return None

    if timescale == 0 or duration == 0xFFFFFFFF or duration == 0xFFFFFFFFFFFFFFFF:
        return None
    result = float(duration) / float(timescale)
    return round(result, 3) if result > 0 else None


class ReviewIssue(BaseModel):
    """Canonical validated schema for a single episode review issue."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, description="Unique issue ID within the review")
    timestamp_sec: float = Field(..., ge=0.0, description="Timestamp in seconds")
    timecode: str = Field(..., min_length=3, description="Formatted timecode (e.g. 0:16.3)")
    category: str = Field(..., min_length=1, description="Issue category")
    severity: SeverityType = Field(..., description="Issue severity: critical or minor")
    description: str = Field(..., min_length=1, description="One-sentence actionable description")

    @field_validator("description")
    @classmethod
    def _validate_single_sentence(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Description cannot be empty")
        if "\n" in cleaned:
            raise ValueError("Description must be a single sentence without newlines")
        sentences = _SENTENCE_SPLIT_RE.split(cleaned)
        if len(sentences) > 1:
            raise ValueError("Description must be a single sentence")
        return cleaned


class ReviewResult(BaseModel):
    """Normalized output produced by `ReviewEngineAdapter.analyze`."""

    model_config = ConfigDict(extra="forbid")

    engine: str
    duration_sec: float = Field(..., gt=0.0)
    cost_usd: Optional[float] = Field(default=None, ge=0.0)
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    telemetry: Optional[dict[str, Any]] = None
    issues: list[ReviewIssue] = Field(default_factory=list)


class ReviewBackend(Protocol):
    """Protocol implemented by pluggable review execution backends."""

    name: str

    async def review(
        self,
        video_path: Path,
        *,
        duration_sec: Optional[float] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Any:
        ...


async def _emit_progress(
    callback: Optional[ProgressCallback],
    progress: int,
    stage: str,
) -> None:
    if callback is None:
        return
    maybe_coro = callback(progress, stage)
    if inspect.isawaitable(maybe_coro):
        await maybe_coro


class PipelineReviewBackend:
    """Dynamically invokes an in-process Python `reviewer.pipeline` module."""

    def __init__(self, module_name: str = "reviewer.pipeline") -> None:
        self.module_name = module_name
        self.name = module_name

    def is_available(self) -> bool:
        try:
            return importlib.util.find_spec(self.module_name) is not None
        except (ModuleNotFoundError, ValueError):
            return False

    def _load_module(self) -> Any:
        try:
            return importlib.import_module(self.module_name)
        except ImportError as exc:
            raise ReviewEngineUnavailableError(
                f"Module {self.module_name!r} could not be imported: {exc}"
            ) from exc

    def _resolve_callable(self, module: Any) -> Callable[..., Any]:
        fn_candidates = (
            "review_episode",
            "review_video",
            "run_pipeline",
            "analyze_episode",
            "analyze_video",
            "review",
            "run",
        )
        cls_candidates = (
            "EpisodeReviewPipeline",
            "ReviewPipeline",
            "EpisodeReviewer",
            "VideoReviewer",
            "Pipeline",
            "Reviewer",
        )
        method_candidates = ("run", "review_episode", "review_video", "review", "analyze")

        # If a function candidate was explicitly injected/monkeypatched onto the module,
        # honor it directly; otherwise prefer EpisodeReviewPipeline when available so full
        # PipelineOutput cost/latency/pass telemetry is preserved.
        mod_name = getattr(module, "__name__", None)
        for attr in fn_candidates:
            target = getattr(module, attr, None)
            if callable(target) and not inspect.isclass(target):
                target_mod = getattr(target, "__module__", None)
                if not inspect.isclass(getattr(module, "EpisodeReviewPipeline", None)) or (
                    mod_name and target_mod != mod_name
                ):
                    return target

        for cls_name in cls_candidates:
            cls_obj = getattr(module, cls_name, None)
            if inspect.isclass(cls_obj):
                instance = cls_obj()
                for method_name in method_candidates:
                    method = getattr(instance, method_name, None)
                    if callable(method):
                        return method

        for attr in fn_candidates:
            target = getattr(module, attr, None)
            if callable(target) and not inspect.isclass(target):
                return target

        raise ReviewEngineUnavailableError(
            f"No supported review entrypoint found on module {self.module_name!r}"
        )

    async def review(
        self,
        video_path: Path,
        *,
        duration_sec: Optional[float] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Any:
        await _emit_progress(on_progress, 5, "Starting episode analysis...")
        module = self._load_module()
        entrypoint = self._resolve_callable(module)

        def _sync_progress_bridge(pct: int, stage_text: str) -> None:
            if on_progress is None:
                return
            maybe_coro = on_progress(pct, stage_text)
            if inspect.isawaitable(maybe_coro):
                try:
                    asyncio.run(maybe_coro)
                except RuntimeError:
                    pass

        kwargs: dict[str, Any] = {}
        supports_live_progress = False
        try:
            sig = inspect.signature(entrypoint)
            params = sig.parameters
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if "on_progress" in params:
                kwargs["on_progress"] = (
                    on_progress if inspect.iscoroutinefunction(entrypoint) else _sync_progress_bridge
                )
                supports_live_progress = True
            elif "progress_callback" in params:
                kwargs["progress_callback"] = (
                    on_progress if inspect.iscoroutinefunction(entrypoint) else _sync_progress_bridge
                )
                supports_live_progress = True
            if duration_sec is not None and "duration_sec" in params:
                kwargs["duration_sec"] = duration_sec

            first_positional = next(
                (
                    p
                    for p in params.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ),
                None,
            )
            arg_value: Union[Path, str] = video_path
            if first_positional is not None and first_positional.annotation in (str, "str"):
                arg_value = str(video_path)
        except (TypeError, ValueError):
            arg_value = str(video_path)

        if not supports_live_progress:
            await _emit_progress(on_progress, 35, "Reviewing visuals, audio & story...")
        if inspect.iscoroutinefunction(entrypoint):
            result = await entrypoint(arg_value, **kwargs)
        else:
            result = await asyncio.to_thread(entrypoint, arg_value, **kwargs)
            if inspect.isawaitable(result):
                result = await result

        await _emit_progress(on_progress, 96, "Formatting final review notes...")
        return result


class CliReviewBackend:
    """Dynamically invokes `reviewer.cli` via callable entrypoint or subprocess."""

    def __init__(
        self,
        module_name: str = "reviewer.cli",
        timeout_sec: float = 300.0,
    ) -> None:
        self.module_name = module_name
        self.name = module_name
        self.timeout_sec = timeout_sec

    def is_available(self) -> bool:
        try:
            return importlib.util.find_spec(self.module_name) is not None
        except (ModuleNotFoundError, ValueError):
            return False

    async def review(
        self,
        video_path: Path,
        *,
        duration_sec: Optional[float] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Any:
        if not self.is_available():
            raise ReviewEngineUnavailableError(f"CLI module {self.module_name!r} is not installed")

        await _emit_progress(on_progress, 20, "Launching reviewer CLI...")
        module = importlib.import_module(self.module_name)
        for fn_name in ("review_episode", "review_file", "run_review", "review_video", "analyze_file"):
            fn = getattr(module, fn_name, None)
            if callable(fn):
                await _emit_progress(on_progress, 45, "Running CLI analysis in-process...")
                if inspect.iscoroutinefunction(fn):
                    return await fn(str(video_path))
                res = await asyncio.to_thread(fn, str(video_path))
                if inspect.isawaitable(res):
                    res = await res
                return res

        await _emit_progress(on_progress, 45, "Executing reviewer CLI subprocess...")
        return await asyncio.to_thread(self._run_subprocess, video_path)

    def _run_subprocess(self, video_path: Path) -> Any:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            out_path = Path(tmp.name)

        try:
            commands = [
                [sys.executable, "-m", self.module_name, str(video_path), "--output", str(out_path)],
                [sys.executable, "-m", self.module_name, str(video_path), "--json"],
                [sys.executable, "-m", self.module_name, str(video_path)],
            ]
            last_error = ""
            for cmd in commands:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    check=False,
                )
                if proc.returncode != 0:
                    last_error = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                    continue

                if out_path.exists() and out_path.stat().st_size > 0:
                    return json.loads(out_path.read_text(encoding="utf-8"))

                stdout = proc.stdout.strip()
                if stdout:
                    return self._extract_json_from_stdout(stdout)

            raise ReviewEngineError(
                f"CLI {self.module_name!r} failed to produce JSON output: {last_error}"
            )
        finally:
            out_path.unlink(missing_ok=True)

    @staticmethod
    def _extract_json_from_stdout(stdout: str) -> Any:
        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            for start_char, end_char in (("{", "}"), ("[", "]")):
                start = stdout.find(start_char)
                end = stdout.rfind(end_char)
                if start != -1 and end > start:
                    return json.loads(stdout[start : end + 1])
            raise


_FIXTURE_ISSUE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "ratio": 0.08,
        "category": "Story",
        "severity": "minor",
        "variants": (
            "Opening establishing shot holds too long before introducing the protagonist's conflict.",
            "Opening wide shot delays the dramatic hook and should start directly on the close-up reaction.",
        ),
    },
    {
        "ratio": 0.23,
        "category": "Character consistency",
        "severity": "critical",
        "variants": (
            "Lead character's facial structure and hairstyle shift noticeably after the reverse-angle cut.",
            "Protagonist's collar and earring design change between consecutive dialogue shots.",
        ),
    },
    {
        "ratio": 0.41,
        "category": "Visual defects",
        "severity": "critical",
        "variants": (
            "Character's left hand exhibits distorted extra fingers while gripping the doorframe.",
            "Lip-sync drifts visibly out of alignment with the spoken dialogue line in the medium close-up.",
        ),
    },
    {
        "ratio": 0.58,
        "category": "Continuity",
        "severity": "critical",
        "variants": (
            "Tabletop prop disappears in the wide shot immediately after being placed down in close-up.",
            "Window lighting jumps abruptly from warm sunset to cool daylight across adjacent shots.",
        ),
    },
    {
        "ratio": 0.74,
        "category": "Audio",
        "severity": "minor",
        "variants": (
            "Dialogue voiceover cuts off abruptly with an audible room-tone drop before the reaction shot.",
            "Background ambience jumps in volume across the scene transition without a crossfade.",
        ),
    },
    {
        "ratio": 0.89,
        "category": "Story",
        "severity": "minor",
        "variants": (
            "Final reveal shot cuts away too quickly for the episode cliffhanger expression to register.",
            "Closing confrontation beat lacks a tight reaction close-up to land the cliffhanger tension.",
        ),
    },
)


class FixtureReviewBackend:
    """Deterministic standalone review backend for offline use and automated tests."""

    name = "fixture"

    def __init__(
        self,
        *,
        issues: Optional[Sequence[dict[str, Any]]] = None,
        fixture_path: Optional[Path] = None,
        step_delay_sec: float = 0.03,
    ) -> None:
        self._static_issues = list(issues) if issues is not None else None
        self.fixture_path = Path(fixture_path) if fixture_path is not None else None
        self.step_delay_sec = max(0.0, float(step_delay_sec))

    async def review(
        self,
        video_path: Path,
        *,
        duration_sec: Optional[float] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        stages = (
            (20, "Extracting shot boundaries and keyframes..."),
            (55, "Checking character consistency and visual defects..."),
            (85, "Evaluating continuity, audio transitions, and pacing..."),
        )
        for pct, label in stages:
            await _emit_progress(on_progress, pct, label)
            if self.step_delay_sec > 0:
                await asyncio.sleep(self.step_delay_sec)

        effective_duration = duration_sec if (duration_sec and duration_sec > 0) else 75.0

        if self._static_issues is not None:
            return {"duration_sec": effective_duration, "issues": list(self._static_issues)}

        if self.fixture_path is not None:
            return self._load_from_fixture_file(self.fixture_path, effective_duration)

        digest = self._hash_file(video_path)
        generated = self._generate_deterministic_issues(digest, effective_duration)
        return {"duration_sec": effective_duration, "issues": generated}

    @staticmethod
    def _hash_file(video_path: Path) -> bytes:
        hasher = hashlib.sha256()
        with video_path.open("rb") as fp:
            while True:
                chunk = fp.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.digest()

    @staticmethod
    def _load_from_fixture_file(fixture_path: Path, duration_sec: float) -> dict[str, Any]:
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return {"duration_sec": duration_sec, "issues": payload}
        if isinstance(payload, dict):
            if "issues" in payload:
                return payload
            if "versions" in payload and isinstance(payload["versions"], list):
                for version_entry in reversed(payload["versions"]):
                    notes = version_entry.get("notes") or []
                    if notes:
                        mapped = [
                            {
                                "timestamp_sec": note.get("time", 0.0),
                                "timecode": note.get("timecode"),
                                "category": _infer_category_from_text(note.get("text", "")),
                                "severity": _infer_severity_from_text(note.get("text", "")),
                                "description": note.get("text", ""),
                            }
                            for note in notes
                        ]
                        return {"duration_sec": duration_sec, "issues": mapped}
        raise ReviewEngineError(f"Unsupported fixture JSON structure in {fixture_path}")

    @staticmethod
    def _generate_deterministic_issues(
        digest: bytes,
        duration_sec: float,
    ) -> list[dict[str, Any]]:
        issues: list[dict[str, Any]] = []
        usable_span = max(duration_sec, 6.0)
        for idx, template in enumerate(_FIXTURE_ISSUE_TEMPLATES):
            byte_val = digest[idx % len(digest)]
            jitter = ((byte_val / 255.0) - 0.5) * 0.04
            ratio = min(0.96, max(0.03, template["ratio"] + jitter))
            ts = round(min(duration_sec, max(0.1, usable_span * ratio)), 1)
            variants = template["variants"]
            chosen_description = variants[byte_val % len(variants)]
            issues.append(
                {
                    "timestamp_sec": ts,
                    "timecode": format_timecode(ts),
                    "category": template["category"],
                    "severity": template["severity"],
                    "description": chosen_description,
                }
            )
        return issues


def _infer_category_from_text(text: str) -> str:
    lowered = text.lower()
    if any(k in lowered for k in ("continuity", "wet", "missing", "prop", "light", "location")):
        return "Continuity"
    if any(k in lowered for k in ("vo", "voice", "audio", "sound", "volume", "speaking")):
        return "Audio"
    if any(k in lowered for k in ("hand", "finger", "distort", "glitch", "lip", "text", "typo", "uninvitid")):
        return "Visual defects"
    if any(k in lowered for k in ("look", "face", "hair", "outfit", "previous episode", "gaze")):
        return "Character consistency"
    return "Story"


def _infer_severity_from_text(text: str) -> SeverityType:
    lowered = text.lower()
    if any(k in lowered for k in ("continuity", "distort", "different", "remove", "not clear", "nothing")):
        return "critical"
    return "minor"


class ReviewEngineAdapter:
    """Clean pluggable adapter mediating between the FastAPI web app and review engines.

    Modes:
    - `"auto"` (default): dynamically uses `reviewer.pipeline` if available, else
      `reviewer.cli` if available, else `FixtureReviewBackend`.
    - `"pipeline"`: requires `reviewer.pipeline`.
    - `"cli"`: requires `reviewer.cli`.
    - `"fixture"` / `"mock"`: uses deterministic `FixtureReviewBackend`.
    """

    def __init__(
        self,
        *,
        mode: Optional[str] = None,
        backend: Optional[ReviewBackend] = None,
        pipeline_module: str = "reviewer.pipeline",
        cli_module: str = "reviewer.cli",
        fixture_path: Optional[Union[str, Path]] = None,
        step_delay_sec: Optional[float] = None,
    ) -> None:
        env_mode = os.environ.get("REVIEW_ENGINE_MODE", "auto")
        self.mode = (mode or env_mode or "auto").strip().lower()
        self._explicit_backend = backend
        self.pipeline_module = pipeline_module
        self.cli_module = cli_module

        resolved_fixture = fixture_path or os.environ.get("REVIEW_FIXTURE_PATH")
        self.fixture_path = Path(resolved_fixture) if resolved_fixture else None

        if step_delay_sec is None:
            raw_delay = os.environ.get("REVIEW_STEP_DELAY_SEC", "0.03")
            try:
                self.step_delay_sec = max(0.0, float(raw_delay))
            except ValueError:
                self.step_delay_sec = 0.03
        else:
            self.step_delay_sec = max(0.0, float(step_delay_sec))

    def resolve_backend(self) -> tuple[str, ReviewBackend]:
        """Resolve which review backend will handle requests under the configured mode."""
        if self._explicit_backend is not None:
            name = getattr(self._explicit_backend, "name", type(self._explicit_backend).__name__)
            return str(name), self._explicit_backend

        pipeline_backend = PipelineReviewBackend(self.pipeline_module)
        cli_backend = CliReviewBackend(self.cli_module)
        fixture_backend = FixtureReviewBackend(
            fixture_path=self.fixture_path,
            step_delay_sec=self.step_delay_sec,
        )

        if self.mode == "auto":
            if pipeline_backend.is_available():
                return pipeline_backend.name, pipeline_backend
            if cli_backend.is_available():
                return cli_backend.name, cli_backend
            return fixture_backend.name, fixture_backend

        if self.mode == "pipeline":
            if not pipeline_backend.is_available():
                raise ReviewEngineUnavailableError(
                    f"Requested mode='pipeline', but {self.pipeline_module!r} is not available"
                )
            return pipeline_backend.name, pipeline_backend

        if self.mode == "cli":
            if not cli_backend.is_available():
                raise ReviewEngineUnavailableError(
                    f"Requested mode='cli', but {self.cli_module!r} is not available"
                )
            return cli_backend.name, cli_backend

        if self.mode in ("fixture", "mock"):
            return fixture_backend.name, fixture_backend

        raise ValueError(
            f"Unsupported review engine mode {self.mode!r}; expected 'auto', 'pipeline', 'cli', or 'fixture'"
        )

    async def analyze(
        self,
        video_path: Union[str, Path],
        *,
        on_progress: Optional[ProgressCallback] = None,
    ) -> ReviewResult:
        """Analyze an MP4 file using the resolved backend and return validated issues."""
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        probed_duration = probe_mp4_duration_sec(path)
        engine_name, backend = self.resolve_backend()

        t_start = time.monotonic()
        raw_result = await backend.review(
            path,
            duration_sec=probed_duration,
            on_progress=on_progress,
        )
        measured_elapsed = round(max(0.0, time.monotonic() - t_start), 3)

        result = self._normalize_result(
            raw_result,
            engine_name=engine_name,
            probed_duration=probed_duration,
            fallback_elapsed_seconds=measured_elapsed,
        )
        await _emit_progress(on_progress, 100, "Review completed")
        return result

    def _normalize_result(
        self,
        raw_result: Any,
        *,
        engine_name: str,
        probed_duration: Optional[float],
        fallback_elapsed_seconds: Optional[float] = None,
    ) -> ReviewResult:
        unwrapped = _unwrap_object(raw_result)

        raw_issues: Sequence[Any]
        reported_duration: Optional[float] = None
        reported_cost_usd: Optional[float] = None
        reported_elapsed_sec: Optional[float] = None
        telemetry_dict: Optional[dict[str, Any]] = None

        if isinstance(unwrapped, dict):
            if isinstance(unwrapped.get("telemetry"), dict):
                telemetry_dict = dict(unwrapped["telemetry"])

            # Support PipelineOutput.diagnostics_dict() shape: {"result": {...}, "telemetry": {...}}
            if (
                "issues" not in unwrapped
                and isinstance(unwrapped.get("result"), dict)
            ):
                merged = dict(unwrapped["result"])
                if telemetry_dict is not None and "telemetry" not in merged:
                    merged["telemetry"] = telemetry_dict
                unwrapped = merged

            for cost_key in ("cost_usd", "total_cost_usd", "cost", "estimated_cost_usd"):
                val = unwrapped.get(cost_key)
                if val is None and telemetry_dict is not None:
                    val = telemetry_dict.get(cost_key)
                if val is not None and not isinstance(val, bool):
                    try:
                        fval = float(val)
                        if math.isfinite(fval) and fval >= 0.0:
                            reported_cost_usd = round(fval, 6)
                            break
                    except (TypeError, ValueError):
                        pass

            for el_key in ("elapsed_seconds", "total_elapsed_seconds", "duration_seconds", "latency_seconds"):
                val = unwrapped.get(el_key)
                if val is None and telemetry_dict is not None:
                    val = telemetry_dict.get(el_key)
                if val is not None and not isinstance(val, bool):
                    try:
                        fval = float(val)
                        if math.isfinite(fval) and fval >= 0.0:
                            reported_elapsed_sec = round(fval, 3)
                            break
                    except (TypeError, ValueError):
                        pass

            for dur_key in ("duration_sec", "duration", "video_duration", "length_sec"):
                if unwrapped.get(dur_key) is not None:
                    try:
                        val = float(unwrapped[dur_key])
                        if val > 0:
                            reported_duration = val
                            break
                    except (TypeError, ValueError):
                        pass

            extracted = None
            for key in ("issues", "notes", "findings", "results", "items"):
                if isinstance(unwrapped.get(key), (list, tuple)):
                    extracted = unwrapped[key]
                    break
            if extracted is None:
                raise ReviewEngineError(
                    f"Backend {engine_name!r} returned dict without an 'issues' list"
                )
            raw_issues = extracted
        elif isinstance(unwrapped, (list, tuple)):
            raw_issues = unwrapped
        else:
            raise ReviewEngineError(
                f"Backend {engine_name!r} returned unsupported payload type: {type(raw_result).__name__}"
            )

        effective_duration = probed_duration or reported_duration
        preliminary: list[dict[str, Any]] = []
        max_ts = 0.0

        for item in raw_issues:
            entry = _unwrap_object(item)
            if not isinstance(entry, dict):
                raise ReviewEngineError(
                    f"Backend {engine_name!r} emitted non-object issue entry: {entry!r}"
                )

            ts = _extract_timestamp_sec(entry)
            if effective_duration is not None and effective_duration > 0:
                ts = min(ts, effective_duration)
            max_ts = max(max_ts, ts)

            raw_desc = (
                entry.get("description")
                or entry.get("text")
                or entry.get("note")
                or entry.get("summary")
                or entry.get("message")
            )
            description = normalize_one_sentence(raw_desc)
            category = normalize_category(entry.get("category") or entry.get("type"))
            severity = normalize_severity(entry.get("severity") or entry.get("priority") or "minor")
            timecode = format_timecode(ts)

            preliminary.append(
                {
                    "timestamp_sec": round(ts, 3),
                    "timecode": timecode,
                    "category": category,
                    "severity": severity,
                    "description": description,
                }
            )

        final_duration = effective_duration if (effective_duration and effective_duration > 0) else max(75.0, max_ts + 5.0)

        preliminary.sort(
            key=lambda it: (
                it["timestamp_sec"],
                0 if it["severity"] == "critical" else 1,
                it["category"],
            )
        )

        validated_issues = [
            ReviewIssue(
                id=f"issue-{idx + 1}",
                timestamp_sec=it["timestamp_sec"],
                timecode=it["timecode"],
                category=it["category"],
                severity=it["severity"],
                description=it["description"],
            )
            for idx, it in enumerate(preliminary)
        ]

        final_elapsed = (
            reported_elapsed_sec
            if reported_elapsed_sec is not None
            else fallback_elapsed_seconds
        )

        return ReviewResult(
            engine=engine_name,
            duration_sec=round(final_duration, 3),
            cost_usd=reported_cost_usd,
            elapsed_seconds=final_elapsed,
            telemetry=telemetry_dict,
            issues=validated_issues,
        )


def _unwrap_object(obj: Any) -> Any:
    if obj is None or isinstance(obj, (dict, list, tuple, str, int, float, bool)):
        return obj
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    return obj


def _extract_timestamp_sec(entry: dict[str, Any]) -> float:
    for key in ("timestamp_sec", "time", "timestamp", "seconds", "time_sec", "start_sec", "start"):
        if entry.get(key) is not None:
            return parse_timecode_to_seconds(entry[key])
    if entry.get("timecode") is not None:
        return parse_timecode_to_seconds(entry["timecode"])
    raise ReviewEngineError(f"Issue entry missing timestamp/timecode field: {entry!r}")
