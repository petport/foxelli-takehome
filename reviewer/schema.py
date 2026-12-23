"""Shared data models, timecode utilities, and strict JSON schema validation."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class IssueCategory(str, Enum):
    """Canonical review issue categories."""

    CHARACTER_CONSISTENCY = "character_consistency"
    CONTINUITY = "continuity"
    VISUAL_DEFECTS = "visual_defects"
    AUDIO = "audio"
    STORY = "story"


class IssueSeverity(str, Enum):
    """Canonical review issue severity levels."""

    CRITICAL = "critical"
    MINOR = "minor"


VALID_CATEGORIES = frozenset(c.value for c in IssueCategory)
VALID_SEVERITIES = frozenset(s.value for s in IssueSeverity)
TIMECODE_PATTERN = re.compile(r"^\d+:\d{2}\.\d$")


REVIEW_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "EpisodeReviewResult",
    "type": "object",
    "additionalProperties": False,
    "required": ["duration", "cost_usd", "elapsed_seconds", "issues"],
    "properties": {
        "duration": {"type": "number", "minimum": 0.0},
        "cost_usd": {"type": "number", "minimum": 0.0},
        "elapsed_seconds": {"type": "number", "minimum": 0.0},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["time", "timecode", "category", "severity", "description"],
                "properties": {
                    "time": {"type": "number", "minimum": 0.0},
                    "timecode": {"type": "string", "pattern": r"^\d+:\d{2}\.\d$"},
                    "category": {
                        "type": "string",
                        "enum": sorted(VALID_CATEGORIES),
                    },
                    "severity": {
                        "type": "string",
                        "enum": sorted(VALID_SEVERITIES),
                    },
                    "description": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}


def format_timecode(seconds: float) -> str:
    """Format seconds as canonical M:SS.s timecode (half-up rounding, avoiding 0:60.0 rollover)."""
    if math.isnan(seconds) or math.isinf(seconds):
        seconds = 0.0
    clamped = max(0.0, float(seconds))
    total_tenths = int(math.floor(clamped * 10.0 + 0.5 + 1e-9))
    minutes, rem_tenths = divmod(total_tenths, 600)
    sec_whole, tenth = divmod(rem_tenths, 10)
    return f"{minutes}:{sec_whole:02d}.{tenth}"


def parse_timecode(timecode: str) -> float:
    """Parse M:SS.s, MM:SS, or HH:MM:SS.s into float seconds."""
    text = timecode.strip()
    parts = text.split(":")
    if len(parts) == 1:
        return max(0.0, float(parts[0]))
    if len(parts) == 2:
        minutes = int(parts[0])
        secs = float(parts[1])
        return max(0.0, minutes * 60.0 + secs)
    if len(parts) == 3:
        hours = int(parts[0])
        minutes = int(parts[1])
        secs = float(parts[2])
        return max(0.0, hours * 3600.0 + minutes * 60.0 + secs)
    raise ValueError(f"Unsupported timecode format: {timecode!r}")


def normalize_category(raw: str) -> str:
    """Map raw category aliases to canonical IssueCategory values."""
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "character": IssueCategory.CHARACTER_CONSISTENCY.value,
        "character_consistency": IssueCategory.CHARACTER_CONSISTENCY.value,
        "identity": IssueCategory.CHARACTER_CONSISTENCY.value,
        "continuity": IssueCategory.CONTINUITY.value,
        "dialogue_visual": IssueCategory.CONTINUITY.value,
        "visual": IssueCategory.VISUAL_DEFECTS.value,
        "visual_defect": IssueCategory.VISUAL_DEFECTS.value,
        "visual_defects": IssueCategory.VISUAL_DEFECTS.value,
        "ocr": IssueCategory.VISUAL_DEFECTS.value,
        "lip_sync": IssueCategory.VISUAL_DEFECTS.value,
        "audio": IssueCategory.AUDIO.value,
        "sound": IssueCategory.AUDIO.value,
        "voice": IssueCategory.AUDIO.value,
        "delivery": IssueCategory.AUDIO.value,
        "story": IssueCategory.STORY.value,
        "pacing": IssueCategory.STORY.value,
        "structure": IssueCategory.STORY.value,
        "narrative": IssueCategory.STORY.value,
    }
    if cleaned in aliases:
        return aliases[cleaned]
    raise ValueError(f"Unknown issue category: {raw!r}")


def normalize_severity(raw: str) -> str:
    """Map raw severity aliases to canonical IssueSeverity values."""
    cleaned = raw.strip().lower()
    if cleaned in {"critical", "high", "major", "severe", "blocker"}:
        return IssueSeverity.CRITICAL.value
    if cleaned in {"minor", "low", "medium", "moderate", "warning", "nit"}:
        return IssueSeverity.MINOR.value
    raise ValueError(f"Unknown issue severity: {raw!r}")


@dataclass
class ReviewIssue:
    """Final user-facing review issue matching the shared JSON schema."""

    time: float
    timecode: str
    category: str
    severity: str
    description: str

    def __post_init__(self) -> None:
        self.time = round(max(0.0, float(self.time)), 2)
        self.timecode = format_timecode(self.time) if not self.timecode else str(self.timecode)
        self.category = normalize_category(self.category)
        self.severity = normalize_severity(self.severity)
        self.description = " ".join(str(self.description).split()).strip()
        if not self.description:
            raise ValueError("ReviewIssue.description must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": round(float(self.time), 2),
            "timecode": self.timecode,
            "category": self.category,
            "severity": self.severity,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewIssue":
        return cls(
            time=float(data["time"]),
            timecode=str(data.get("timecode") or format_timecode(float(data["time"]))),
            category=str(data["category"]),
            severity=str(data["severity"]),
            description=str(data["description"]),
        )


@dataclass
class ReviewResult:
    """Final review payload matching the shared JSON schema."""

    duration: float
    cost_usd: float
    elapsed_seconds: float
    issues: list[ReviewIssue] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.duration = round(max(0.0, float(self.duration)), 2)
        self.cost_usd = round(max(0.0, float(self.cost_usd)), 6)
        self.elapsed_seconds = round(max(0.0, float(self.elapsed_seconds)), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration": round(float(self.duration), 2),
            "cost_usd": round(float(self.cost_usd), 6),
            "elapsed_seconds": round(float(self.elapsed_seconds), 3),
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewResult":
        return cls(
            duration=float(data["duration"]),
            cost_usd=float(data["cost_usd"]),
            elapsed_seconds=float(data["elapsed_seconds"]),
            issues=[ReviewIssue.from_dict(item) for item in data.get("issues", [])],
        )


def validate_review_payload(payload: dict[str, Any]) -> list[str]:
    """Strictly validate a review payload against the shared output schema."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["Payload must be a JSON object"]

    expected_top_keys = {"duration", "cost_usd", "elapsed_seconds", "issues"}
    actual_top_keys = set(payload.keys())
    missing = expected_top_keys - actual_top_keys
    extra = actual_top_keys - expected_top_keys
    if missing:
        errors.append(f"Missing top-level keys: {sorted(missing)}")
    if extra:
        errors.append(f"Unexpected top-level keys: {sorted(extra)}")

    for num_key in ("duration", "cost_usd", "elapsed_seconds"):
        if num_key in payload:
            val = payload[num_key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                errors.append(f"Field '{num_key}' must be a number")
            elif math.isnan(val) or math.isinf(val) or val < 0:
                errors.append(f"Field '{num_key}' must be a finite non-negative number")

    duration = payload.get("duration", 0.0)
    issues = payload.get("issues")
    if not isinstance(issues, list):
        errors.append("Field 'issues' must be a list")
        return errors

    expected_issue_keys = {"time", "timecode", "category", "severity", "description"}
    for idx, item in enumerate(issues):
        prefix = f"issues[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be an object")
            continue
        item_keys = set(item.keys())
        if item_keys != expected_issue_keys:
            errors.append(
                f"{prefix} keys mismatch: expected {sorted(expected_issue_keys)}, got {sorted(item_keys)}"
            )
        t = item.get("time")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or math.isnan(t) or t < 0:
            errors.append(f"{prefix}.time must be a non-negative number")
        elif isinstance(duration, (int, float)) and duration > 0 and t > duration + 0.5:
            errors.append(f"{prefix}.time ({t}) exceeds video duration ({duration})")

        tc = item.get("timecode")
        if not isinstance(tc, str) or not TIMECODE_PATTERN.match(tc):
            errors.append(f"{prefix}.timecode ({tc!r}) must match M:SS.s")

        cat = item.get("category")
        if cat not in VALID_CATEGORIES:
            errors.append(f"{prefix}.category ({cat!r}) must be one of {sorted(VALID_CATEGORIES)}")

        sev = item.get("severity")
        if sev not in VALID_SEVERITIES:
            errors.append(f"{prefix}.severity ({sev!r}) must be one of {sorted(VALID_SEVERITIES)}")

        desc = item.get("description")
        if not isinstance(desc, str) or not desc.strip():
            errors.append(f"{prefix}.description must be a non-empty string")

    return errors


# --- Internal intermediate pipeline models ---


@dataclass
class VideoMetadata:
    """Video stream metadata extracted from the MP4."""

    path: str
    duration: float
    fps: float
    width: int
    height: int
    frame_count: int
    has_audio: bool = True
    is_vertical: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FaceDetection:
    """Detected face/character region within a shot keyframe."""

    bbox: tuple[float, float, float, float]  # normalized (x, y, w, h)
    area_ratio: float
    crop_path: str | None = None
    descriptor: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "area_ratio": round(self.area_ratio, 4),
            "crop_path": self.crop_path,
        }


@dataclass
class ShotInfo:
    """Per-shot timing, motion, lighting, framing, and keyframe metadata."""

    shot_id: int
    start_time: float
    end_time: float
    duration: float
    mid_time: float
    start_frame: int
    end_frame: int
    mean_motion: float = 0.0
    peak_motion: float = 0.0
    motion_variance: float = 0.0
    is_static: bool = False
    brightness_mean: float = 0.0
    brightness_std: float = 0.0
    brightness_delta_prev: float = 0.0
    sharpness: float = 0.0
    histogram_delta_prev: float = 0.0
    center_saliency: float = 0.5
    shot_scale: str = "unknown"  # close_up | medium | wide | unknown
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    faces: list[FaceDetection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "duration": round(self.duration, 3),
            "mid_time": round(self.mid_time, 3),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "mean_motion": round(self.mean_motion, 4),
            "peak_motion": round(self.peak_motion, 4),
            "motion_variance": round(self.motion_variance, 4),
            "is_static": self.is_static,
            "brightness_mean": round(self.brightness_mean, 2),
            "brightness_std": round(self.brightness_std, 2),
            "brightness_delta_prev": round(self.brightness_delta_prev, 2),
            "sharpness": round(self.sharpness, 2),
            "histogram_delta_prev": round(self.histogram_delta_prev, 4),
            "center_saliency": round(self.center_saliency, 4),
            "shot_scale": self.shot_scale,
            "keyframes": self.keyframes,
            "faces": [f.to_dict() for f in self.faces],
        }


@dataclass
class ShotPairGrid:
    """Side-by-side comparison visual for two adjacent shots."""

    pair_index: int
    shot_a_id: int
    shot_b_id: int
    boundary_time: float
    image_path: str
    brightness_jump: float = 0.0
    histogram_delta: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CharacterCluster:
    """Recurring character cluster across multiple shots."""

    cluster_id: str
    shot_ids: list[int] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    crop_paths: list[str] = field(default_factory=list)
    strip_image_path: str | None = None
    appearance_variance: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "shot_ids": self.shot_ids,
            "timestamps": [round(t, 2) for t in self.timestamps],
            "crop_paths": self.crop_paths,
            "strip_image_path": self.strip_image_path,
            "appearance_variance": round(self.appearance_variance, 4),
        }


@dataclass
class DecompositionResult:
    """Complete output of the video decomposition stage."""

    metadata: VideoMetadata
    shots: list[ShotInfo]
    shot_pair_grids: list[ShotPairGrid]
    grouped_pair_sheet_paths: list[str]
    contact_sheet_paths: list[str]
    character_clusters: list[CharacterCluster]
    work_dir: str
    backend: str
    face_timeline_sheet_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "backend": self.backend,
            "shot_count": len(self.shots),
            "shots": [s.to_dict() for s in self.shots],
            "shot_pair_grids": [g.to_dict() for g in self.shot_pair_grids],
            "grouped_pair_sheet_paths": self.grouped_pair_sheet_paths,
            "contact_sheet_paths": self.contact_sheet_paths,
            "character_clusters": [c.to_dict() for c in self.character_clusters],
            "face_timeline_sheet_paths": self.face_timeline_sheet_paths,
        }


@dataclass
class TranscriptWord:
    """Word-level ASR timestamp."""

    start: float
    end: float
    word: str
    probability: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TranscriptSegment:
    """Segment-level ASR transcript aligned to video shots and loudness."""

    start: float
    end: float
    text: str
    words: list[TranscriptWord] = field(default_factory=list)
    loudness_lufs: float | None = None
    speech_rate_wps: float | None = None
    shot_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "loudness_lufs": round(self.loudness_lufs, 2) if self.loudness_lufs is not None else None,
            "speech_rate_wps": round(self.speech_rate_wps, 2) if self.speech_rate_wps is not None else None,
            "shot_ids": self.shot_ids,
        }


@dataclass
class AudioAnomaly:
    """Deterministic DSP/cadence anomaly detected on the audio track."""

    time: float
    end_time: float
    kind: str  # loudness_jump | quiet_voice | abrupt_cut | long_silence | rushed_cadence | clipping | missing_audio
    severity_score: float  # 0.0..1.0
    metric_value: float
    description: str
    shot_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AudioAnalysisResult:
    """Complete output of audio DSP and ASR analysis."""

    has_audio: bool
    duration: float
    sample_rate: int = 16000
    wav_path: str | None = None
    integrated_lufs: float | None = None
    lufs_timeline: list[dict[str, float]] = field(default_factory=list)
    silence_spans: list[dict[str, float]] = field(default_factory=list)
    speech_spans: list[dict[str, float]] = field(default_factory=list)
    mean_pause_duration: float = 0.0
    speech_ratio: float = 0.0
    anomalies: list[AudioAnomaly] = field(default_factory=list)
    transcript: list[TranscriptSegment] = field(default_factory=list)
    asr_backend: str = "none"
    asr_cost_usd: float = 0.0
    asr_elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_audio": self.has_audio,
            "duration": round(self.duration, 3),
            "sample_rate": self.sample_rate,
            "integrated_lufs": round(self.integrated_lufs, 2) if self.integrated_lufs is not None else None,
            "mean_pause_duration": round(self.mean_pause_duration, 3),
            "speech_ratio": round(self.speech_ratio, 3),
            "silence_spans_count": len(self.silence_spans),
            "speech_spans_count": len(self.speech_spans),
            "anomalies": [a.to_dict() for a in self.anomalies],
            "transcript": [t.to_dict() for t in self.transcript],
            "asr_backend": self.asr_backend,
            "asr_cost_usd": round(self.asr_cost_usd, 6),
            "asr_elapsed_seconds": round(self.asr_elapsed_seconds, 3),
        }


@dataclass
class CandidateIssue:
    """Pre-critic candidate issue emitted by a specialized pass."""

    time: float
    category: str
    severity: str
    description: str
    confidence: float = 0.7
    source_pass: str = "unknown"
    shot_id: int | None = None
    snap_mode: str = "shot"  # boundary | shot | exact
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PassTelemetry:
    """Cost and latency telemetry for a single analysis pass."""

    name: str
    elapsed_seconds: float
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    candidates_produced: int = 0
    model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineTelemetry:
    """Full telemetry record for an episode review run."""

    total_elapsed_seconds: float
    total_cost_usd: float
    decomposition_seconds: float
    audio_seconds: float
    passes: list[PassTelemetry] = field(default_factory=list)
    candidates_before_critic: int = 0
    issues_after_critic: int = 0
    provider: str = "offline"
    model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_elapsed_seconds": round(self.total_elapsed_seconds, 3),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "decomposition_seconds": round(self.decomposition_seconds, 3),
            "audio_seconds": round(self.audio_seconds, 3),
            "passes": [p.to_dict() for p in self.passes],
            "candidates_before_critic": self.candidates_before_critic,
            "issues_after_critic": self.issues_after_critic,
            "provider": self.provider,
            "model": self.model,
        }
