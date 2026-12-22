"""Dataset loader and normalizers for microdrama strategist notes and review predictions."""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

# Canonical rubric categories from AI_Episode_Reviewer_Test_Task.pdf
CATEGORY_CHARACTER_CONSISTENCY = "character_consistency"
CATEGORY_CONTINUITY = "continuity"
CATEGORY_VISUAL_DEFECTS = "visual_defects"
CATEGORY_AUDIO = "audio"
CATEGORY_STORY = "story"

CORE_CATEGORIES: tuple[str, ...] = (
    CATEGORY_CHARACTER_CONSISTENCY,
    CATEGORY_CONTINUITY,
    CATEGORY_VISUAL_DEFECTS,
)

ADDITIONAL_CATEGORIES: tuple[str, ...] = (
    CATEGORY_AUDIO,
    CATEGORY_STORY,
)

ALL_CATEGORIES: tuple[str, ...] = CORE_CATEGORIES + ADDITIONAL_CATEGORIES

CATEGORY_LABELS: dict[str, str] = {
    CATEGORY_CHARACTER_CONSISTENCY: "Character Consistency",
    CATEGORY_CONTINUITY: "Continuity",
    CATEGORY_VISUAL_DEFECTS: "Visual Defects",
    CATEGORY_AUDIO: "Audio",
    CATEGORY_STORY: "Story",
}

_CATEGORY_ALIASES: dict[str, str] = {
    "character_consistency": CATEGORY_CHARACTER_CONSISTENCY,
    "character consistency": CATEGORY_CHARACTER_CONSISTENCY,
    "character-consistency": CATEGORY_CHARACTER_CONSISTENCY,
    "character": CATEGORY_CHARACTER_CONSISTENCY,
    "characters": CATEGORY_CHARACTER_CONSISTENCY,
    "identity": CATEGORY_CHARACTER_CONSISTENCY,
    "appearance": CATEGORY_CHARACTER_CONSISTENCY,
    "cast_consistency": CATEGORY_CHARACTER_CONSISTENCY,
    "continuity": CATEGORY_CONTINUITY,
    "spatial_continuity": CATEGORY_CONTINUITY,
    "temporal_continuity": CATEGORY_CONTINUITY,
    "prop_continuity": CATEGORY_CONTINUITY,
    "transition": CATEGORY_CONTINUITY,
    "transitions": CATEGORY_CONTINUITY,
    "lighting": CATEGORY_CONTINUITY,
    "visual_defects": CATEGORY_VISUAL_DEFECTS,
    "visual_defect": CATEGORY_VISUAL_DEFECTS,
    "visual defects": CATEGORY_VISUAL_DEFECTS,
    "visual defect": CATEGORY_VISUAL_DEFECTS,
    "visual-defects": CATEGORY_VISUAL_DEFECTS,
    "visual": CATEGORY_VISUAL_DEFECTS,
    "defect": CATEGORY_VISUAL_DEFECTS,
    "defects": CATEGORY_VISUAL_DEFECTS,
    "artifact": CATEGORY_VISUAL_DEFECTS,
    "artifacts": CATEGORY_VISUAL_DEFECTS,
    "rendering": CATEGORY_VISUAL_DEFECTS,
    "glitch": CATEGORY_VISUAL_DEFECTS,
    "lip_sync": CATEGORY_VISUAL_DEFECTS,
    "lipsync": CATEGORY_VISUAL_DEFECTS,
    "text": CATEGORY_VISUAL_DEFECTS,
    "ocr": CATEGORY_VISUAL_DEFECTS,
    "audio": CATEGORY_AUDIO,
    "sound": CATEGORY_AUDIO,
    "voice": CATEGORY_AUDIO,
    "voiceover": CATEGORY_AUDIO,
    "vo": CATEGORY_AUDIO,
    "sfx": CATEGORY_AUDIO,
    "dialogue_delivery": CATEGORY_AUDIO,
    "story": CATEGORY_STORY,
    "pacing": CATEGORY_STORY,
    "narrative": CATEGORY_STORY,
    "editing": CATEGORY_STORY,
    "acting": CATEGORY_STORY,
    "direction": CATEGORY_STORY,
    "dramaturgy": CATEGORY_STORY,
    "hook": CATEGORY_STORY,
}

_TIMECODE_COLON_RE = re.compile(r"^\s*(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)\s*$")
_TIMECODE_SECONDS_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$", re.IGNORECASE)
_VERSION_RE = re.compile(r"v?(\d+)(?:\.mp4)?$", re.IGNORECASE)


def is_core_category(category: str) -> bool:
    """Return True when category belongs to the three core rubric categories."""
    return category in CORE_CATEGORIES


def slugify(value: str) -> str:
    """Create a deterministic ASCII-friendly identifier slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    return cleaned.strip("_") or "item"


def clean_note_text(text: str) -> str:
    """Normalize whitespace and trailing stray escape slashes in informal strategist notes."""
    if not text:
        return ""
    # Replace newlines/tabs with single spaces while preserving sentence punctuation
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    # Clean trailing stray backslash seen in e.g. `this water part is a bit too slow,\`
    while cleaned.endswith("\\"):
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def is_malformed_timecode(raw_timecode: str | None) -> bool:
    """Return True if a raw timecode string is missing, unparseable, or has seconds/minutes >= 60."""
    if raw_timecode is None or not isinstance(raw_timecode, str):
        return True
    stripped = raw_timecode.strip()
    if not stripped:
        return True
    match = _TIMECODE_COLON_RE.match(stripped)
    if not match:
        return True
    hours_str, mins_str, secs_str = match.groups()
    mins = int(mins_str)
    secs = float(secs_str)
    if secs >= 60.0:
        return True
    if hours_str is not None and mins >= 60:
        return True
    return False


def parse_timecode(value: str | int | float) -> float:
    """Parse a timestamp or timecode (including malformed carry-overs like '0:60.0') into seconds.

    Supported formats:
    - Numeric float/int seconds: ``59.95``
    - Raw seconds string: ``"59.95"``, ``"59.95s"``
    - ``M:SS`` / ``M:SS.s``: ``"1:38.7"``, ``"0:60.0"`` -> ``60.0``
    - ``H:MM:SS.s``: ``"0:02:15.6"`` -> ``135.6``
    """
    if isinstance(value, bool):
        raise ValueError(f"Boolean is not a valid timecode: {value!r}")
    if isinstance(value, (int, float)):
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0.0:
            raise ValueError(f"Timecode seconds must be finite and non-negative: {value!r}")
        return seconds
    if not isinstance(value, str):
        raise ValueError(f"Unsupported timecode type: {type(value).__name__}")

    stripped = value.strip()
    if not stripped:
        raise ValueError("Empty timecode string")

    colon_match = _TIMECODE_COLON_RE.match(stripped)
    if colon_match:
        hours_str, mins_str, secs_str = colon_match.groups()
        hours = int(hours_str) if hours_str is not None else 0
        mins = int(mins_str)
        secs = float(secs_str)
        total = hours * 3600.0 + mins * 60.0 + secs
        if not math.isfinite(total) or total < 0.0:
            raise ValueError(f"Invalid parsed timecode value: {value!r}")
        return total

    sec_match = _TIMECODE_SECONDS_RE.match(stripped)
    if sec_match:
        total = float(sec_match.group(1))
        if not math.isfinite(total) or total < 0.0:
            raise ValueError(f"Invalid seconds value: {value!r}")
        return total

    raise ValueError(f"Unrecognized timecode format: {value!r}")


def format_timecode(seconds: float, decimals: int = 1) -> str:
    """Format seconds as canonical 'M:SS.s', properly carrying rounding overflow (59.95 -> '1:00.0')."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError(f"Seconds must be numeric, got {seconds!r}")
    val = float(seconds)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Seconds must be finite and non-negative, got {seconds!r}")
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}")

    # Scale to integer ticks at the requested precision so 59.95 rounds cleanly to 600 tenths -> 1:00.0
    scale = 10 ** decimals
    total_ticks = int(math.floor(val * scale + 0.5))
    ticks_per_minute = 60 * scale
    minutes, rem_ticks = divmod(total_ticks, ticks_per_minute)

    if decimals == 0:
        return f"{minutes}:{rem_ticks:02d}"

    whole_secs, frac_ticks = divmod(rem_ticks, scale)
    return f"{minutes}:{whole_secs:02d}.{frac_ticks:0{decimals}d}"


def infer_note_category(text: str) -> str:
    """Deterministically classify a strategist note into one of the 5 rubric categories."""
    lowered = clean_note_text(text).lower()
    if not lowered:
        return CATEGORY_STORY

    # 1. Audio: V.O., voice quality, robotic speech, volume, accent, intonation, sound effects
    audio_patterns = (
        r"\bv\.?o\.?\b",
        r"\bvoice(?:over)?\b",
        r"\brobotic\b",
        r"\bspeaks?\s+like\s+ai\b",
        r"\bintonation\b",
        r"\baccent\b",
        r"\blouder\b",
        r"\bvolume\b",
        r"\bclearly\s+heard\b",
        r"\bhear\s+it\b",
        r"\bsiren\s+noise\b",
        r"\bdoor\s+bang\b",
        r"\bsing\s+the\s+words\b",
        r"\bsound\s+more\b",
        r"\bshouldnt\s+sound\b",
        r"\bfast\s+delivery\b",
        r"\bright\s+delivery\b",
        r"\breading\s+my\s+girls\b",
        r"\bmanner\"?\s+of\s+speaking\b",
    )
    if any(re.search(pat, lowered) for pat in audio_patterns):
        return CATEGORY_AUDIO

    # 2. Visual defects: AI-gen artifacts, distorted hands/faces, glitches, lip-sync, illegible on-screen text
    visual_defect_patterns = (
        r"\bai[\s-]*gen(?:erated)?\b",
        r"\bdistort(?:ed|ion)?\b",
        r"\bglitch(?:es|y)?\b",
        r"\blip[\s-]*sync\b",
        r"\billegible\b",
        r"\bnot\s+visible\s+what\s+is\s+written\b",
        r"\belongated\s+sent[ae]nce\s+on\s+screen\b",
        r"\bdo\s+not\s+see\s+properly\s+what\s+she\s+is\s+typing\b",
        r"\bghost\"?\s+(?:too\s+sharp|does\s+not\s+look\s+very\s+good)\b",
        r"\bdoes\s+not\s+look\s+realistic\b",
        r"\brendering\b",
        r"\bsix\s+fingers\b",
        r"\bdeformed\b",
    )
    if any(re.search(pat, lowered) for pat in visual_defect_patterns):
        return CATEGORY_VISUAL_DEFECTS

    # 3. Character consistency: face/hair/outfit/age/character look changing across shots or episodes
    char_consistency_patterns = (
        r"\bdifferent\s+character\b",
        r"\blooks?\s+like\s+a\s+different\b",
        r"\bdark\s+bags\s+under\s+his\s+eyes\b",
        r"\bin\s+these\s+next\s+frames\s+he\s+looks\s+different\b",
        r"\bvery\s+different\s+from\s+previous\s+episodes\b",
        r"\bhis\s+gaze\s+is\s+not\s+mysterious\s+anymore\b",
        r"\bface\s+changes?\b",
        r"\boutfit\s+changes?\b",
        r"\bhair\s+changes?\b",
        r"\bcharacter\s+consistency\b",
    )
    if any(re.search(pat, lowered) for pat in char_consistency_patterns):
        return CATEGORY_CHARACTER_CONSISTENCY

    # 4. Continuity: props, wet face, lighting jumps, shot-to-shot transitions, camera/door spatial logic
    continuity_patterns = (
        r"\bcontinuity\b",
        r"\btransition\b",
        r"\bprevious\s+frame\b",
        r"\bprveious\s+frame\b",
        r"\bwet\s+face\b",
        r"\bwent\s+dark\s+and\s+then\s+back\s+to\s+light\b",
        r"\bhow\s+is\s+this\s+paper\s+hanging\b",
        r"\bsuddenly\s+she\s+goes\s+through\s+the\s+door\b",
        r"\bcamera\s+angle\s+jumps\b",
        r"\bframe\s+sequence\s+is\s+off\b",
        r"\bthey\s+are\s+not\s+dancing,\s*it\s+breaks\s+the\s+logic\b",
        r"\bwhoe?s\s+camera\s+is\s+(?:shooting|filming)\b",
        r"\bnot\s+clear\s+what\s+camera\s+we\s+are\s+looki+ng\s+at\b",
        r"\bsame\s+room\b",
        r"\bwindow\s+to\s+the\s+outside\b",
    )
    if any(re.search(pat, lowered) for pat in continuity_patterns):
        return CATEGORY_CONTINUITY

    # 5. Story (pacing, hooks, cliffhangers, unclear visual storytelling, framing, acting/dialogue)
    return CATEGORY_STORY


def normalize_category(raw_category: str | None, fallback_text: str = "") -> str:
    """Normalize an explicit category string into a canonical rubric category, falling back to text inference."""
    if raw_category is not None and str(raw_category).strip():
        cleaned = str(raw_category).strip().lower()
        if cleaned in _CATEGORY_ALIASES:
            return _CATEGORY_ALIASES[cleaned]
        underscored = re.sub(r"[\s\-/]+", "_", cleaned)
        if underscored in _CATEGORY_ALIASES:
            return _CATEGORY_ALIASES[underscored]
        # Substring matching for descriptive labels such as "Core: Character Consistency"
        for key, canonical in (
            ("character", CATEGORY_CHARACTER_CONSISTENCY),
            ("continuity", CATEGORY_CONTINUITY),
            ("visual", CATEGORY_VISUAL_DEFECTS),
            ("defect", CATEGORY_VISUAL_DEFECTS),
            ("lip", CATEGORY_VISUAL_DEFECTS),
            ("audio", CATEGORY_AUDIO),
            ("voice", CATEGORY_AUDIO),
            ("sound", CATEGORY_AUDIO),
            ("story", CATEGORY_STORY),
            ("pacing", CATEGORY_STORY),
            ("narrative", CATEGORY_STORY),
        ):
            if key in underscored:
                return canonical
        return slugify(cleaned)
    return infer_note_category(fallback_text)


def normalize_severity(raw_severity: str | None) -> str:
    """Normalize issue severity to lowercase ('critical' or 'minor' by rubric convention)."""
    if raw_severity is None or not str(raw_severity).strip():
        return "minor"
    lowered = str(raw_severity).strip().lower()
    if lowered in {"critical", "high", "major", "severe", "blocker", "p0", "p1"}:
        return "critical"
    if lowered in {"minor", "low", "medium", "nit", "warning", "suggestion", "p2", "p3"}:
        return "minor"
    return lowered


def parse_version_number(version_or_video: int | str) -> int:
    """Extract integer cut version from e.g. 1, '1', 'v1', or 'v1.mp4'."""
    if isinstance(version_or_video, bool):
        raise ValueError(f"Invalid version identifier: {version_or_video!r}")
    if isinstance(version_or_video, int):
        if version_or_video < 1:
            raise ValueError(f"Version number must be >= 1, got {version_or_video}")
        return version_or_video
    text = str(version_or_video).strip()
    if text.isdigit():
        val = int(text)
        if val < 1:
            raise ValueError(f"Version number must be >= 1, got {val}")
        return val
    match = _VERSION_RE.search(Path(text).name)
    if match:
        val = int(match.group(1))
        if val >= 1:
            return val
    raise ValueError(f"Cannot parse cut version number from {version_or_video!r}")


@dataclass(frozen=True)
class StrategistNote:
    """Normalized ground-truth strategist note (including thread replies)."""

    note_id: str
    series: str
    episode: str
    version: int
    video: str
    index: int
    time: float
    timecode: str
    raw_timecode: str
    had_malformed_timecode: bool
    text: str
    raw_text: str
    replies: tuple[str, ...] = ()
    combined_text: str = ""
    category: str = CATEGORY_STORY
    inferred_category: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "note_id": self.note_id,
            "series": self.series,
            "episode": self.episode,
            "version": self.version,
            "video": self.video,
            "index": self.index,
            "time": self.time,
            "timecode": self.timecode,
            "raw_timecode": self.raw_timecode,
            "had_malformed_timecode": self.had_malformed_timecode,
            "text": self.text,
            "raw_text": self.raw_text,
            "replies": list(self.replies),
            "combined_text": self.combined_text,
            "category": self.category,
            "inferred_category": self.inferred_category,
        }


@dataclass(frozen=True)
class CutVersion:
    """A single versioned cut (e.g. v1.mp4 .. v5.mp4) of an episode and its strategist notes."""

    series: str
    episode: str
    version: int
    video: str
    video_path: Path
    video_exists: bool
    notes: tuple[StrategistNote, ...] = ()

    @property
    def cut_id(self) -> str:
        return f"{self.series}/{self.episode}/v{self.version}"

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.series, self.episode, self.version)

    @property
    def is_annotated(self) -> bool:
        return len(self.notes) > 0

    @property
    def is_clean_cut(self) -> bool:
        return len(self.notes) == 0

    @property
    def is_early_cut(self) -> bool:
        return self.version in (1, 2)

    @property
    def is_final_tier_cut(self) -> bool:
        return self.version >= 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "series": self.series,
            "episode": self.episode,
            "version": self.version,
            "video": self.video,
            "video_path": str(self.video_path),
            "video_exists": self.video_exists,
            "notes": [n.to_dict() for n in self.notes],
        }


@dataclass(frozen=True)
class EpisodeRecord:
    """An example episode with all of its versioned cuts, series bible, and cast references."""

    series: str
    episode: str
    episode_dir: Path
    notes_path: Path
    versions: tuple[CutVersion, ...]
    series_bible: Mapping[str, Any] = field(default_factory=dict)
    cast_images: tuple[Path, ...] = ()

    @property
    def episode_id(self) -> str:
        return f"{self.series}/{self.episode}"

    @property
    def key(self) -> tuple[str, str]:
        return (self.series, self.episode)

    @property
    def total_notes(self) -> int:
        return sum(len(v.notes) for v in self.versions)

    @property
    def annotated_versions(self) -> tuple[CutVersion, ...]:
        return tuple(v for v in self.versions if v.is_annotated)

    @property
    def clean_versions(self) -> tuple[CutVersion, ...]:
        return tuple(v for v in self.versions if v.is_clean_cut)

    def get_version(self, version_or_video: int | str) -> CutVersion:
        target = parse_version_number(version_or_video)
        for cut in self.versions:
            if cut.version == target:
                return cut
        raise KeyError(f"Version v{target} not found in {self.episode_id}")

    def all_notes(self) -> tuple[StrategistNote, ...]:
        return tuple(note for cut in self.versions for note in cut.notes)


@dataclass(frozen=True)
class BenchmarkDataset:
    """Collection of all loaded example episodes and normalized ground-truth strategist notes."""

    root_dir: Path
    episodes: tuple[EpisodeRecord, ...]

    @property
    def total_episodes(self) -> int:
        return len(self.episodes)

    @property
    def total_cuts(self) -> int:
        return sum(len(ep.versions) for ep in self.episodes)

    @property
    def total_notes(self) -> int:
        return sum(ep.total_notes for ep in self.episodes)

    def all_cuts(self) -> tuple[CutVersion, ...]:
        return tuple(cut for ep in self.episodes for cut in ep.versions)

    def annotated_cuts(self) -> tuple[CutVersion, ...]:
        return tuple(cut for ep in self.episodes for cut in ep.versions if cut.is_annotated)

    def all_notes(self) -> tuple[StrategistNote, ...]:
        return tuple(note for ep in self.episodes for note in ep.all_notes())

    def notes_with_replies(self) -> tuple[StrategistNote, ...]:
        return tuple(note for note in self.all_notes() if note.replies)

    def malformed_timecode_notes(self) -> tuple[StrategistNote, ...]:
        return tuple(note for note in self.all_notes() if note.had_malformed_timecode)

    def find_episode(self, series: str, episode: str) -> EpisodeRecord:
        s_norm = series.strip().lower()
        e_norm = episode.strip().lower()
        for ep in self.episodes:
            if ep.series.lower() == s_norm and ep.episode.lower() == e_norm:
                return ep
        raise KeyError(f"Episode not found: {series!r} / {episode!r}")

    def find_cut(self, series: str, episode: str, version_or_video: int | str) -> CutVersion:
        return self.find_episode(series, episode).get_version(version_or_video)


@dataclass(frozen=True)
class PredictedIssue:
    """Normalized review prediction issue in the shared JSON format."""

    issue_id: str
    time: float
    timecode: str
    category: str
    severity: str
    description: str
    raw_timecode: str | None = None
    raw_category: str = ""
    shot_id: int | str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "time": round(self.time, 3),
            "timecode": self.timecode,
            "category": self.category,
            "severity": self.severity,
            "description": self.description,
        }
        if self.shot_id is not None:
            payload["shot_id"] = self.shot_id
        return payload


@dataclass(frozen=True)
class CutPrediction:
    """Review predictions and run telemetry (cost/speed) for a single versioned cut."""

    series: str
    episode: str
    version: int
    video: str
    issues: tuple[PredictedIssue, ...]
    cost_usd: float | None = None
    duration_seconds: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.series, self.episode, self.version)

    @property
    def cut_id(self) -> str:
        return f"{self.series}/{self.episode}/v{self.version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "series": self.series,
            "episode": self.episode,
            "version": self.version,
            "video": self.video,
            "issues": [issue.to_dict() for issue in self.issues],
            "cost_usd": self.cost_usd,
            "duration_seconds": self.duration_seconds,
            "metadata": dict(self.metadata),
        }


def normalize_strategist_note(
    raw: Mapping[str, Any],
    *,
    series: str,
    episode: str,
    version: int,
    video: str,
    index: int,
) -> StrategistNote:
    """Normalize a single strategist note dictionary from notes.json."""
    raw_tc_val = raw.get("timecode")
    raw_tc_str = str(raw_tc_val).strip() if raw_tc_val is not None else ""
    had_malformed = is_malformed_timecode(raw_tc_str) if raw_tc_val is not None else True

    if raw.get("time") is not None:
        time_sec = parse_timecode(raw["time"])
    elif raw_tc_str:
        time_sec = parse_timecode(raw_tc_str)
    else:
        raise ValueError(
            f"Note missing both 'time' and 'timecode' in {series}/{episode} v{version} index {index}"
        )

    canonical_tc = format_timecode(time_sec, decimals=1)

    raw_text = str(raw.get("text", ""))
    cleaned_text = clean_note_text(raw_text)

    raw_replies = raw.get("replies") or ()
    if isinstance(raw_replies, str):
        raw_replies = [raw_replies]
    cleaned_replies = tuple(
        r_clean for r in raw_replies if (r_clean := clean_note_text(str(r)))
    )

    if cleaned_replies:
        reply_joined = " ".join(f"[Reply: {reply}]" for reply in cleaned_replies)
        combined = f"{cleaned_text} {reply_joined}".strip()
    else:
        combined = cleaned_text

    explicit_cat = raw.get("category")
    inferred = explicit_cat is None or not str(explicit_cat).strip()
    category = normalize_category(explicit_cat, fallback_text=combined)

    note_id = f"{slugify(series)}__{slugify(episode)}__v{version}__n{index:02d}"
    return StrategistNote(
        note_id=note_id,
        series=series,
        episode=episode,
        version=version,
        video=video,
        index=index,
        time=time_sec,
        timecode=canonical_tc,
        raw_timecode=raw_tc_str,
        had_malformed_timecode=had_malformed,
        text=cleaned_text,
        raw_text=raw_text,
        replies=cleaned_replies,
        combined_text=combined,
        category=category,
        inferred_category=inferred,
    )


def load_episode_notes_file(
    notes_path: str | Path,
    *,
    video_root: str | Path | None = None,
) -> EpisodeRecord:
    """Load and normalize a single `<Series>/<Episode>/notes.json` file."""
    n_path = Path(notes_path).resolve()
    payload = json.loads(n_path.read_text(encoding="utf-8"))

    episode_dir = n_path.parent
    series_dir = episode_dir.parent

    series = str(payload.get("series") or series_dir.name).strip()
    episode = str(payload.get("episode") or episode_dir.name).strip()

    series_json_path = series_dir / "series.json"
    series_bible: dict[str, Any] = {}
    if series_json_path.is_file():
        series_bible = json.loads(series_json_path.read_text(encoding="utf-8"))

    cast_dir = series_dir / "cast"
    cast_images: tuple[Path, ...] = ()
    if cast_dir.is_dir():
        cast_images = tuple(
            sorted(p for p in cast_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        )

    v_root = Path(video_root).resolve() if video_root is not None else None
    raw_versions = payload.get("versions")
    if not isinstance(raw_versions, list):
        raise ValueError(f"Expected 'versions' list in {n_path}")

    cuts: list[CutVersion] = []
    for raw_ver in raw_versions:
        version_num = parse_version_number(raw_ver.get("version") or raw_ver.get("video"))
        video_name = str(raw_ver.get("video") or f"v{version_num}.mp4").strip()

        candidate_path = episode_dir / video_name
        if not candidate_path.is_file() and v_root is not None:
            alt_path = v_root / series / episode / video_name
            if alt_path.is_file():
                candidate_path = alt_path

        raw_notes = raw_ver.get("notes") or []
        notes = tuple(
            normalize_strategist_note(
                raw_note,
                series=series,
                episode=episode,
                version=version_num,
                video=video_name,
                index=idx,
            )
            for idx, raw_note in enumerate(raw_notes)
        )
        cuts.append(
            CutVersion(
                series=series,
                episode=episode,
                version=version_num,
                video=video_name,
                video_path=candidate_path,
                video_exists=candidate_path.is_file(),
                notes=notes,
            )
        )

    cuts.sort(key=lambda c: c.version)
    return EpisodeRecord(
        series=series,
        episode=episode,
        episode_dir=episode_dir,
        notes_path=n_path,
        versions=tuple(cuts),
        series_bible=series_bible,
        cast_images=cast_images,
    )


def load_dataset(
    examples_root: str | Path = "microdrama-review-examples",
    *,
    video_root: str | Path | None = None,
) -> BenchmarkDataset:
    """Load all example episodes (`*/Episode */notes.json`) and normalize all strategist notes."""
    root = Path(examples_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Examples root directory does not exist: {root}")

    pattern = str(root / "*" / "Episode *" / "notes.json")
    notes_files = sorted(Path(p) for p in glob.glob(pattern))
    if not notes_files:
        # Fallback recursive search if a custom layout directory is provided
        notes_files = sorted(root.rglob("notes.json"))

    if not notes_files:
        raise FileNotFoundError(f"No notes.json files found under {root}")

    episodes = tuple(
        sorted(
            (load_episode_notes_file(nf, video_root=video_root) for nf in notes_files),
            key=lambda ep: (ep.series.lower(), ep.episode.lower()),
        )
    )
    return BenchmarkDataset(root_dir=root, episodes=episodes)


def normalize_predicted_issue(
    raw: Mapping[str, Any],
    *,
    index: int = 0,
    prefix: str = "pred",
) -> PredictedIssue:
    """Normalize a single predicted issue dict `{time, timecode, category, severity, description}`."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"Predicted issue must be a JSON object/dict, got {type(raw).__name__}")

    raw_tc = raw.get("timecode")
    raw_tc_str = str(raw_tc).strip() if raw_tc is not None and str(raw_tc).strip() else None

    if raw.get("time") is not None:
        time_sec = parse_timecode(raw["time"])
    elif raw.get("timestamp_sec") is not None:
        time_sec = parse_timecode(raw["timestamp_sec"])
    elif raw_tc_str is not None:
        time_sec = parse_timecode(raw_tc_str)
    else:
        raise ValueError(f"Predicted issue at index {index} missing both 'time' and 'timecode'")

    canonical_tc = format_timecode(time_sec, decimals=1)

    desc_val = raw.get("description")
    if desc_val is None:
        desc_val = raw.get("text", "")
    description = clean_note_text(str(desc_val))

    raw_cat = str(raw.get("category", "")).strip()
    category = normalize_category(raw_cat or None, fallback_text=description)
    severity = normalize_severity(raw.get("severity"))
    shot_id = raw.get("shot_id")
    issue_id = str(raw.get("issue_id") or f"{prefix}__{index:03d}")

    return PredictedIssue(
        issue_id=issue_id,
        time=time_sec,
        timecode=canonical_tc,
        category=category,
        severity=severity,
        description=description,
        raw_timecode=raw_tc_str,
        raw_category=raw_cat,
        shot_id=shot_id,
    )


def _extract_optional_float(mapping: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            val = float(mapping[key])
            if math.isfinite(val) and val >= 0.0:
                return val
    for nested_key in ("metadata", "metrics", "stats", "usage", "telemetry"):
        nested = mapping.get(nested_key)
        if isinstance(nested, Mapping):
            for key in keys:
                if key in nested and nested[key] is not None:
                    val = float(nested[key])
                    if math.isfinite(val) and val >= 0.0:
                        return val
    return None


def parse_cut_prediction_payload(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    series: str = "",
    episode: str = "",
    version: int | str = 1,
    video: str | None = None,
    default_cost_usd: float | None = None,
    default_duration_seconds: float | None = None,
) -> CutPrediction:
    """Parse a shared-format prediction payload (`{issues: [...]}` or `[...]`) into a CutPrediction."""
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        raw_issues = list(payload)
        meta_map: Mapping[str, Any] = {}
    elif isinstance(payload, Mapping):
        if (
            "issues" not in payload
            and "notes" not in payload
            and isinstance(payload.get("result"), Mapping)
        ):
            merged_payload = dict(payload["result"])
            for k, v in payload.items():
                if k != "result" and k not in merged_payload:
                    merged_payload[k] = v
            payload = merged_payload
        if "issues" in payload and isinstance(payload["issues"], Sequence):
            raw_issues = list(payload["issues"])
        elif "notes" in payload and isinstance(payload["notes"], Sequence):
            raw_issues = list(payload["notes"])
        else:
            raw_issues = []
        meta_map = payload
        series = str(payload.get("series") or series).strip()
        episode = str(payload.get("episode") or episode).strip()
        if payload.get("version") is not None:
            version = payload["version"]
        elif payload.get("video") is not None and not video:
            version = payload["video"]
        if payload.get("video") is not None:
            video = str(payload["video"]).strip()
    else:
        raise ValueError(f"Unsupported prediction payload type: {type(payload).__name__}")

    ver_num = parse_version_number(version)
    video_name = video or f"v{ver_num}.mp4"
    prefix = f"{slugify(series or 'ep')}__{slugify(episode or 'cut')}__v{ver_num}"

    issues = tuple(
        normalize_predicted_issue(item, index=idx, prefix=prefix)
        for idx, item in enumerate(raw_issues)
    )

    cost_usd = _extract_optional_float(
        meta_map, ("cost_usd", "cost", "total_cost_usd", "estimated_cost_usd")
    )
    if cost_usd is None:
        cost_usd = default_cost_usd

    duration_seconds = _extract_optional_float(
        meta_map,
        ("duration_seconds", "latency_seconds", "elapsed_seconds", "runtime_seconds", "duration"),
    )
    if duration_seconds is None:
        duration_seconds = default_duration_seconds

    extra_meta = {
        k: v
        for k, v in meta_map.items()
        if k not in {"issues", "notes", "series", "episode", "version", "video"}
    }

    return CutPrediction(
        series=series,
        episode=episode,
        version=ver_num,
        video=video_name,
        issues=issues,
        cost_usd=cost_usd,
        duration_seconds=duration_seconds,
        metadata=extra_meta,
    )


def _match_series_episode_names(
    series: str,
    episode: str,
    dataset: BenchmarkDataset | None,
) -> tuple[str, str]:
    """Canonicalize series/episode casing against the loaded dataset when possible."""
    if dataset is None:
        return series.strip(), episode.strip()
    s_low = series.strip().lower()
    e_low = episode.strip().lower()
    s_slug = slugify(series)
    e_slug = slugify(episode)
    for ep in dataset.episodes:
        if (ep.series.lower() == s_low or slugify(ep.series) == s_slug) and (
            ep.episode.lower() == e_low or slugify(ep.episode) == e_slug
        ):
            return ep.series, ep.episode
    return series.strip(), episode.strip()


def _parse_cut_key_string(key_str: str) -> tuple[str, str, int] | None:
    """Parse composite cut keys like 'Series/Episode 01/v1' or 'Series::Episode 01::v1.mp4'."""
    for sep in ("::", "/"):
        parts = [p.strip() for p in key_str.split(sep) if p.strip()]
        if len(parts) >= 3:
            try:
                ver = parse_version_number(parts[-1])
                return (parts[-3], parts[-2], ver)
            except ValueError:
                continue
    return None


def load_predictions(
    source: str | Path | Mapping[str, Any] | Sequence[Any],
    dataset: BenchmarkDataset | None = None,
    *,
    default_cut: tuple[str, str, int] | None = None,
) -> dict[tuple[str, str, int], CutPrediction]:
    """Load precomputed review predictions from a JSON file, directory, or in-memory object.

    Supported layouts:
    1. Single-cut JSON: ``{"issues": [...], "series": "...", "episode": "...", "version": 1}``
       (or using ``default_cut`` when series/episode/version are omitted).
    2. Batch list JSON: ``{"predictions": [{"series": ..., "episode": ..., "version": ..., "issues": [...]}]}``
       or a top-level list ``[...]`` of cut prediction objects.
    3. Keyed map JSON: ``{"Series/Episode 01/v1": {"issues": [...]}, ...}``
    4. Nested map JSON: ``{"Series": {"Episode 01": {"v1": {"issues": [...]}}}}``
    5. Directory of JSON files: ``<dir>/<Series>/<Episode>/v1.json`` or any ``*.json`` containing cut metadata.
    """
    results: dict[tuple[str, str, int], CutPrediction] = {}

    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            for json_file in sorted(path.rglob("*.json")):
                rel_parts = json_file.relative_to(path).parts
                inferred_cut: tuple[str, str, int] | None = None
                if len(rel_parts) >= 3:
                    try:
                        ver = parse_version_number(json_file.stem)
                        s_name, e_name = _match_series_episode_names(
                            rel_parts[-3], rel_parts[-2], dataset
                        )
                        inferred_cut = (s_name, e_name, ver)
                    except ValueError:
                        inferred_cut = None
                sub = load_predictions(
                    json.loads(json_file.read_text(encoding="utf-8")),
                    dataset=dataset,
                    default_cut=inferred_cut or default_cut,
                )
                results.update(sub)
            return results

        raw_data = json.loads(path.read_text(encoding="utf-8"))
        return load_predictions(raw_data, dataset=dataset, default_cut=default_cut)

    # Top-level list: either a list of cut objects or a raw list of issues for default_cut
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        items = list(source)
        if not items:
            if default_cut is not None:
                s_name, e_name = _match_series_episode_names(
                    default_cut[0], default_cut[1], dataset
                )
                cp = parse_cut_prediction_payload(
                    [], series=s_name, episode=e_name, version=default_cut[2]
                )
                results[cp.key] = cp
            return results
        first = items[0]
        if isinstance(first, Mapping) and ("issues" in first or ("series" in first and "episode" in first)):
            for entry in items:
                s_name, e_name = _match_series_episode_names(
                    str(entry.get("series", "")), str(entry.get("episode", "")), dataset
                )
                cp = parse_cut_prediction_payload(entry, series=s_name, episode=e_name)
                results[cp.key] = cp
            return results
        if default_cut is not None:
            s_name, e_name = _match_series_episode_names(default_cut[0], default_cut[1], dataset)
            cp = parse_cut_prediction_payload(
                items, series=s_name, episode=e_name, version=default_cut[2]
            )
            results[cp.key] = cp
            return results
        raise ValueError("Top-level issue list requires `default_cut` or cut metadata")

    if not isinstance(source, Mapping):
        raise ValueError(f"Unsupported predictions source: {type(source).__name__}")

    # Batch wrapper: {"predictions": [...]} or {"cuts": [...]}
    for batch_key in ("predictions", "cuts", "results"):
        if batch_key in source and isinstance(source[batch_key], (Sequence, Mapping)):
            return load_predictions(source[batch_key], dataset=dataset, default_cut=default_cut)

    # Single-cut payload: {"issues": [...]}
    if "issues" in source and isinstance(source["issues"], Sequence):
        s_raw = str(source.get("series") or (default_cut[0] if default_cut else ""))
        e_raw = str(source.get("episode") or (default_cut[1] if default_cut else ""))
        v_raw: int | str = (
            source.get("version")
            or source.get("video")
            or (default_cut[2] if default_cut else 1)
        )
        if not s_raw or not e_raw:
            raise ValueError(
                "Single-cut prediction JSON is missing 'series'/'episode' and no default_cut was given"
            )
        s_name, e_name = _match_series_episode_names(s_raw, e_raw, dataset)
        cp = parse_cut_prediction_payload(source, series=s_name, episode=e_name, version=v_raw)
        results[cp.key] = cp
        return results

    # Otherwise either composite string keys ("Series/Episode/v1": {...}) or nested {series: {episode: {v1: {...}}}}
    for key, val in source.items():
        parsed_key = _parse_cut_key_string(str(key))
        if parsed_key is not None and isinstance(val, (Mapping, Sequence)):
            s_name, e_name = _match_series_episode_names(parsed_key[0], parsed_key[1], dataset)
            cp = parse_cut_prediction_payload(
                val, series=s_name, episode=e_name, version=parsed_key[2]
            )
            results[cp.key] = cp
        elif isinstance(val, Mapping):
            for ep_key, ep_val in val.items():
                if not isinstance(ep_val, Mapping):
                    continue
                if "issues" in ep_val:
                    # { "Series/Episode": {"version": 1, "issues": [...]} }
                    continue
                for ver_key, ver_val in ep_val.items():
                    if isinstance(ver_val, (Mapping, Sequence)):
                        ver_num = parse_version_number(str(ver_key))
                        s_name, e_name = _match_series_episode_names(
                            str(key), str(ep_key), dataset
                        )
                        cp = parse_cut_prediction_payload(
                            ver_val, series=s_name, episode=e_name, version=ver_num
                        )
                        results[cp.key] = cp

    return results
