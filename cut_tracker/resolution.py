"""Map strategist notes or AI review issues across aligned video cuts."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from cut_tracker.aligner import AlignedSegment, AlignmentResult
from cut_tracker.timeline import VideoTimeline, format_timecode, parse_timecode

ResolutionStatus = Literal[
    "fixed_by_deletion",
    "fixed_by_modification",
    "shifted_unresolved",
    "persisting_unchanged",
]

ALL_RESOLUTION_STATUSES: tuple[ResolutionStatus, ...] = (
    "fixed_by_deletion",
    "fixed_by_modification",
    "shifted_unresolved",
    "persisting_unchanged",
)

DEFAULT_SHIFT_THRESHOLD: float = 0.25


@dataclass(frozen=True)
class ReviewNote:
    """Normalized strategist note or AI review issue attached to an older cut `vN`."""

    index: int
    time: float
    timecode: str
    text: str
    category: str | None = None
    severity: str | None = None
    replies: tuple[str, ...] = ()
    note_id: str | None = None
    source_version: int | str | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "index": self.index,
            "time": round(self.time, 4),
            "timecode": self.timecode,
            "text": self.text,
        }
        if self.category is not None:
            payload["category"] = self.category
        if self.severity is not None:
            payload["severity"] = self.severity
        if self.replies:
            payload["replies"] = list(self.replies)
        if self.note_id is not None:
            payload["id"] = self.note_id
        if self.source_version is not None:
            payload["source_version"] = self.source_version
        return payload


@dataclass(frozen=True)
class LoadedNotes:
    """Container for parsed notes/issues and episode metadata."""

    notes: list[ReviewNote]
    source_version: int | str | None = None
    series: str | None = None
    episode: str | None = None
    source_path: str | None = None


@dataclass(frozen=True)
class ResolvedNote:
    """Note or AI issue projected from `vN` onto `vM` with resolution classification."""

    note: ReviewNote
    status: ResolutionStatus
    old_time: float
    old_timecode: str
    new_time: float | None
    new_timecode: str | None
    delta_t: float | None
    segment_kind: str
    similarity: float | None
    explanation: str

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "index": self.note.index,
            "status": self.status,
            "old_time": round(self.old_time, 4),
            "old_timecode": self.old_timecode,
            "new_time": round(self.new_time, 4) if self.new_time is not None else None,
            "new_timecode": self.new_timecode,
            "delta_t": round(self.delta_t, 4) if self.delta_t is not None else None,
            "text": self.note.text,
            "category": self.note.category,
            "severity": self.note.severity,
            "replies": list(self.note.replies),
            "segment_kind": self.segment_kind,
            "similarity": round(self.similarity, 4) if self.similarity is not None else None,
            "explanation": self.explanation,
        }
        if self.note.note_id is not None:
            payload["id"] = self.note.note_id
        if self.note.source_version is not None:
            payload["source_version"] = self.note.source_version
        return payload


@dataclass
class ResolutionReport:
    """Aggregated note resolution results from `vN` -> `vM`."""

    resolved_notes: list[ResolvedNote]
    shift_threshold: float = DEFAULT_SHIFT_THRESHOLD
    source_version: int | str | None = None
    series: str | None = None
    episode: str | None = None
    source_path: str | None = None

    @property
    def counts(self) -> dict[ResolutionStatus, int]:
        tally: dict[ResolutionStatus, int] = {status: 0 for status in ALL_RESOLUTION_STATUSES}
        for item in self.resolved_notes:
            tally[item.status] += 1
        return tally

    def to_dict(self) -> dict[str, object]:
        return {
            "source_notes_path": self.source_path,
            "series": self.series,
            "episode": self.episode,
            "source_version": self.source_version,
            "shift_threshold": round(self.shift_threshold, 4),
            "total_notes": len(self.resolved_notes),
            "counts": dict(self.counts),
            "notes": [item.to_dict() for item in self.resolved_notes],
        }


def _extract_version_number(label: str | int | None) -> int | None:
    if label is None:
        return None
    if isinstance(label, int):
        return label
    text = str(label).strip()
    if text.isdigit():
        return int(text)
    match = re.search(r"(?:^|[^a-zA-Z0-9])v(\d+)(?:[^a-zA-Z0-9]|$)", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def _select_version_entry(
    versions: Sequence[Mapping[str, Any]],
    old_cut_path: str | os.PathLike[str] | None,
    source_version: int | str | None,
) -> Mapping[str, Any]:
    if not versions:
        return {}

    if source_version is not None:
        target_str = str(source_version).strip().lower()
        target_num = _extract_version_number(source_version)
        for entry in versions:
            if str(entry.get("video", "")).strip().lower() == target_str:
                return entry
            if str(entry.get("version", "")).strip().lower() == target_str:
                return entry
            if target_num is not None and _extract_version_number(entry.get("version")) == target_num:
                return entry
        raise ValueError(f"Requested source_version={source_version!r} not found in notes versions.")

    if old_cut_path is not None:
        base = os.path.basename(str(old_cut_path)).lower()
        for entry in versions:
            if str(entry.get("video", "")).strip().lower() == base:
                return entry
        cut_ver = _extract_version_number(base)
        if cut_ver is not None:
            for entry in versions:
                if _extract_version_number(entry.get("version")) == cut_ver:
                    return entry

    # Fallback: first version that actually carries notes, else first version
    for entry in versions:
        if entry.get("notes") or entry.get("issues"):
            return entry
    return versions[0]


def normalize_note_item(
    raw: Mapping[str, Any] | ReviewNote,
    index: int = 0,
    source_version: int | str | None = None,
) -> ReviewNote:
    """Convert a raw strategist note dict or AI review issue dict into a `ReviewNote`."""
    if isinstance(raw, ReviewNote):
        return raw

    time_val: float | None = None
    for key in ("time", "timestamp", "time_seconds", "seconds", "start_time", "start"):
        if key in raw and raw[key] is not None:
            time_val = parse_timecode(raw[key])
            break

    raw_tc = raw.get("timecode")
    if time_val is None:
        if raw_tc is not None:
            time_val = parse_timecode(raw_tc)
        else:
            raise ValueError(f"Note item at index {index} has neither 'time' nor 'timecode': {raw!r}")

    timecode_str = str(raw_tc).strip() if raw_tc is not None and str(raw_tc).strip() else format_timecode(time_val)

    text_val = ""
    for key in ("text", "description", "message", "note", "summary", "issue"):
        if key in raw and raw[key] is not None:
            text_val = str(raw[key]).strip()
            break

    category = str(raw["category"]).strip() if raw.get("category") is not None else None
    severity = str(raw["severity"]).strip() if raw.get("severity") is not None else None
    raw_id = raw.get("id") if raw.get("id") is not None else raw.get("note_id")
    note_id = str(raw_id) if raw_id is not None else None

    raw_replies = raw.get("replies") or ()
    replies = tuple(str(r) for r in raw_replies) if isinstance(raw_replies, (list, tuple)) else (str(raw_replies),)
    ver = raw.get("source_version", source_version)

    return ReviewNote(
        index=index,
        time=float(time_val),
        timecode=timecode_str,
        text=text_val,
        category=category,
        severity=severity,
        replies=replies,
        note_id=note_id,
        source_version=ver,
    )


def load_notes(
    source: str | os.PathLike[str] | Mapping[str, Any] | Sequence[Any],
    old_cut_path: str | os.PathLike[str] | None = None,
    source_version: int | str | None = None,
) -> LoadedNotes:
    """Load strategist `notes.json` or AI review `issues` JSON from path or parsed object."""
    source_path: str | None = None
    if isinstance(source, (str, os.PathLike)):
        resolved = str(Path(source))
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"Notes/review JSON file not found: {resolved}")
        source_path = resolved
        with open(resolved, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    else:
        payload = source

    series: str | None = None
    episode: str | None = None
    chosen_version: int | str | None = source_version
    raw_items: Sequence[Any]

    if isinstance(payload, Mapping):
        series = str(payload["series"]) if payload.get("series") is not None else None
        episode = str(payload["episode"]) if payload.get("episode") is not None else None

        if isinstance(payload.get("versions"), Sequence) and not isinstance(payload.get("versions"), (str, bytes)):
            entry = _select_version_entry(payload["versions"], old_cut_path=old_cut_path, source_version=source_version)
            chosen_version = entry.get("version", source_version)
            raw_items = entry.get("notes") or entry.get("issues") or []
        elif isinstance(payload.get("notes"), Sequence) and not isinstance(payload.get("notes"), (str, bytes)):
            chosen_version = payload.get("version", source_version)
            raw_items = payload["notes"]
        elif isinstance(payload.get("issues"), Sequence) and not isinstance(payload.get("issues"), (str, bytes)):
            chosen_version = payload.get("version", source_version)
            raw_items = payload["issues"]
        elif isinstance(payload.get("review"), Mapping) and isinstance(payload["review"].get("issues"), Sequence):
            raw_items = payload["review"]["issues"]
        elif isinstance(payload.get("results"), Sequence) and not isinstance(payload.get("results"), (str, bytes)):
            raw_items = payload["results"]
        else:
            raise ValueError(
                "Unsupported notes/review JSON object: expected 'versions', 'notes', or 'issues' key."
            )
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        raw_items = payload
    else:
        raise ValueError(f"Unsupported notes/review payload type: {type(payload).__name__}")

    notes = [
        normalize_note_item(item, index=idx, source_version=chosen_version)
        for idx, item in enumerate(raw_items)
    ]

    return LoadedNotes(
        notes=notes,
        source_version=chosen_version,
        series=series,
        episode=episode,
        source_path=source_path,
    )


def _classify_single_note(
    note: ReviewNote,
    alignment: AlignmentResult,
    shift_threshold: float,
) -> ResolvedNote:
    old_t = note.time
    clamped_old_t = max(0.0, min(alignment.old_duration, old_t)) if alignment.old_duration > 0 else max(0.0, old_t)
    seg: AlignedSegment | None = alignment.segment_for_old_time(clamped_old_t)

    if seg is None:
        if alignment.new_duration <= 0 and alignment.old_duration > 0:
            return ResolvedNote(
                note=note,
                status="fixed_by_deletion",
                old_time=old_t,
                old_timecode=note.timecode,
                new_time=None,
                new_timecode=None,
                delta_t=None,
                segment_kind="deleted",
                similarity=None,
                explanation="Entire cut was removed in new version.",
            )
        return ResolvedNote(
            note=note,
            status="persisting_unchanged",
            old_time=old_t,
            old_timecode=note.timecode,
            new_time=old_t,
            new_timecode=format_timecode(old_t),
            delta_t=0.0,
            segment_kind="unchanged",
            similarity=1.0,
            explanation="No timeline segments available; timestamp unchanged.",
        )

    if seg.kind == "deleted":
        return ResolvedNote(
            note=note,
            status="fixed_by_deletion",
            old_time=old_t,
            old_timecode=note.timecode,
            new_time=None,
            new_timecode=None,
            delta_t=None,
            segment_kind="deleted",
            similarity=None,
            explanation=(
                f"Segment [{format_timecode(seg.old_start)}-{format_timecode(seg.old_end)}] "
                f"was trimmed/removed in new cut (at {format_timecode(seg.new_start)})."
            ),
        )

    if seg.kind == "modified":
        projected = seg.project_timestamp(clamped_old_t)
        assert projected is not None
        projected = max(0.0, min(alignment.new_duration, projected)) if alignment.new_duration > 0 else projected
        dt = projected - old_t
        sim_str = f"{seg.similarity:.2f}" if seg.similarity is not None else "n/a"
        return ResolvedNote(
            note=note,
            status="fixed_by_modification",
            old_time=old_t,
            old_timecode=note.timecode,
            new_time=projected,
            new_timecode=format_timecode(projected),
            delta_t=dt,
            segment_kind="modified",
            similarity=seg.similarity,
            explanation=(
                f"Shot [{format_timecode(seg.old_start)}-{format_timecode(seg.old_end)}] "
                f"was re-rendered/modified in place at "
                f"[{format_timecode(seg.new_start)}-{format_timecode(seg.new_end)}] "
                f"(similarity={sim_str})."
            ),
        )

    # Unchanged segment: check time shift delta_t against shift_threshold
    seg_dt = seg.delta_t if seg.delta_t is not None else (seg.new_start - seg.old_start)
    projected = clamped_old_t + seg_dt
    if alignment.new_duration > 0:
        projected = max(0.0, min(alignment.new_duration, projected))
    actual_dt = projected - clamped_old_t

    if abs(actual_dt) > shift_threshold:
        return ResolvedNote(
            note=note,
            status="shifted_unresolved",
            old_time=old_t,
            old_timecode=note.timecode,
            new_time=projected,
            new_timecode=format_timecode(projected),
            delta_t=actual_dt,
            segment_kind="unchanged",
            similarity=seg.similarity,
            explanation=(
                f"Shot is visually unchanged (similarity={seg.similarity:.2f}) "
                f"but shifted by {actual_dt:+.2f}s to {format_timecode(projected)}."
            ),
        )

    return ResolvedNote(
        note=note,
        status="persisting_unchanged",
        old_time=old_t,
        old_timecode=note.timecode,
        new_time=projected,
        new_timecode=format_timecode(projected),
        delta_t=actual_dt,
        segment_kind="unchanged",
        similarity=seg.similarity,
        explanation=(
            f"Shot persists visually unchanged at {format_timecode(projected)} "
            f"(delta_t={actual_dt:+.2f}s, similarity={seg.similarity:.2f})."
        ),
    )


def resolve_notes(
    notes: LoadedNotes | Sequence[ReviewNote | Mapping[str, Any]],
    alignment: AlignmentResult,
    shift_threshold: float = DEFAULT_SHIFT_THRESHOLD,
) -> ResolutionReport:
    """Project and classify all notes/issues from `vN` onto `vM` using `alignment`."""
    if shift_threshold < 0:
        raise ValueError(f"shift_threshold must be non-negative, got {shift_threshold}")

    if isinstance(notes, LoadedNotes):
        note_list = notes.notes
        source_version = notes.source_version
        series = notes.series
        episode = notes.episode
        source_path = notes.source_path
    else:
        note_list = [normalize_note_item(item, index=i) for i, item in enumerate(notes)]
        source_version = None
        series = None
        episode = None
        source_path = None

    resolved = [_classify_single_note(note, alignment, shift_threshold=shift_threshold) for note in note_list]

    return ResolutionReport(
        resolved_notes=resolved,
        shift_threshold=shift_threshold,
        source_version=source_version,
        series=series,
        episode=episode,
        source_path=source_path,
    )


def render_markdown_report(
    old_timeline: VideoTimeline,
    new_timeline: VideoTimeline,
    alignment: AlignmentResult,
    resolution: ResolutionReport | None = None,
) -> str:
    """Render a concise, human-readable Markdown cut comparison and note resolution report."""
    lines: list[str] = ["# Cut Alignment & Note Resolution Report", ""]

    if resolution and (resolution.series or resolution.episode):
        title_parts = [p for p in (resolution.series, resolution.episode) if p]
        lines.append(f"**Project:** {' — '.join(title_parts)}")

    old_name = os.path.basename(old_timeline.metadata.path)
    new_name = os.path.basename(new_timeline.metadata.path)
    net_dt = new_timeline.duration - old_timeline.duration
    lines.extend(
        [
            f"- **Old Cut:** `{old_name}` ({format_timecode(old_timeline.duration)}, "
            f"{old_timeline.duration:.2f}s, {len(old_timeline.shots)} shots)",
            f"- **New Cut:** `{new_name}` ({format_timecode(new_timeline.duration)}, "
            f"{new_timeline.duration:.2f}s, {len(new_timeline.shots)} shots)",
            f"- **Net Duration Delta:** `{net_dt:+.2f}s`",
            "",
            "## Timeline Alignment",
            "",
            "| # | Segment | Old Span | New Span | Delta t | Similarity |",
            "|---:|:---|:---|:---|---:|---:|",
        ]
    )

    for idx, seg in enumerate(alignment.segments, start=1):
        old_span = (
            f"`{format_timecode(seg.old_start)}`–`{format_timecode(seg.old_end)}`"
            if seg.kind != "inserted"
            else f"@ `{format_timecode(seg.old_start)}`"
        )
        new_span = (
            f"`{format_timecode(seg.new_start)}`–`{format_timecode(seg.new_end)}`"
            if seg.kind != "deleted"
            else f"@ `{format_timecode(seg.new_start)}`"
        )
        dt_str = f"`{seg.delta_t:+.2f}s`" if seg.delta_t is not None else "—"
        sim_str = f"{seg.similarity:.3f}" if seg.similarity is not None else "—"
        lines.append(f"| {idx} | `{seg.kind}` | {old_span} | {new_span} | {dt_str} | {sim_str} |")

    if resolution is not None:
        counts = resolution.counts
        lines.extend(
            [
                "",
                "## Note Resolution Summary",
                "",
                f"- **Total Notes Evaluated:** {len(resolution.resolved_notes)}",
                f"- `fixed_by_deletion`: **{counts['fixed_by_deletion']}**",
                f"- `fixed_by_modification`: **{counts['fixed_by_modification']}**",
                f"- `shifted_unresolved`: **{counts['shifted_unresolved']}**",
                f"- `persisting_unchanged`: **{counts['persisting_unchanged']}**",
                "",
            ]
        )

        if resolution.resolved_notes:
            lines.extend(
                [
                    "## Detailed Note Mapping",
                    "",
                    "| # | Status | Old Time | Projected New Time | Delta t | Note / Issue |",
                    "|---:|:---|:---|:---|---:|:---|",
                ]
            )
            for item in resolution.resolved_notes:
                new_tc = f"`{item.new_timecode}`" if item.new_timecode is not None else "*(removed)*"
                dt_str = f"`{item.delta_t:+.2f}s`" if item.delta_t is not None else "—"
                clean_text = item.note.text.replace("\n", " ").replace("|", "\\|")
                if item.note.category:
                    prefix = f"[{item.note.category}"
                    if item.note.severity:
                        prefix += f" / {item.note.severity}"
                    prefix += "] "
                    clean_text = prefix + clean_text
                lines.append(
                    f"| {item.note.index + 1} | `{item.status}` | `{item.old_timecode}` | "
                    f"{new_tc} | {dt_str} | {clean_text} |"
                )

    lines.append("")
    return "\n".join(lines)
