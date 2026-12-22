"""Visual cut-to-cut timeline aligner and strategist/AI review note resolution tracker."""

from __future__ import annotations

import os

from cut_tracker.aligner import (
    AlignedSegment,
    AlignmentConfig,
    AlignmentResult,
    SegmentKind,
    align_timelines,
)
from cut_tracker.resolution import (
    ALL_RESOLUTION_STATUSES,
    DEFAULT_SHIFT_THRESHOLD,
    LoadedNotes,
    ResolutionReport,
    ResolutionStatus,
    ResolvedNote,
    ReviewNote,
    load_notes,
    normalize_note_item,
    render_markdown_report,
    resolve_notes,
)
from cut_tracker.timeline import (
    DEFAULT_SAMPLE_FPS,
    FrameFingerprint,
    Shot,
    VideoMetadata,
    VideoTimeline,
    compute_dhash,
    compute_spatial_hsv_histogram,
    detect_shots,
    dhash_similarity,
    discover_video_metadata,
    extract_timeline,
    format_timecode,
    frame_components_similarity,
    frame_similarity,
    hsv_similarity,
    parse_timecode,
)


def build_report_payload(
    old_timeline: VideoTimeline,
    new_timeline: VideoTimeline,
    alignment: AlignmentResult,
    resolution: ResolutionReport | None = None,
) -> dict[str, object]:
    """Assemble the complete JSON-serializable cut comparison and note resolution payload."""
    return {
        "old_cut": old_timeline.to_summary_dict(),
        "new_cut": new_timeline.to_summary_dict(),
        "alignment": alignment.to_dict(),
        "resolution": resolution.to_dict() if resolution is not None else None,
    }


def compare_cuts(
    old_cut_path: str | os.PathLike[str],
    new_cut_path: str | os.PathLike[str],
    notes_path: str | os.PathLike[str] | None = None,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    shift_threshold: float = DEFAULT_SHIFT_THRESHOLD,
    source_version: int | str | None = None,
    backend: str = "auto",
    alignment_config: AlignmentConfig | None = None,
) -> tuple[VideoTimeline, VideoTimeline, AlignmentResult, ResolutionReport | None]:
    """Run full timeline extraction, alignment, and optional note resolution."""
    old_tl = extract_timeline(old_cut_path, sample_fps=sample_fps, backend=backend)
    new_tl = extract_timeline(new_cut_path, sample_fps=sample_fps, backend=backend)
    alignment = align_timelines(old_tl, new_tl, config=alignment_config)

    resolution: ResolutionReport | None = None
    if notes_path is not None:
        loaded = load_notes(
            notes_path,
            old_cut_path=old_cut_path,
            source_version=source_version,
        )
        resolution = resolve_notes(loaded, alignment, shift_threshold=shift_threshold)

    return old_tl, new_tl, alignment, resolution

__all__ = [
    "ALL_RESOLUTION_STATUSES",
    "AlignedSegment",
    "AlignmentConfig",
    "AlignmentResult",
    "DEFAULT_SAMPLE_FPS",
    "DEFAULT_SHIFT_THRESHOLD",
    "FrameFingerprint",
    "LoadedNotes",
    "ResolutionReport",
    "ResolutionStatus",
    "ResolvedNote",
    "ReviewNote",
    "SegmentKind",
    "Shot",
    "VideoMetadata",
    "VideoTimeline",
    "align_timelines",
    "build_report_payload",
    "compare_cuts",
    "compute_dhash",
    "compute_spatial_hsv_histogram",
    "detect_shots",
    "dhash_similarity",
    "discover_video_metadata",
    "extract_timeline",
    "format_timecode",
    "frame_components_similarity",
    "frame_similarity",
    "hsv_similarity",
    "load_notes",
    "normalize_note_item",
    "parse_timecode",
    "render_markdown_report",
    "resolve_notes",
]
