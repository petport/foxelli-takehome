"""Monotonic dynamic-programming (Gotoh / Smith-Waterman) timeline aligner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from cut_tracker.timeline import (
    FrameFingerprint,
    THERMOMETER_MAX_L1,
    VideoTimeline,
    format_timecode,
    frame_components_similarity,
    hsv_similarity,
)

SegmentKind = Literal["unchanged", "modified", "deleted", "inserted"]

_STATE_M = 0
_STATE_D = 1
_STATE_I = 2


@dataclass(frozen=True)
class AlignmentConfig:
    """Thresholds and affine-gap scoring hyperparameters for timeline alignment."""

    unchanged_threshold: float = 0.88
    unchanged_component_min: float = 0.82
    modified_threshold: float = 0.63
    modified_dhash_min: float = 0.62
    modified_hsv_min: float = 0.80
    gap_open_penalty: float = 0.25
    mismatch_penalty: float = 0.35
    continuity_bonus: float = 0.005
    dhash_weight: float = 0.55
    hsv_weight: float = 0.45
    merge_inplace_replacements: bool = True
    inplace_min_similarity: float = 0.25
    inplace_min_duration_ratio: float = 0.35
    boundary_snap_tolerance: float = 0.22


@dataclass(frozen=True)
class AlignedSegment:
    """Aligned interval mapping `[old_start, old_end]` in vN to `[new_start, new_end]` in vM."""

    kind: SegmentKind
    old_start: float
    old_end: float
    new_start: float
    new_end: float
    delta_t: float | None = None
    similarity: float | None = None

    @property
    def old_duration(self) -> float:
        return max(0.0, self.old_end - self.old_start)

    @property
    def new_duration(self) -> float:
        return max(0.0, self.new_end - self.new_start)

    def project_timestamp(self, old_time: float) -> float | None:
        """Project a timestamp from `old_cut` onto `new_cut` within this segment."""
        if self.kind == "deleted":
            return None
        if self.kind == "inserted":
            return self.new_start
        if self.kind == "unchanged":
            offset = self.delta_t if self.delta_t is not None else (self.new_start - self.old_start)
            projected = old_time + offset
            return max(self.new_start, min(self.new_end, projected))
        # Modified: proportional interpolation across the re-rendered shot interval
        old_span = self.old_end - self.old_start
        if old_span <= 1e-9:
            return self.new_start
        ratio = max(0.0, min(1.0, (old_time - self.old_start) / old_span))
        return self.new_start + ratio * (self.new_end - self.new_start)

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "old_start": round(self.old_start, 4),
            "old_end": round(self.old_end, 4),
            "old_start_timecode": format_timecode(self.old_start),
            "old_end_timecode": format_timecode(self.old_end),
            "old_duration": round(self.old_duration, 4),
            "new_start": round(self.new_start, 4),
            "new_end": round(self.new_end, 4),
            "new_start_timecode": format_timecode(self.new_start),
            "new_end_timecode": format_timecode(self.new_end),
            "new_duration": round(self.new_duration, 4),
            "delta_t": round(self.delta_t, 4) if self.delta_t is not None else None,
            "similarity": round(self.similarity, 4) if self.similarity is not None else None,
        }


@dataclass
class AlignmentResult:
    """Complete monotonic alignment between two versioned video cuts."""

    old_duration: float
    new_duration: float
    score: float
    segments: list[AlignedSegment]

    def segment_for_old_time(self, old_time: float) -> AlignedSegment | None:
        """Find the non-inserted segment covering `old_time` in `old_cut`."""
        old_bearing = [seg for seg in self.segments if seg.kind != "inserted" and seg.old_end > seg.old_start]
        if not old_bearing:
            return self.segments[0] if self.segments else None

        clamped = max(0.0, min(self.old_duration, float(old_time)))
        for idx, seg in enumerate(old_bearing):
            is_last = idx == len(old_bearing) - 1
            if seg.old_start <= clamped < seg.old_end or (is_last and clamped <= seg.old_end + 1e-6):
                return seg
        return old_bearing[-1]

    def project_time(self, old_time: float) -> float | None:
        """Map `old_time` from `old_cut` onto `new_cut` (`None` if deleted)."""
        seg = self.segment_for_old_time(old_time)
        if seg is None:
            return None
        return seg.project_timestamp(max(0.0, min(self.old_duration, float(old_time))))

    def summary(self) -> dict[str, object]:
        counts = {"unchanged": 0, "modified": 0, "deleted": 0, "inserted": 0}
        old_secs = {"unchanged": 0.0, "modified": 0.0, "deleted": 0.0}
        new_secs = {"unchanged": 0.0, "modified": 0.0, "inserted": 0.0}
        for seg in self.segments:
            counts[seg.kind] += 1
            if seg.kind in old_secs:
                old_secs[seg.kind] += seg.old_duration
            if seg.kind in new_secs:
                new_secs[seg.kind] += seg.new_duration
        return {
            "unchanged_count": counts["unchanged"],
            "modified_count": counts["modified"],
            "deleted_count": counts["deleted"],
            "inserted_count": counts["inserted"],
            "unchanged_old_seconds": round(old_secs["unchanged"], 4),
            "modified_old_seconds": round(old_secs["modified"], 4),
            "deleted_old_seconds": round(old_secs["deleted"], 4),
            "inserted_new_seconds": round(new_secs["inserted"], 4),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "old_duration": round(self.old_duration, 4),
            "new_duration": round(self.new_duration, 4),
            "net_duration_change": round(self.new_duration - self.old_duration, 4),
            "score": round(self.score, 4),
            "summary": self.summary(),
            "segments": [seg.to_dict() for seg in self.segments],
        }


def _frame_intervals(
    frames: Sequence[FrameFingerprint],
    sample_fps: float,
    total_duration: float,
) -> tuple[list[float], list[float]]:
    n = len(frames)
    if n == 0:
        return [], []
    step = 1.0 / sample_fps if sample_fps > 0 else 0.2
    starts = [0.0 if i == 0 else float(frames[i].timestamp) for i in range(n)]
    ends = [
        starts[i + 1] if i + 1 < n else max(starts[i] + step, float(total_duration))
        for i in range(n)
    ]
    if total_duration > 0 and ends[-1] > total_duration:
        ends[-1] = max(starts[-1], float(total_duration))
    return starts, ends


def _has_boundary_near(boundaries: Sequence[float], timestamp: float, tol: float) -> bool:
    for b in boundaries:
        if abs(b - timestamp) <= tol:
            return True
    return False


def _split_span_by_boundaries(
    boundaries: Sequence[float],
    start: float,
    end: float,
    tol: float,
) -> list[tuple[float, float]]:
    if end <= start + 1e-6:
        return []
    cuts = [b for b in boundaries if (start + tol) < b < (end - tol)]
    points = [start] + sorted(cuts) + [end]
    return [(points[i], points[i + 1]) for i in range(len(points) - 1) if points[i + 1] - points[i] > 1e-6]


def _align_unanchored_shot_slot(
    del_seg: AlignedSegment,
    ins_seg: AlignedSegment,
    old_timeline: VideoTimeline,
    new_timeline: VideoTimeline,
    config: AlignmentConfig,
) -> list[AlignedSegment] | None:
    """Resolve an adjacent `(deleted, inserted)` slot at the shot level."""
    tol = config.boundary_snap_tolerance
    old_spans = _split_span_by_boundaries(
        old_timeline.shot_boundaries, del_seg.old_start, del_seg.old_end, tol
    )
    new_spans = _split_span_by_boundaries(
        new_timeline.shot_boundaries, ins_seg.new_start, ins_seg.new_end, tol
    )
    if not old_spans or not new_spans:
        return None

    # Single-shot in-place replacement between matched anchors
    if len(old_spans) == 1 and len(new_spans) == 1:
        old_dur = del_seg.old_duration
        new_dur = ins_seg.new_duration
        dur_ratio = min(old_dur, new_dur) / max(old_dur, new_dur)
        cross_sim = _mean_cross_similarity(
            old_timeline.frames,
            new_timeline.frames,
            del_seg.old_start,
            del_seg.old_end,
            ins_seg.new_start,
            ins_seg.new_end,
            config,
        )
        if dur_ratio >= config.inplace_min_duration_ratio and cross_sim >= config.inplace_min_similarity:
            return [
                AlignedSegment(
                    kind="modified",
                    old_start=del_seg.old_start,
                    old_end=del_seg.old_end,
                    new_start=ins_seg.new_start,
                    new_end=ins_seg.new_end,
                    delta_t=ins_seg.new_start - del_seg.old_start,
                    similarity=cross_sim,
                )
            ]
        return None

    # Multi-shot unanchored slot: monotonic shot-level DP to pair re-rendered shots vs pure deletes/inserts
    k_len = len(old_spans)
    l_len = len(new_spans)
    dp = [[0.0] * (l_len + 1) for _ in range(k_len + 1)]
    move = [[0] * (l_len + 1) for _ in range(k_len + 1)]  # 1: delete old, 2: insert new, 3: pair modified
    pair_sims = [[0.0] * l_len for _ in range(k_len)]

    for p in range(1, k_len + 1):
        move[p][0] = 1
    for q in range(1, l_len + 1):
        move[0][q] = 2

    for p in range(1, k_len + 1):
        os_0, os_1 = old_spans[p - 1]
        o_dur = os_1 - os_0
        for q in range(1, l_len + 1):
            ns_0, ns_1 = new_spans[q - 1]
            n_dur = ns_1 - ns_0
            d_ratio = min(o_dur, n_dur) / max(o_dur, n_dur)
            c_sim = _mean_cross_similarity(
                old_timeline.frames, new_timeline.frames, os_0, os_1, ns_0, ns_1, config
            )
            pair_sims[p - 1][q - 1] = c_sim

            best = dp[p - 1][q]
            best_mv = 1
            if dp[p][q - 1] > best:
                best = dp[p][q - 1]
                best_mv = 2

            if d_ratio >= 0.45 and c_sim >= max(0.45, config.inplace_min_similarity):
                cand = dp[p - 1][q - 1] + (c_sim + 0.25 * d_ratio - 0.55)
                if cand > best:
                    best = cand
                    best_mv = 3

            dp[p][q] = best
            move[p][q] = best_mv

    if dp[k_len][l_len] <= 0.0:
        return None

    steps: list[tuple[int, int | None, int | None]] = []
    cp, cq = k_len, l_len
    while cp > 0 or cq > 0:
        mv = move[cp][cq]
        if mv == 3:
            steps.append((3, cp - 1, cq - 1))
            cp -= 1
            cq -= 1
        elif mv == 1:
            steps.append((1, cp - 1, None))
            cp -= 1
        else:
            steps.append((2, None, cq - 1))
            cq -= 1
    steps.reverse()

    out: list[AlignedSegment] = []
    cur_old = del_seg.old_start
    cur_new = ins_seg.new_start
    for mv, oi, ni in steps:
        if mv == 3:
            assert oi is not None and ni is not None
            os_0, os_1 = old_spans[oi]
            ns_0, ns_1 = new_spans[ni]
            out.append(
                AlignedSegment(
                    kind="modified",
                    old_start=os_0,
                    old_end=os_1,
                    new_start=ns_0,
                    new_end=ns_1,
                    delta_t=ns_0 - os_0,
                    similarity=pair_sims[oi][ni],
                )
            )
            cur_old = os_1
            cur_new = ns_1
        elif mv == 1:
            assert oi is not None
            os_0, os_1 = old_spans[oi]
            out.append(
                AlignedSegment(
                    kind="deleted",
                    old_start=os_0,
                    old_end=os_1,
                    new_start=cur_new,
                    new_end=cur_new,
                )
            )
            cur_old = os_1
        else:
            assert ni is not None
            ns_0, ns_1 = new_spans[ni]
            out.append(
                AlignedSegment(
                    kind="inserted",
                    old_start=cur_old,
                    old_end=cur_old,
                    new_start=ns_0,
                    new_end=ns_1,
                )
            )
            cur_new = ns_1
    return out


def _mean_cross_similarity(
    old_frames: Sequence[FrameFingerprint],
    new_frames: Sequence[FrameFingerprint],
    old_start: float,
    old_end: float,
    new_start: float,
    new_end: float,
    config: AlignmentConfig,
) -> float:
    old_slice = [f for f in old_frames if old_start - 1e-6 <= f.timestamp < old_end - 1e-6]
    new_slice = [f for f in new_frames if new_start - 1e-6 <= f.timestamp < new_end - 1e-6]
    if not old_slice or not new_slice:
        return 0.0
    k = min(8, max(len(old_slice), len(new_slice)))
    sims: list[float] = []
    for idx in range(k):
        oi = min(len(old_slice) - 1, (idx * len(old_slice)) // k)
        ni = min(len(new_slice) - 1, (idx * len(new_slice)) // k)
        comb, _, _ = frame_components_similarity(
            old_slice[oi],
            new_slice[ni],
            dhash_weight=config.dhash_weight,
            hsv_weight=config.hsv_weight,
        )
        sims.append(comb)
    return sum(sims) / len(sims)


def _is_unchanged_pair(comb: float, d_sim: float, h_sim: float, config: AlignmentConfig) -> bool:
    return (
        comb >= config.unchanged_threshold
        and d_sim >= config.unchanged_component_min
        and h_sim >= config.unchanged_component_min
    )


@dataclass
class _RawOp:
    op: Literal["unchanged", "modified", "deleted", "inserted"]
    old_idx: int | None
    new_idx: int | None
    sim: float | None


def _smooth_pair_labels(
    ops: list[_RawOp],
    old_boundaries: Sequence[float],
    new_boundaries: Sequence[float],
    old_starts: Sequence[float],
    new_starts: Sequence[float],
    tol: float,
) -> None:
    """Smooth isolated 1-frame classification blips inside unbroken diagonal runs."""
    m = len(ops)
    for k in range(1, m - 1):
        prev_op = ops[k - 1]
        cur_op = ops[k]
        next_op = ops[k + 1]
        if (
            prev_op.op in ("unchanged", "modified")
            and cur_op.op in ("unchanged", "modified")
            and next_op.op in ("unchanged", "modified")
            and prev_op.op == next_op.op
            and cur_op.op != prev_op.op
        ):
            assert prev_op.old_idx is not None and cur_op.old_idx is not None and next_op.old_idx is not None
            assert prev_op.new_idx is not None and cur_op.new_idx is not None and next_op.new_idx is not None
            if (
                cur_op.old_idx == prev_op.old_idx + 1
                and next_op.old_idx == cur_op.old_idx + 1
                and cur_op.new_idx == prev_op.new_idx + 1
                and next_op.new_idx == cur_op.new_idx + 1
            ):
                t_old = old_starts[cur_op.old_idx]
                t_new = new_starts[cur_op.new_idx]
                if not _has_boundary_near(old_boundaries, t_old, tol) and not _has_boundary_near(
                    new_boundaries, t_new, tol
                ):
                    cur_op.op = prev_op.op


def _consolidate_segments(
    segments: list[AlignedSegment],
    old_timeline: VideoTimeline,
    new_timeline: VideoTimeline,
    config: AlignmentConfig,
) -> list[AlignedSegment]:
    """Consolidate intra-shot modified fragments and in-place shot replacements."""
    if not segments:
        return []

    tol = config.boundary_snap_tolerance
    old_bounds = old_timeline.shot_boundaries
    new_bounds = new_timeline.shot_boundaries

    # Pass 0: Split deleted/inserted runs at internal shot boundaries so intra-shot trims
    # never bleed across a cut boundary into an adjacent deleted/inserted shot.
    split_segs: list[AlignedSegment] = []
    for seg in segments:
        if seg.kind == "deleted":
            spans = _split_span_by_boundaries(old_bounds, seg.old_start, seg.old_end, tol)
            for s0, s1 in spans:
                split_segs.append(
                    AlignedSegment(
                        kind="deleted",
                        old_start=s0,
                        old_end=s1,
                        new_start=seg.new_start,
                        new_end=seg.new_end,
                    )
                )
        elif seg.kind == "inserted":
            spans = _split_span_by_boundaries(new_bounds, seg.new_start, seg.new_end, tol)
            for s0, s1 in spans:
                split_segs.append(
                    AlignedSegment(
                        kind="inserted",
                        old_start=seg.old_start,
                        old_end=seg.old_end,
                        new_start=s0,
                        new_end=s1,
                    )
                )
        else:
            split_segs.append(seg)

    # Pass 1: Iteratively absorb intra-shot duration trim/extension fragments attached to a
    # modified shot (stopping strictly at detected shot boundaries).
    merged = split_segs
    changed = True
    while changed:
        changed = False
        next_pass: list[AlignedSegment] = []
        for seg in merged:
            if not next_pass:
                next_pass.append(seg)
                continue
            prev = next_pass[-1]
            if prev.kind == "modified" and seg.kind == "deleted" and not _has_boundary_near(old_bounds, prev.old_end, tol):
                next_pass[-1] = AlignedSegment(
                    kind="modified",
                    old_start=prev.old_start,
                    old_end=seg.old_end,
                    new_start=prev.new_start,
                    new_end=prev.new_end,
                    delta_t=prev.new_start - prev.old_start,
                    similarity=prev.similarity,
                )
                changed = True
                continue
            if prev.kind == "modified" and seg.kind == "inserted" and not _has_boundary_near(new_bounds, prev.new_end, tol):
                next_pass[-1] = AlignedSegment(
                    kind="modified",
                    old_start=prev.old_start,
                    old_end=prev.old_end,
                    new_start=prev.new_start,
                    new_end=seg.new_end,
                    delta_t=prev.new_start - prev.old_start,
                    similarity=prev.similarity,
                )
                changed = True
                continue
            if prev.kind == "deleted" and seg.kind == "modified" and not _has_boundary_near(old_bounds, prev.old_end, tol):
                next_pass[-1] = AlignedSegment(
                    kind="modified",
                    old_start=prev.old_start,
                    old_end=seg.old_end,
                    new_start=seg.new_start,
                    new_end=seg.new_end,
                    delta_t=seg.new_start - prev.old_start,
                    similarity=seg.similarity,
                )
                changed = True
                continue
            if prev.kind == "inserted" and seg.kind == "modified" and not _has_boundary_near(new_bounds, prev.new_end, tol):
                next_pass[-1] = AlignedSegment(
                    kind="modified",
                    old_start=seg.old_start,
                    old_end=seg.old_end,
                    new_start=prev.new_start,
                    new_end=seg.new_end,
                    delta_t=prev.new_start - seg.old_start,
                    similarity=seg.similarity,
                )
                changed = True
                continue
            next_pass.append(seg)
        merged = next_pass

    # Re-group contiguous unabsorbed deleted/inserted sub-spans before Pass 2 slot matching
    regrouped: list[AlignedSegment] = []
    for seg in merged:
        if regrouped and regrouped[-1].kind == seg.kind == "deleted" and abs(regrouped[-1].old_end - seg.old_start) <= 1e-5:
            prev = regrouped[-1]
            regrouped[-1] = AlignedSegment(
                kind="deleted",
                old_start=prev.old_start,
                old_end=seg.old_end,
                new_start=prev.new_start,
                new_end=prev.new_end,
            )
        elif regrouped and regrouped[-1].kind == seg.kind == "inserted" and abs(regrouped[-1].new_end - seg.new_start) <= 1e-5:
            prev = regrouped[-1]
            regrouped[-1] = AlignedSegment(
                kind="inserted",
                old_start=prev.old_start,
                old_end=prev.old_end,
                new_start=prev.new_start,
                new_end=seg.new_end,
            )
        else:
            regrouped.append(seg)
    merged = regrouped

    # Pass 2: Resolve in-place shot replacements (adjacent deleted + inserted at same timeline juncture)
    has_anchor = any(seg.kind in ("unchanged", "modified") for seg in merged)
    if config.merge_inplace_replacements and has_anchor:
        consolidated: list[AlignedSegment] = []
        idx = 0
        while idx < len(merged):
            cur = merged[idx]
            if idx + 1 < len(merged):
                nxt = merged[idx + 1]
                pair_kinds = {cur.kind, nxt.kind}
                if pair_kinds == {"deleted", "inserted"}:
                    del_seg = cur if cur.kind == "deleted" else nxt
                    ins_seg = nxt if nxt.kind == "inserted" else cur
                    if del_seg.old_duration > 1e-6 and ins_seg.new_duration > 1e-6:
                        resolved_slot = _align_unanchored_shot_slot(
                            del_seg, ins_seg, old_timeline, new_timeline, config
                        )
                        if resolved_slot is not None:
                            consolidated.extend(resolved_slot)
                            idx += 2
                            continue
            consolidated.append(cur)
            idx += 1
        merged = consolidated

    # Pass 3: Merge adjacent segments of identical kind when contiguous
    final_segments: list[AlignedSegment] = []
    for seg in merged:
        if not final_segments:
            final_segments.append(seg)
            continue
        prev = final_segments[-1]
        if prev.kind == seg.kind:
            if seg.kind == "unchanged":
                prev_dt = prev.delta_t if prev.delta_t is not None else 0.0
                cur_dt = seg.delta_t if seg.delta_t is not None else 0.0
                if (
                    abs(prev.old_end - seg.old_start) <= 1e-5
                    and abs(prev.new_end - seg.new_start) <= 1e-5
                    and abs(prev_dt - cur_dt) <= 1e-4
                ):
                    w1 = prev.old_duration
                    w2 = seg.old_duration
                    sim = (
                        ((prev.similarity or 0.0) * w1 + (seg.similarity or 0.0) * w2) / max(1e-9, w1 + w2)
                    )
                    final_segments[-1] = AlignedSegment(
                        kind="unchanged",
                        old_start=prev.old_start,
                        old_end=seg.old_end,
                        new_start=prev.new_start,
                        new_end=seg.new_end,
                        delta_t=prev.new_start - prev.old_start,
                        similarity=sim,
                    )
                    continue
            elif seg.kind == "modified":
                if abs(prev.old_end - seg.old_start) <= 1e-5 and abs(prev.new_end - seg.new_start) <= 1e-5:
                    w1 = prev.old_duration + prev.new_duration
                    w2 = seg.old_duration + seg.new_duration
                    sim = (
                        ((prev.similarity or 0.0) * w1 + (seg.similarity or 0.0) * w2) / max(1e-9, w1 + w2)
                    )
                    final_segments[-1] = AlignedSegment(
                        kind="modified",
                        old_start=prev.old_start,
                        old_end=seg.old_end,
                        new_start=prev.new_start,
                        new_end=seg.new_end,
                        delta_t=prev.new_start - prev.old_start,
                        similarity=sim,
                    )
                    continue
            elif seg.kind == "deleted" and abs(prev.old_end - seg.old_start) <= 1e-5:
                final_segments[-1] = AlignedSegment(
                    kind="deleted",
                    old_start=prev.old_start,
                    old_end=seg.old_end,
                    new_start=prev.new_start,
                    new_end=prev.new_end,
                    delta_t=None,
                    similarity=None,
                )
                continue
            elif seg.kind == "inserted" and abs(prev.new_end - seg.new_start) <= 1e-5:
                final_segments[-1] = AlignedSegment(
                    kind="inserted",
                    old_start=prev.old_start,
                    old_end=prev.old_end,
                    new_start=prev.new_start,
                    new_end=seg.new_end,
                    delta_t=None,
                    similarity=None,
                )
                continue
        final_segments.append(seg)

    return final_segments


def align_timelines(
    old_timeline: VideoTimeline,
    new_timeline: VideoTimeline,
    config: AlignmentConfig | None = None,
) -> AlignmentResult:
    """Align `old_timeline` -> `new_timeline` via monotonic affine-gap dynamic programming."""
    cfg = config or AlignmentConfig()
    old_frames = old_timeline.frames
    new_frames = new_timeline.frames
    n = len(old_frames)
    m = len(new_frames)
    old_dur = float(old_timeline.duration)
    new_dur = float(new_timeline.duration)

    if n == 0 and m == 0:
        return AlignmentResult(old_duration=old_dur, new_duration=new_dur, score=0.0, segments=[])
    if n == 0:
        return AlignmentResult(
            old_duration=0.0,
            new_duration=new_dur,
            score=-cfg.gap_open_penalty,
            segments=[
                AlignedSegment(
                    kind="inserted",
                    old_start=0.0,
                    old_end=0.0,
                    new_start=0.0,
                    new_end=new_dur,
                )
            ],
        )
    if m == 0:
        return AlignmentResult(
            old_duration=old_dur,
            new_duration=0.0,
            score=-cfg.gap_open_penalty,
            segments=[
                AlignedSegment(
                    kind="deleted",
                    old_start=0.0,
                    old_end=old_dur,
                    new_start=0.0,
                    new_end=0.0,
                )
            ],
        )

    old_starts, old_ends = _frame_intervals(old_frames, old_timeline.sample_fps, old_dur)
    new_starts, new_ends = _frame_intervals(new_frames, new_timeline.sample_fps, new_dur)

    use_fast_hsv = all(f._hsv_bits is not None for f in old_frames) and all(
        f._hsv_bits is not None for f in new_frames
    )
    old_dhashes = [f.dhash for f in old_frames]
    new_dhashes = [f.dhash for f in new_frames]
    old_hsv_bits = [f._hsv_bits or 0 for f in old_frames] if use_fast_hsv else []
    new_hsv_bits = [f._hsv_bits or 0 for f in new_frames] if use_fast_hsv else []
    old_hists = [f.hsv_histogram for f in old_frames]
    new_hists = [f.hsv_histogram for f in new_frames]

    neg_inf = -1e18
    gap_open = cfg.gap_open_penalty
    mismatch = -abs(cfg.mismatch_penalty)
    cont_bonus = cfg.continuity_bonus
    w_dhash = cfg.dhash_weight
    w_hsv = cfg.hsv_weight
    unch_thr = cfg.unchanged_threshold
    unch_comp = cfg.unchanged_component_min
    mod_thr = cfg.modified_threshold
    mod_dhash = cfg.modified_dhash_min
    mod_hsv = cfg.modified_hsv_min
    inv_64 = 1.0 / 64.0
    inv_l1 = 1.0 / THERMOMETER_MAX_L1

    m_row = [neg_inf] * (m + 1)
    d_row = [neg_inf] * (m + 1)
    i_row = [neg_inf] * (m + 1)
    m_row[0] = 0.0
    for j in range(1, m + 1):
        i_row[j] = -gap_open

    # Pack predecessor states into 1 byte: bits 0..1 -> M_prev, bits 2..3 -> D_prev, bits 4..5 -> I_prev
    traceback = [bytearray(m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        i_prev = _STATE_I if j > 1 else _STATE_M
        traceback[0][j] = i_prev << 4

    for i in range(1, n + 1):
        da = old_dhashes[i - 1]
        ha_bits = old_hsv_bits[i - 1] if use_fast_hsv else 0
        ha_hist = old_hists[i - 1]
        tb_row = traceback[i]
        tie_bias = 1e-7 * i

        prev_m_diag = m_row[0]
        prev_d_diag = d_row[0]
        prev_i_diag = i_row[0]

        m_row[0] = neg_inf
        d_row[0] = -gap_open
        i_row[0] = neg_inf
        d_prev0 = _STATE_D if i > 1 else _STATE_M
        tb_row[0] = d_prev0 << 2

        for j in range(1, m + 1):
            d_sim = 1.0 - ((da ^ new_dhashes[j - 1]).bit_count() * inv_64)
            if use_fast_hsv:
                h_sim = 1.0 - ((ha_bits ^ new_hsv_bits[j - 1]).bit_count() * inv_l1)
            else:
                h_sim = hsv_similarity(ha_hist, new_hists[j - 1])
            comb = w_dhash * d_sim + w_hsv * h_sim

            if comb >= unch_thr and d_sim >= unch_comp and h_sim >= unch_comp:
                sigma = comb - 0.50
            elif comb >= mod_thr and (d_sim >= mod_dhash or h_sim >= mod_hsv):
                sigma = 0.5 * (comb - 0.55)
            else:
                sigma = mismatch

            # M(i, j) from (i - 1, j - 1)
            best_diag = prev_m_diag + cont_bonus
            m_src = _STATE_M
            if prev_d_diag > best_diag:
                best_diag = prev_d_diag
                m_src = _STATE_D
            if prev_i_diag > best_diag:
                best_diag = prev_i_diag
                m_src = _STATE_I

            # Save top cell (i - 1, j) before overwriting row[j]
            up_m = m_row[j]
            up_d = d_row[j]
            up_i = i_row[j]
            prev_m_diag = up_m
            prev_d_diag = up_d
            prev_i_diag = up_i

            # D(i, j) from (i - 1, j)
            if up_m >= up_i:
                open_d = up_m - gap_open + tie_bias
                d_open_src = _STATE_M
            else:
                open_d = up_i - gap_open + tie_bias
                d_open_src = _STATE_I
            if up_d >= open_d:
                new_d = up_d
                d_src = _STATE_D
            else:
                new_d = open_d
                d_src = d_open_src

            # I(i, j) from (i, j - 1)
            left_m = m_row[j - 1]
            left_d = d_row[j - 1]
            left_i = i_row[j - 1]
            if left_m >= left_d:
                open_i = left_m - gap_open
                i_open_src = _STATE_M
            else:
                open_i = left_d - gap_open
                i_open_src = _STATE_D
            if left_i >= open_i:
                new_i = left_i
                i_src = _STATE_I
            else:
                new_i = open_i
                i_src = i_open_src

            m_row[j] = best_diag + sigma
            d_row[j] = new_d
            i_row[j] = new_i
            tb_row[j] = m_src | (d_src << 2) | (i_src << 4)

    # Select terminal state at (n, m)
    best_score = m_row[m]
    state = _STATE_M
    if d_row[m] > best_score:
        best_score = d_row[m]
        state = _STATE_D
    if i_row[m] > best_score:
        best_score = i_row[m]
        state = _STATE_I

    # Traceback from (n, m) -> (0, 0)
    raw_ops: list[_RawOp] = []
    ci, cj = n, m
    while ci > 0 or cj > 0:
        code = traceback[ci][cj]
        if state == _STATE_M:
            prev_state = code & 0x03
            oi = ci - 1
            nj = cj - 1
            comb, d_sim, h_sim = frame_components_similarity(
                old_frames[oi],
                new_frames[nj],
                dhash_weight=w_dhash,
                hsv_weight=w_hsv,
            )
            label: Literal["unchanged", "modified"] = (
                "unchanged" if _is_unchanged_pair(comb, d_sim, h_sim, cfg) else "modified"
            )
            raw_ops.append(_RawOp(op=label, old_idx=oi, new_idx=nj, sim=comb))
            ci -= 1
            cj -= 1
            state = prev_state
        elif state == _STATE_D:
            prev_state = (code >> 2) & 0x03
            raw_ops.append(_RawOp(op="deleted", old_idx=ci - 1, new_idx=None, sim=None))
            ci -= 1
            state = prev_state
        else:
            prev_state = (code >> 4) & 0x03
            raw_ops.append(_RawOp(op="inserted", old_idx=None, new_idx=cj - 1, sim=None))
            cj -= 1
            state = prev_state

    raw_ops.reverse()
    _smooth_pair_labels(
        raw_ops,
        old_timeline.shot_boundaries,
        new_timeline.shot_boundaries,
        old_starts,
        new_starts,
        cfg.boundary_snap_tolerance,
    )

    # Convert raw frame operations into contiguous AlignedSegments
    raw_segments: list[AlignedSegment] = []
    cur_old_time = 0.0
    cur_new_time = 0.0

    idx = 0
    total_ops = len(raw_ops)
    while idx < total_ops:
        first = raw_ops[idx]
        kind = first.op
        end_idx = idx + 1

        if kind in ("unchanged", "modified"):
            while end_idx < total_ops:
                cand = raw_ops[end_idx]
                prev_cand = raw_ops[end_idx - 1]
                if (
                    cand.op == kind
                    and cand.old_idx == (prev_cand.old_idx or 0) + 1
                    and cand.new_idx == (prev_cand.new_idx or 0) + 1
                ):
                    end_idx += 1
                else:
                    break
            first_old = first.old_idx if first.old_idx is not None else 0
            last_old = raw_ops[end_idx - 1].old_idx
            assert last_old is not None
            first_new = first.new_idx if first.new_idx is not None else 0
            last_new = raw_ops[end_idx - 1].new_idx
            assert last_new is not None

            o_start = old_starts[first_old]
            o_end = old_ends[last_old]
            n_start = new_starts[first_new]
            n_end = new_ends[last_new]
            sims = [op.sim for op in raw_ops[idx:end_idx] if op.sim is not None]
            mean_sim = sum(sims) / len(sims) if sims else 0.0

            raw_segments.append(
                AlignedSegment(
                    kind=kind,
                    old_start=o_start,
                    old_end=o_end,
                    new_start=n_start,
                    new_end=n_end,
                    delta_t=n_start - o_start,
                    similarity=mean_sim,
                )
            )
            cur_old_time = o_end
            cur_new_time = n_end

        elif kind == "deleted":
            while end_idx < total_ops and raw_ops[end_idx].op == "deleted":
                end_idx += 1
            first_old = first.old_idx if first.old_idx is not None else 0
            last_old = raw_ops[end_idx - 1].old_idx
            assert last_old is not None
            o_start = old_starts[first_old]
            o_end = old_ends[last_old]
            raw_segments.append(
                AlignedSegment(
                    kind="deleted",
                    old_start=o_start,
                    old_end=o_end,
                    new_start=cur_new_time,
                    new_end=cur_new_time,
                    delta_t=None,
                    similarity=None,
                )
            )
            cur_old_time = o_end

        else:  # inserted
            while end_idx < total_ops and raw_ops[end_idx].op == "inserted":
                end_idx += 1
            first_new = first.new_idx if first.new_idx is not None else 0
            last_new = raw_ops[end_idx - 1].new_idx
            assert last_new is not None
            n_start = new_starts[first_new]
            n_end = new_ends[last_new]
            raw_segments.append(
                AlignedSegment(
                    kind="inserted",
                    old_start=cur_old_time,
                    old_end=cur_old_time,
                    new_start=n_start,
                    new_end=n_end,
                    delta_t=None,
                    similarity=None,
                )
            )
            cur_new_time = n_end

        idx = end_idx

    consolidated = _consolidate_segments(raw_segments, old_timeline, new_timeline, cfg)

    return AlignmentResult(
        old_duration=old_dur,
        new_duration=new_dur,
        score=float(best_score),
        segments=consolidated,
    )
