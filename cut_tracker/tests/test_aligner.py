"""Unit tests for monotonic DP timeline alignment (`cut_tracker.aligner`)."""

from __future__ import annotations

import unittest

from PIL import Image, ImageDraw

from cut_tracker.aligner import AlignmentResult, align_timelines
from cut_tracker.timeline import (
    FrameFingerprint,
    VideoMetadata,
    VideoTimeline,
    compute_dhash,
    compute_spatial_hsv_histogram,
    detect_shots,
)


def _render_shot_frames(
    shot_id: str,
    num_frames: int,
    variant: str = "base",
) -> list[Image.Image]:
    """Generate deterministic distinct visual shots with subtle intra-shot motion."""
    palettes: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
        "A": ((22, 34, 92), (235, 195, 110), (90, 140, 220)),
        "B": ((140, 28, 42), (245, 225, 210), (60, 15, 20)),
        "C": ((22, 118, 72), (230, 240, 180), (14, 58, 36)),
        "D": ((78, 42, 122), (240, 160, 210), (190, 210, 250)),
        "E": ((185, 125, 32), (30, 35, 50), (245, 230, 175)),
        "X": ((15, 145, 175), (250, 110, 75), (240, 245, 250)),
    }
    bg, fg, accent = palettes[shot_id]
    images: list[Image.Image] = []
    for k in range(num_frames):
        img = Image.new("RGB", (64, 64), bg)
        draw = ImageDraw.Draw(img)
        drift = k % 3
        if shot_id in ("A", "D"):
            draw.rectangle((10 + drift, 10, 42 + drift, 52), fill=fg)
            draw.ellipse((28, 16 + drift, 56, 44 + drift), fill=accent)
        elif shot_id in ("B", "E"):
            draw.polygon([(32, 6 + drift), (8, 56), (56, 56)], fill=fg)
            draw.rectangle((18, 34, 46, 50), fill=accent)
        else:
            for y in range(6, 58, 12):
                draw.rectangle((6 + drift, y, 54 + drift, y + 6), fill=fg)
            draw.ellipse((16, 16, 48, 48), outline=accent, width=4)

        if variant == "regrade":
            # Re-rendered lighting / VFX overlay keeping spatial structure (dHash high, HSV changed)
            tint = Image.new("RGB", (64, 64), (240, 30, 200))
            img = Image.blend(img, tint, 0.42)
        elif variant == "closeup":
            # Re-framed close-up keeping color palette (HSV high, dHash changed)
            img = img.crop((12, 10, 50, 48)).resize((64, 64), Image.Resampling.BILINEAR)
            ImageDraw.Draw(img).rectangle((2, 50, 62, 60), fill=accent)
        elif variant == "rerender_full":
            # Completely re-generated visual shot replacing the slot
            img = Image.new("RGB", (64, 64), (210, 195, 45))
            d2 = ImageDraw.Draw(img)
            d2.ellipse((6 + drift, 8, 58, 56), fill=(40, 25, 95))
            d2.line([(0, 63), (63, 0)], fill=(250, 250, 250), width=5)

        images.append(img)
    return images


def _build_synthetic_timeline(
    spec: list[tuple[str, int, str]],
    sample_fps: float = 5.0,
    name: str = "synthetic.mp4",
) -> VideoTimeline:
    frames: list[FrameFingerprint] = []
    idx = 0
    for shot_id, count, variant in spec:
        for img in _render_shot_frames(shot_id, count, variant=variant):
            frames.append(
                FrameFingerprint(
                    index=idx,
                    timestamp=round(idx / sample_fps, 6),
                    dhash=compute_dhash(img),
                    hsv_histogram=compute_spatial_hsv_histogram(img),
                )
            )
            idx += 1
    duration = len(frames) / sample_fps
    boundaries, shots = detect_shots(frames, sample_fps=sample_fps, duration=duration)
    meta = VideoMetadata(path=name, duration=duration, width=720, height=1280, fps=25.0)
    return VideoTimeline(
        metadata=meta,
        sample_fps=sample_fps,
        frames=frames,
        shot_boundaries=boundaries,
        shots=shots,
    )


class TestTimelineAligner(unittest.TestCase):
    def _assert_partition_invariants(self, res: AlignmentResult) -> None:
        old_cursor = 0.0
        new_cursor = 0.0
        for seg in res.segments:
            self.assertAlmostEqual(seg.old_start, old_cursor, places=4)
            self.assertAlmostEqual(seg.new_start, new_cursor, places=4)
            self.assertGreaterEqual(seg.old_end, seg.old_start)
            self.assertGreaterEqual(seg.new_end, seg.new_start)
            if seg.kind == "deleted":
                self.assertGreater(seg.old_duration, 0.0)
                self.assertAlmostEqual(seg.new_duration, 0.0, places=5)
                self.assertIsNone(seg.delta_t)
            elif seg.kind == "inserted":
                self.assertAlmostEqual(seg.old_duration, 0.0, places=5)
                self.assertGreater(seg.new_duration, 0.0)
                self.assertIsNone(seg.delta_t)
            else:
                self.assertGreater(seg.old_duration, 0.0)
                self.assertGreater(seg.new_duration, 0.0)
                self.assertIsNotNone(seg.delta_t)
            old_cursor = seg.old_end
            new_cursor = seg.new_end

        self.assertAlmostEqual(old_cursor, res.old_duration, places=4)
        self.assertAlmostEqual(new_cursor, res.new_duration, places=4)

    def test_identical_cuts_produce_single_unchanged_segment(self) -> None:
        old_tl = _build_synthetic_timeline([("A", 10, "base"), ("B", 10, "base"), ("C", 10, "base")])
        new_tl = _build_synthetic_timeline([("A", 10, "base"), ("B", 10, "base"), ("C", 10, "base")])
        res = align_timelines(old_tl, new_tl)

        self._assert_partition_invariants(res)
        self.assertEqual(len(res.segments), 1)
        self.assertEqual(res.segments[0].kind, "unchanged")
        self.assertAlmostEqual(res.segments[0].delta_t or 0.0, 0.0, places=4)
        self.assertGreater(res.segments[0].similarity or 0.0, 0.98)

    def test_deleted_middle_shot_shifts_downstream_negative(self) -> None:
        # Shot B (2.4s = 12 frames @ 5fps) removed between A (2.0s) and C (2.0s)
        old_tl = _build_synthetic_timeline([("A", 10, "base"), ("B", 12, "base"), ("C", 10, "base")])
        new_tl = _build_synthetic_timeline([("A", 10, "base"), ("C", 10, "base")])
        res = align_timelines(old_tl, new_tl)

        self._assert_partition_invariants(res)
        self.assertEqual([s.kind for s in res.segments], ["unchanged", "deleted", "unchanged"])
        self.assertAlmostEqual(res.segments[0].delta_t or 0.0, 0.0, places=4)
        self.assertAlmostEqual(res.segments[1].old_start, 2.0, places=4)
        self.assertAlmostEqual(res.segments[1].old_end, 4.4, places=4)
        self.assertAlmostEqual(res.segments[2].delta_t or 0.0, -2.4, places=4)
        self.assertAlmostEqual(res.project_time(5.0) or 0.0, 2.6, places=4)
        self.assertIsNone(res.project_time(3.0))

    def test_head_and_tail_trims(self) -> None:
        old_tl = _build_synthetic_timeline([("A", 10, "base"), ("B", 10, "base"), ("C", 10, "base")])
        new_tl = _build_synthetic_timeline([("B", 10, "base")])
        res = align_timelines(old_tl, new_tl)

        self._assert_partition_invariants(res)
        self.assertEqual([s.kind for s in res.segments], ["deleted", "unchanged", "deleted"])
        self.assertAlmostEqual(res.segments[1].old_start, 2.0, places=4)
        self.assertAlmostEqual(res.segments[1].old_end, 4.0, places=4)
        self.assertAlmostEqual(res.segments[1].new_start, 0.0, places=4)
        self.assertAlmostEqual(res.segments[1].delta_t or 0.0, -2.0, places=4)

    def test_inserted_shot_shifts_downstream_positive(self) -> None:
        # Shot X (1.6s = 8 frames @ 5fps) inserted between A (2.0s) and C (2.0s)
        old_tl = _build_synthetic_timeline([("A", 10, "base"), ("C", 10, "base")])
        new_tl = _build_synthetic_timeline([("A", 10, "base"), ("X", 8, "base"), ("C", 10, "base")])
        res = align_timelines(old_tl, new_tl)

        self._assert_partition_invariants(res)
        self.assertEqual([s.kind for s in res.segments], ["unchanged", "inserted", "unchanged"])
        self.assertAlmostEqual(res.segments[1].new_start, 2.0, places=4)
        self.assertAlmostEqual(res.segments[1].new_end, 3.6, places=4)
        self.assertAlmostEqual(res.segments[2].delta_t or 0.0, +1.6, places=4)
        self.assertAlmostEqual(res.project_time(3.0) or 0.0, 4.6, places=4)

    def test_modified_shot_regrade_and_closeup_and_full_rerender(self) -> None:
        for variant, new_len in [("regrade", 10), ("closeup", 12), ("rerender_full", 10)]:
            with self.subTest(variant=variant, new_len=new_len):
                old_tl = _build_synthetic_timeline([("A", 10, "base"), ("B", 10, "base"), ("C", 10, "base")])
                new_tl = _build_synthetic_timeline([("A", 10, "base"), ("B", new_len, variant), ("C", 10, "base")])
                res = align_timelines(old_tl, new_tl)

                self._assert_partition_invariants(res)
                self.assertEqual([s.kind for s in res.segments], ["unchanged", "modified", "unchanged"])
                self.assertAlmostEqual(res.segments[1].old_start, 2.0, places=4)
                self.assertAlmostEqual(res.segments[1].old_end, 4.0, places=4)
                self.assertAlmostEqual(res.segments[1].new_start, 2.0, places=4)
                self.assertAlmostEqual(res.segments[1].new_end, 2.0 + new_len / 5.0, places=4)
                expected_shift = (new_len - 10) / 5.0
                self.assertAlmostEqual(res.segments[2].delta_t or 0.0, expected_shift, places=4)

    def test_combined_delete_modify_insert_pipeline(self) -> None:
        # v1: A(2s), B(2s, deleted), C(2s), D(2s, modified -> 2s), E(2s) => 10.0s
        # v2: A(2s), C(2s, dt=-2s), D'(2s, modified), X(1.6s, inserted), E(2s, dt=-0.4s) => 9.6s
        old_tl = _build_synthetic_timeline(
            [("A", 10, "base"), ("B", 10, "base"), ("C", 10, "base"), ("D", 10, "base"), ("E", 10, "base")]
        )
        new_tl = _build_synthetic_timeline(
            [("A", 10, "base"), ("C", 10, "base"), ("D", 10, "regrade"), ("X", 8, "base"), ("E", 10, "base")]
        )
        res = align_timelines(old_tl, new_tl)

        self._assert_partition_invariants(res)
        self.assertEqual(
            [s.kind for s in res.segments],
            ["unchanged", "deleted", "unchanged", "modified", "inserted", "unchanged"],
        )
        self.assertAlmostEqual(res.segments[0].delta_t or 0.0, 0.0, places=4)
        self.assertAlmostEqual(res.segments[2].delta_t or 0.0, -2.0, places=4)
        self.assertAlmostEqual(res.segments[5].delta_t or 0.0, -0.4, places=4)

    def test_partial_shot_tail_trim_preserves_head_and_deletes_tail(self) -> None:
        # Shot B trimmed from 4.0s (20 frames) down to 2.4s (12 frames)
        old_tl = _build_synthetic_timeline([("A", 10, "base"), ("B", 20, "base"), ("C", 10, "base")])
        new_tl = _build_synthetic_timeline([("A", 10, "base"), ("B", 12, "base"), ("C", 10, "base")])
        res = align_timelines(old_tl, new_tl)

        self._assert_partition_invariants(res)
        self.assertEqual([s.kind for s in res.segments], ["unchanged", "deleted", "unchanged"])
        self.assertAlmostEqual(res.segments[0].old_end, 4.4, places=4)
        self.assertAlmostEqual(res.segments[1].old_start, 4.4, places=4)
        self.assertAlmostEqual(res.segments[1].old_end, 6.0, places=4)
        self.assertAlmostEqual(res.segments[2].delta_t or 0.0, -1.6, places=4)


if __name__ == "__main__":
    unittest.main()
