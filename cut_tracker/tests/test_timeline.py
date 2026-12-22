"""Unit tests for `cut_tracker.timeline` perceptual hashing and shot detection."""

from __future__ import annotations

from unittest import mock
import unittest

from PIL import Image, ImageDraw

from cut_tracker.timeline import (
    FrameFingerprint,
    compute_dhash,
    compute_spatial_hsv_histogram,
    detect_shots,
    dhash_similarity,
    discover_video_metadata,
    extract_timeline,
    format_timecode,
    frame_similarity,
    hsv_similarity,
    parse_timecode,
)


def _make_patterned_image(
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
    rect: tuple[int, int, int, int],
    stripe_step: int = 0,
) -> Image.Image:
    img = Image.new("RGB", (64, 64), bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle(rect, fill=fg_rgb)
    if stripe_step > 0:
        for x in range(0, 64, stripe_step):
            draw.line([(x, 0), (x, 63)], fill=fg_rgb, width=2)
    return img


class TestTimecodes(unittest.TestCase):
    def test_format_timecode_matches_strategist_conventions(self) -> None:
        self.assertEqual(format_timecode(0.0), "0:00.0")
        self.assertEqual(format_timecode(5.58), "0:05.6")
        self.assertEqual(format_timecode(16.32), "0:16.3")
        self.assertEqual(format_timecode(59.96), "1:00.0")
        self.assertEqual(format_timecode(67.07), "1:07.1")
        self.assertEqual(format_timecode(135.64), "2:15.6")

    def test_parse_timecode_variants(self) -> None:
        self.assertAlmostEqual(parse_timecode(12.5), 12.5)
        self.assertAlmostEqual(parse_timecode("0:16.3"), 16.3)
        self.assertAlmostEqual(parse_timecode("2:15.6"), 135.6)
        self.assertAlmostEqual(parse_timecode("00:01:07.1"), 67.1)


class TestPerceptualFingerprints(unittest.TestCase):
    def test_spatial_hsv_histogram_normalized_and_spatially_sensitive(self) -> None:
        # Top-red / bottom-dark-slate vs top-dark-slate / bottom-red have identical global
        # pixel histograms, so a global histogram has similarity 1.0, whereas spatial HSV
        # strongly separates them!
        top_bright = Image.new("RGB", (64, 64), (18, 24, 48))
        ImageDraw.Draw(top_bright).rectangle((0, 0, 63, 31), fill=(225, 35, 30))

        bottom_bright = Image.new("RGB", (64, 64), (18, 24, 48))
        ImageDraw.Draw(bottom_bright).rectangle((0, 32, 63, 63), fill=(225, 35, 30))

        h1 = compute_spatial_hsv_histogram(top_bright)
        h2 = compute_spatial_hsv_histogram(bottom_bright)

        self.assertAlmostEqual(sum(h1), 1.0, places=6)
        self.assertAlmostEqual(sum(h2), 1.0, places=6)
        self.assertEqual(hsv_similarity(h1, h1), 1.0)
        self.assertLess(hsv_similarity(h1, h2), 0.50)

    def test_dhash_and_combined_frame_similarity(self) -> None:
        im_a = _make_patterned_image((25, 30, 40), (230, 190, 120), (14, 10, 46, 52), stripe_step=12)
        im_a_slight = _make_patterned_image((27, 31, 42), (228, 188, 118), (14, 10, 46, 52), stripe_step=12)
        im_b = _make_patterned_image((210, 220, 240), (20, 110, 50), (4, 36, 60, 62))

        f_a = FrameFingerprint(0, 0.0, compute_dhash(im_a), compute_spatial_hsv_histogram(im_a))
        f_a2 = FrameFingerprint(1, 0.2, compute_dhash(im_a_slight), compute_spatial_hsv_histogram(im_a_slight))
        f_b = FrameFingerprint(2, 0.4, compute_dhash(im_b), compute_spatial_hsv_histogram(im_b))

        self.assertGreater(dhash_similarity(f_a.dhash, f_a2.dhash), 0.95)
        self.assertGreater(frame_similarity(f_a, f_a2), 0.95)
        self.assertLess(frame_similarity(f_a, f_b), 0.55)

        # Verify fast thermometer HSV similarity matches exact L1 within quantization tolerance
        exact_hsv = hsv_similarity(f_a.hsv_histogram, f_b.hsv_histogram)
        exact_comb = 0.55 * dhash_similarity(f_a.dhash, f_b.dhash) + 0.45 * exact_hsv
        self.assertAlmostEqual(frame_similarity(f_a, f_b), exact_comb, delta=0.015)


class TestShotDetection(unittest.TestCase):
    def test_detects_sharp_cuts_and_ignores_smooth_pan(self) -> None:
        sample_fps = 5.0
        frames: list[FrameFingerprint] = []

        # Shot 0: 0.0s - 2.0s (10 frames) smooth horizontal motion of bright box on dark blue
        for i in range(10):
            x0 = 6 + i * 2
            im = _make_patterned_image((15, 25, 80), (240, 200, 90), (x0, 14, x0 + 22, 48))
            frames.append(FrameFingerprint(i, i / sample_fps, compute_dhash(im), compute_spatial_hsv_histogram(im)))

        # Shot 1: 2.0s - 3.6s (8 frames) bright crimson vertical stripes
        for i in range(10, 18):
            im = _make_patterned_image((200, 25, 35), (250, 240, 220), (4, 4, 28, 60), stripe_step=8)
            frames.append(FrameFingerprint(i, i / sample_fps, compute_dhash(im), compute_spatial_hsv_histogram(im)))

        # Shot 2: 3.6s - 6.0s (12 frames) emerald forest scene
        for i in range(18, 30):
            im = _make_patterned_image((20, 150, 65), (25, 35, 30), (24, 22, 58, 58))
            frames.append(FrameFingerprint(i, i / sample_fps, compute_dhash(im), compute_spatial_hsv_histogram(im)))

        boundaries, shots = detect_shots(frames, sample_fps=sample_fps, duration=6.0)
        self.assertEqual(len(boundaries), 2)
        self.assertAlmostEqual(boundaries[0], 2.0, places=3)
        self.assertAlmostEqual(boundaries[1], 3.6, places=3)
        self.assertEqual(len(shots), 3)
        self.assertAlmostEqual(shots[0].start_time, 0.0)
        self.assertAlmostEqual(shots[0].end_time, 2.0)
        self.assertAlmostEqual(shots[1].start_time, 2.0)
        self.assertAlmostEqual(shots[1].end_time, 3.6)
        self.assertAlmostEqual(shots[2].start_time, 3.6)
        self.assertAlmostEqual(shots[2].end_time, 6.0)


class TestFFmpegFallbackBackend(unittest.TestCase):
    def test_ffprobe_and_ffmpeg_fallback_pipeline(self) -> None:
        import json
        import os
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            fake_mp4 = os.path.join(tmp, "fake.mp4")
            with open(fake_mp4, "wb") as fh:
                fh.write(b"fake-mp4")

            ffprobe_json = json.dumps(
                {
                    "streams": [
                        {
                            "width": 720,
                            "height": 1280,
                            "r_frame_rate": "24000/1001",
                            "duration": "2.0",
                        }
                    ],
                    "format": {"duration": "2.0"},
                }
            )

            def fake_run(cmd, *args, **kwargs):
                exe = os.path.basename(cmd[0])
                if exe == "ffprobe":
                    return subprocess.CompletedProcess(cmd, 0, stdout=ffprobe_json, stderr="")
                if exe == "ffmpeg":
                    out_raw = cmd[-1]
                    frame_a = _make_patterned_image((20, 40, 120), (240, 200, 80), (10, 10, 48, 48)).tobytes()
                    frame_b = _make_patterned_image((190, 30, 40), (245, 245, 245), (8, 20, 56, 56)).tobytes()
                    with open(out_raw, "wb") as rf:
                        for _ in range(5):
                            rf.write(frame_a)
                        for _ in range(5):
                            rf.write(frame_b)
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(f"Unexpected command: {cmd}")

            with mock.patch("subprocess.run", side_effect=fake_run):
                meta = discover_video_metadata(fake_mp4, backend="ffmpeg")
                self.assertEqual(meta.backend, "ffmpeg")
                self.assertEqual(meta.width, 720)
                self.assertEqual(meta.height, 1280)
                self.assertAlmostEqual(meta.duration, 2.0)
                self.assertAlmostEqual(meta.fps, 24000 / 1001, places=3)

                tl = extract_timeline(fake_mp4, sample_fps=5.0, backend="ffmpeg")
                self.assertEqual(tl.metadata.backend, "ffmpeg")
                self.assertEqual(len(tl.frames), 10)
                self.assertEqual(tl.shot_boundaries, [1.0])


if __name__ == "__main__":
    unittest.main()
