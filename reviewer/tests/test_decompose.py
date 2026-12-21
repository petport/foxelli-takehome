"""Unit tests for video decomposition, shot boundary detection, grids, and character clustering."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from reviewer.decompose import (
    build_grouped_pair_sheets,
    build_shot_pair_grids,
    build_storyboard_contact_sheets,
    cluster_character_detections,
    compute_frame_metrics_pil,
    compute_pair_motion_pil,
    detect_faces_in_image,
    detect_shot_boundaries_from_scores,
    parse_ffmpeg_scdet_output,
    probe_video,
)
from reviewer.schema import ShotInfo


def _make_solid_with_box(color: tuple[int, int, int], box_x: int = 40, face_tone: bool = False) -> Image.Image:
    img = Image.new("RGB", (180, 320), color)
    draw = ImageDraw.Draw(img)
    if face_tone:
        # Warm skin-tone oval in upper center + blue shirt below
        draw.ellipse([55, 50, 125, 130], fill=(215, 160, 125))
        draw.rectangle([45, 132, 135, 240], fill=(35, 70, 160))
    else:
        draw.rectangle([box_x, 80, box_x + 50, 180], fill=(240, 240, 240))
    return img


class TestDecompose(unittest.TestCase):
    def test_parse_ffmpeg_scdet_output(self) -> None:
        sample_stderr = (
            "[scdet @ 0x55] lavfi.scd.score: 28.450, lavfi.scd.time: 2.500\n"
            "[scdet @ 0x55] lavfi.scd.score: 41.200, lavfi.scd.time: 6.750\n"
        )
        parsed = parse_ffmpeg_scdet_output(sample_stderr)
        self.assertEqual(parsed, [(2.5, 28.45), (6.75, 41.2)])

    def test_detect_shot_boundaries_merges_and_partitions(self) -> None:
        # 20 samples over 5.0s (0.25s step) with clear cuts at 1.5s and 3.5s
        timestamps = [i * 0.25 for i in range(20)]
        hist_deltas = [0.02] * 20
        luma_deltas = [1.5] * 20
        hist_deltas[6] = 0.65  # t=1.50
        luma_deltas[6] = 45.0
        hist_deltas[14] = 0.72  # t=3.50
        luma_deltas[14] = 52.0

        # Extra FFmpeg cut very close to 1.50 should be merged rather than creating a tiny shot
        intervals = detect_shot_boundaries_from_scores(
            timestamps=timestamps,
            hist_deltas=hist_deltas,
            luma_deltas=luma_deltas,
            duration=5.0,
            extra_cuts=[1.58],
            min_shot_duration=0.25,
        )
        self.assertEqual(len(intervals), 3)
        self.assertAlmostEqual(intervals[0][0], 0.0)
        self.assertAlmostEqual(intervals[0][1], 1.5, places=2)
        self.assertAlmostEqual(intervals[1][1], 3.5, places=2)
        self.assertAlmostEqual(intervals[2][1], 5.0, places=2)

    def test_motion_and_frame_metrics_pil(self) -> None:
        img1 = _make_solid_with_box((30, 30, 30), box_x=20)
        img2_same = _make_solid_with_box((30, 30, 30), box_x=20)
        img2_moved = _make_solid_with_box((30, 30, 30), box_x=100)

        mot_static, mad_static = compute_pair_motion_pil(img1, img2_same)
        mot_moved, mad_moved = compute_pair_motion_pil(img1, img2_moved)
        self.assertEqual(mot_static, 0.0)
        self.assertGreater(mot_moved, 0.5)
        self.assertGreater(mad_moved, mad_static)

        b_mean, b_std, sharp, sal, hist = compute_frame_metrics_pil(img1)
        self.assertGreater(b_mean, 25.0)
        self.assertGreater(b_std, 10.0)
        self.assertGreater(sharp, 0.0)
        self.assertGreaterEqual(sal, 0.0)
        self.assertAlmostEqual(sum(hist), 1.0, places=4)

    def test_grids_contact_sheets_and_character_clustering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            kf_dir = tmp_path / "keyframes"
            crops_dir = tmp_path / "face_crops"
            kf_dir.mkdir()
            crops_dir.mkdir()

            shots: list[ShotInfo] = []
            # Create 3 shots: S1 & S3 feature the same portrait character, S2 is a dark wide background
            specs = [
                (1, 0.0, 2.0, (25, 30, 40), True),
                (2, 2.0, 4.0, (120, 40, 30), False),
                (3, 4.0, 6.0, (28, 32, 42), True),
            ]
            for sid, st, en, bg, has_char in specs:
                im = _make_solid_with_box(bg, face_tone=has_char)
                p_start = str(kf_dir / f"s{sid}_start.jpg")
                p_mid = str(kf_dir / f"s{sid}_mid.jpg")
                p_end = str(kf_dir / f"s{sid}_end.jpg")
                im.save(p_start)
                im.save(p_mid)
                im.save(p_end)
                faces, scale = detect_faces_in_image(p_mid, crops_dir, sid)
                shots.append(
                    ShotInfo(
                        shot_id=sid,
                        start_time=st,
                        end_time=en,
                        duration=en - st,
                        mid_time=(st + en) / 2.0,
                        start_frame=int(st * 30),
                        end_frame=int(en * 30),
                        brightness_mean=float(sum(bg) / 3.0),
                        brightness_delta_prev=40.0 if sid == 2 else -40.0 if sid == 3 else 0.0,
                        histogram_delta_prev=0.6 if sid > 1 else 0.0,
                        shot_scale=scale,
                        keyframes=[
                            {"role": "start", "time": st + 0.3, "path": p_start},
                            {"role": "mid", "time": (st + en) / 2.0, "path": p_mid},
                            {"role": "end", "time": en - 0.3, "path": p_end},
                        ],
                        faces=faces,
                    )
                )

            pair_grids = build_shot_pair_grids(shots, tmp_path)
            self.assertEqual(len(pair_grids), 2)
            self.assertTrue(Path(pair_grids[0].image_path).exists())
            self.assertEqual(pair_grids[0].shot_a_id, 1)
            self.assertEqual(pair_grids[0].shot_b_id, 2)

            pair_sheets = build_grouped_pair_sheets(pair_grids, tmp_path)
            self.assertEqual(len(pair_sheets), 1)
            self.assertTrue(Path(pair_sheets[0]).exists())

            storyboards = build_storyboard_contact_sheets(shots, tmp_path)
            self.assertEqual(len(storyboards), 1)
            self.assertTrue(Path(storyboards[0]).exists())

            clusters = cluster_character_detections(shots, tmp_path)
            self.assertEqual(len(clusters), 1)
            self.assertEqual(clusters[0].shot_ids, [1, 3])
            self.assertIsNotNone(clusters[0].strip_image_path)
            self.assertTrue(Path(clusters[0].strip_image_path).exists())

    def test_probe_video_with_mocked_ffprobe_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dummy_mp4 = Path(tmp) / "episode.mp4"
            dummy_mp4.write_bytes(b"fake")
            ffprobe_json = {
                "format": {"duration": "62.5"},
                "streams": [
                    {
                        "codec_type": "video",
                        "width": 1920,
                        "height": 1080,
                        "avg_frame_rate": "30000/1001",
                        "duration": "62.5",
                        "nb_frames": "1873",
                        "tags": {"rotate": "90"},
                    },
                    {"codec_type": "audio"},
                ],
            }
            fake_proc = mock.Mock(returncode=0, stdout=json.dumps(ffprobe_json), stderr="")
            with (
                mock.patch("reviewer.decompose.find_ffprobe", return_value="/usr/bin/ffprobe"),
                mock.patch("reviewer.decompose.subprocess.run", return_value=fake_proc),
            ):
                meta = probe_video(str(dummy_mp4))
            self.assertEqual(meta.width, 1080)
            self.assertEqual(meta.height, 1920)
            self.assertTrue(meta.is_vertical)
            self.assertTrue(meta.has_audio)
            self.assertAlmostEqual(meta.duration, 62.5, places=2)


if __name__ == "__main__":
    unittest.main()
