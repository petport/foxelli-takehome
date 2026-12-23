"""Unit tests for HUD video preparation, overlapping chunk windows, and .env loading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from reviewer.env import load_dotenv_if_present
from reviewer.schema import ShotInfo
from reviewer.video_prep import _build_hud_filter_script, compute_overlapping_chunk_windows


class TestVideoPrep(unittest.TestCase):
    def _make_shots(self, count: int, shot_len: float = 3.0) -> list[ShotInfo]:
        shots: list[ShotInfo] = []
        for idx in range(1, count + 1):
            st = (idx - 1) * shot_len
            et = idx * shot_len
            shots.append(
                ShotInfo(
                    shot_id=idx,
                    start_time=st,
                    end_time=et,
                    duration=shot_len,
                    mid_time=(st + et) / 2.0,
                    start_frame=int(st * 24),
                    end_frame=int(et * 24),
                )
            )
        return shots

    def test_short_video_produces_single_window(self) -> None:
        shots = self._make_shots(6, shot_len=4.0)  # 24s
        windows = compute_overlapping_chunk_windows(24.0, shots, chunk_duration=28.0, overlap=4.0)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0][0], 0.0)
        self.assertEqual(windows[0][1], 24.0)
        self.assertEqual(windows[0][2], [1, 2, 3, 4, 5, 6])

    def test_long_video_produces_overlapping_shot_aligned_windows(self) -> None:
        shots = self._make_shots(40, shot_len=3.0)  # 120s
        windows = compute_overlapping_chunk_windows(120.0, shots, chunk_duration=28.0, overlap=4.0)
        self.assertGreaterEqual(len(windows), 4)
        self.assertEqual(windows[0][0], 0.0)
        self.assertAlmostEqual(windows[-1][1], 120.0, places=2)
        # Adjacent windows must overlap and cover all shots
        covered_shots: set[int] = set()
        for idx, (s, e, sids) in enumerate(windows):
            self.assertGreater(e, s)
            covered_shots.update(sids)
            if idx > 0:
                prev_end = windows[idx - 1][1]
                self.assertLess(s, prev_end)
        self.assertEqual(covered_shots, set(range(1, 41)))

    def test_hud_filter_script_contains_pad_and_shot_badges(self) -> None:
        shots = self._make_shots(3, shot_len=2.5)
        script = _build_hud_filter_script(shots, target_height=720, encode_fps=4.0)
        self.assertIn("pad=iw:ih+38", script)
        self.assertIn("text='S01'", script)
        self.assertIn("text='S03'", script)

    def test_load_dotenv_preserves_existing_env_unless_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text('TEST_FOO_REV="from_file"\nTEST_BAR_REV=plain # comment\n', encoding="utf-8")
            os.environ["TEST_FOO_REV"] = "already_set"
            os.environ.pop("TEST_BAR_REV", None)
            try:
                loaded = load_dotenv_if_present(tmp, override=False)
                self.assertEqual(loaded, env_file)
                self.assertEqual(os.environ["TEST_FOO_REV"], "already_set")
                self.assertEqual(os.environ["TEST_BAR_REV"], "plain")
            finally:
                os.environ.pop("TEST_FOO_REV", None)
                os.environ.pop("TEST_BAR_REV", None)


if __name__ == "__main__":
    unittest.main()
