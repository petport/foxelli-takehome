"""Tests for SeriesConsistencyChecker, GStreamer decoding, pluggable VLM, CLI, and shared issue schema."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

from series_memory.checker import (
    CallableVLMClient,
    SeriesConsistencyChecker,
    build_vlm_grounding_prompt,
    decode_video_keyframes,
    encode_frames_to_mp4,
    format_timecode,
    parse_timecode,
    validate_issue_schema,
)
from series_memory.cli import main as cli_main
from series_memory.memory_bank import SeriesMemoryBank
from series_memory.tests.test_memory_bank import build_synthetic_shot


EXAMPLES_ROOT = Path(__file__).resolve().parents[2] / "microdrama-review-examples"

_CACHED_ALL_SERIES_DICT: dict | None = None


def _get_seeded_bank(db_path: Path | None = None) -> SeriesMemoryBank:
    global _CACHED_ALL_SERIES_DICT
    if _CACHED_ALL_SERIES_DICT is None:
        tmp_bank = SeriesMemoryBank()
        tmp_bank.ingest_all_series(EXAMPLES_ROOT)
        _CACHED_ALL_SERIES_DICT = {s.series_name: s.to_dict() for s in tmp_bank.all_series()}
    from series_memory.memory_bank import SeriesMemoryRecord

    bank = SeriesMemoryBank(db_path)
    for sname, sdict in _CACHED_ALL_SERIES_DICT.items():
        bank._series[sname] = SeriesMemoryRecord.from_dict(sdict)
    return bank


def make_wardrobe_drifted_shot(base_shot: Image.Image) -> Image.Image:
    drifted = base_shot.copy()
    draw = ImageDraw.Draw(drifted)
    draw.rectangle([15, 275, 345, 625], fill=(240, 245, 20))
    return drifted


def make_face_drifted_shot(base_shot: Image.Image) -> Image.Image:
    drifted = base_shot.copy()
    impostor = Image.new("RGB", (360, 275), (30, 205, 215))
    draw = ImageDraw.Draw(impostor)
    for y in range(0, 275, 22):
        for x in range(0, 360, 22):
            if ((x + y) // 22) % 2 == 0:
                draw.rectangle([x, y, x + 18, y + 18], fill=(245, 45, 175))
    drifted.paste(impostor, (0, 0))
    return drifted


class TestConsistencyCheckerAndCLI(unittest.TestCase):
    def test_timecode_and_schema_helpers(self) -> None:
        self.assertEqual(format_timecode(0.0), "0:00.0")
        self.assertEqual(format_timecode(5.58), "0:05.6")
        self.assertEqual(format_timecode(95.07), "1:35.1")
        self.assertAlmostEqual(parse_timecode("1:35.1"), 95.1, places=2)
        self.assertTrue(
            validate_issue_schema(
                {
                    "time": 95.1,
                    "timecode": "1:35.1",
                    "category": "Character consistency",
                    "severity": "critical",
                    "description": "Seraphina looks like a different character in the dance scene.",
                }
            )
        )
        self.assertFalse(
            validate_issue_schema(
                {
                    "time": 10.0,
                    "timecode": "0:10.0",
                    "category": "Continuity",
                    "severity": "warning",  # invalid severity
                    "description": "Bad severity.",
                }
            )
        )

    def test_gstreamer_decode_on_path_with_spaces_and_apostrophe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tricky_dir = Path(td) / "The Villain's Therapist" / "Episode 01"
            mp4_path = tricky_dir / "v1.mp4"
            encode_frames_to_mp4(
                [
                    (Image.new("RGB", (360, 640), (180, 50, 50)), 1.0),
                    (Image.new("RGB", (360, 640), (50, 180, 70)), 1.0),
                ],
                mp4_path,
                fps=2,
            )
            frames, duration = decode_video_keyframes(mp4_path, sample_fps=1.0)
            self.assertGreaterEqual(len(frames), 2)
            self.assertGreaterEqual(duration, 1.5)

    def test_offline_visual_drift_and_ep04_to_ep06_cli_pipeline(self) -> None:
        bdk_dir = EXAMPLES_ROOT / "Bound to the Demon King"
        ep4_notes = bdk_dir / "Episode 04" / "notes.json"

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            db_path = td_p / "series_memory.db"
            ep4_mp4 = td_p / "Episode_04_clean.mp4"
            ep6_bare_mp4 = td_p / "bare_upload.mp4"
            base_review_path = td_p / "base_review.json"
            ep4_out = td_p / "ep4_review.json"
            ep6_out = td_p / "ep6_review.json"

            # Seed bank with all 4 series
            seed_bank = _get_seeded_bank(db_path)
            bdk = seed_bank.get_series("Bound to the Demon King")
            assert bdk is not None
            sera_shot = build_synthetic_shot(bdk.cast_catalog.resolve("Seraphina").looks[0])  # type: ignore[union-attr]
            mal_shot = build_synthetic_shot(bdk.cast_catalog.resolve("Malphas").looks[0])  # type: ignore[union-attr]
            seed_bank.save()

            # Step 1: Clean Ep 04 video -> 0 issues, persists Ep 04 notes + visual exemplars
            encode_frames_to_mp4([(sera_shot, 2.0), (mal_shot, 2.0)], ep4_mp4, fps=2)
            rc4 = cli_main(
                [
                    str(ep4_mp4),
                    "--series-dir",
                    str(bdk_dir),
                    "--memory-db",
                    str(db_path),
                    "--ingest-notes",
                    str(ep4_notes),
                    "-o",
                    str(ep4_out),
                ]
            )
            self.assertEqual(rc4, 0)
            ep4_payload = json.loads(ep4_out.read_text(encoding="utf-8"))
            self.assertEqual(ep4_payload["series"], "Bound to the Demon King")
            self.assertEqual(ep4_payload["issues"], [])

            # Step 2: Bare Ep 06 .mp4 (no --series-dir) containing wardrobe drift @ 2s, face drift @ 4s,
            # plus base-review containing Ep 06 retired V.O. & ring pulse notes
            encode_frames_to_mp4(
                [
                    (sera_shot, 2.0),
                    (make_wardrobe_drifted_shot(sera_shot), 2.0),
                    (make_face_drifted_shot(sera_shot), 2.0),
                    (mal_shot, 2.0),
                ],
                ep6_bare_mp4,
                fps=2,
            )
            base_review_path.write_text(
                json.dumps(
                    {
                        "episode": "Episode 06",
                        "issues": [
                            {
                                "time": 114.59,
                                "timecode": "1:54.6",
                                "category": "Audio",
                                "severity": "minor",
                                "description": "on the VO lets make her look at him",
                            },
                            {
                                "time": 117.51,
                                "timecode": "1:57.5",
                                "category": "Continuity",
                                "severity": "minor",
                                "description": "not clear that the ring pulses. looks very usual",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "series_memory.cli",
                    str(ep6_bare_mp4),
                    "--memory-db",
                    str(db_path),
                    "--base-review",
                    str(base_review_path),
                    "-o",
                    str(ep6_out),
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertEqual(proc.returncode, 0)

            ep6_payload = json.loads(ep6_out.read_text(encoding="utf-8"))
            self.assertEqual(ep6_payload["series"], "Bound to the Demon King")
            self.assertEqual(ep6_payload["episode_number"], 6)

            issues = ep6_payload["issues"]
            self.assertGreaterEqual(len(issues), 4)
            for iss in issues:
                self.assertTrue(validate_issue_schema(iss), f"Schema violation: {iss}")

            # Check wardrobe mismatch, face drift with Ep 04 memory reference, retired VO, and ring pulse rule
            descriptions = [i["description"] for i in issues]
            self.assertTrue(any("wardrobe mismatches" in d for d in descriptions))
            self.assertTrue(
                any("face drifts" in d and "Episode 04 memory" in d for d in descriptions)
            )
            self.assertTrue(
                any("V.O. in Episode 06 violates series bible non-negotiable" in d for d in descriptions)
            )
            ring_issues = [i for i in issues if "ring pulses" in i["description"].lower()]
            self.assertEqual(len(ring_issues), 1)
            self.assertEqual(ring_issues[0]["severity"], "critical")

    def test_pluggable_vlm_client_and_bible_runtime_and_vfx_rules(self) -> None:
        vt_dir = EXAMPLES_ROOT / "The Villain's Therapist"
        bank = SeriesMemoryBank()
        srec = bank.ingest_series(vt_dir)

        prompt = build_vlm_grounding_prompt(
            srec.bible,
            srec.cast_catalog,
            bank.build_checker_context(srec.series_name),
            episode_number=1,
        )
        self.assertIn("The Villain's Therapist", prompt)
        self.assertIn("The Siren", prompt)

        def mock_vlm(frames, bible, catalog, mem_ctx, ep_num):
            return [
                {
                    "time": 8.2,
                    "character": "siren 2.jpg",
                    "violation_type": "Visual defects",
                    "severity": "minor",
                    "observation": "Siren uses glowing eyes during song",
                }
            ]

        checker = SeriesConsistencyChecker(
            memory_bank=bank,
            vlm_client=CallableVLMClient(mock_vlm),
            sample_fps=1.0,
        )

        siren_shot = build_synthetic_shot(srec.cast_catalog.resolve("siren").looks[0])  # type: ignore[union-attr]
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "therapist_ep01.mp4"
            encode_frames_to_mp4([(siren_shot, 2.0)], mp4, fps=2)
            frames, _ = decode_video_keyframes(mp4, sample_fps=1.0)

        # Simulate 208.5s episode runtime (> max 2:30 = 150s non-negotiable)
        result = checker.check_frames(
            frames=frames,
            duration=208.5,
            video_label="Episode_01_v1.mp4",
            series_dir=vt_dir,
        )
        out = result.to_dict()
        for iss in out["issues"]:
            self.assertTrue(validate_issue_schema(iss))

        # Verify both runtime non-negotiable (at 2:30.0) and forbidden glowing-eyes upgrade to critical
        self.assertTrue(
            any(
                i["category"] == "Story"
                and i["timecode"] == "2:30.0"
                and i["severity"] == "critical"
                for i in out["issues"]
            )
        )
        self.assertTrue(
            any(
                i["category"] == "Visual defects"
                and "glowing eyes" in i["description"].lower()
                and i["severity"] == "critical"
                for i in out["issues"]
            )
        )

    def test_haunted_crew_night_readability_and_list_base_review(self) -> None:
        hc_dir = EXAMPLES_ROOT / "The Haunted Crew"
        bank = SeriesMemoryBank()
        srec = bank.ingest_series(hc_dir)
        elias_shot = build_synthetic_shot(srec.cast_catalog.resolve("ELIAS VALE.jpg").looks[0])  # type: ignore[union-attr]
        crushed_dark = Image.new("RGB", (360, 640), (10, 10, 11))

        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "haunted_ep01.mp4"
            encode_frames_to_mp4([(elias_shot, 1.5), (crushed_dark, 2.5)], mp4, fps=2)
            checker = SeriesConsistencyChecker(memory_bank=bank, sample_fps=1.0)
            result = checker.check_video(
                video_path=mp4,
                series_dir=hc_dir,
                base_review=[
                    {
                        "time": 1.0,
                        "category": "Continuity",
                        "severity": "minor",
                        "description": "Maras movement too short in hallway",
                    }
                ],
            )

        out = result.to_dict()
        self.assertGreaterEqual(len(out["issues"]), 2)
        for iss in out["issues"]:
            self.assertTrue(validate_issue_schema(iss), f"Invalid issue schema: {iss}")
        self.assertTrue(
            any("unreadable" in i["description"].lower() for i in out["issues"])
        )
        self.assertTrue(
            any("Mara Chen" in i["description"] for i in out["issues"])
        )


if __name__ == "__main__":
    unittest.main()
