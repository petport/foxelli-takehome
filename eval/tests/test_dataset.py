"""Deterministic unit tests for eval.dataset."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from eval.dataset import (
    ALL_CATEGORIES,
    CATEGORY_CHARACTER_CONSISTENCY,
    CATEGORY_CONTINUITY,
    CATEGORY_VISUAL_DEFECTS,
    format_timecode,
    is_malformed_timecode,
    load_dataset,
    load_predictions,
    normalize_category,
    normalize_predicted_issue,
    normalize_strategist_note,
    parse_timecode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "microdrama-review-examples"


class TestDatasetParsing(unittest.TestCase):
    def test_loads_all_five_episodes_and_143_notes(self) -> None:
        ds = load_dataset(EXAMPLES_DIR)
        self.assertEqual(ds.total_episodes, 5)
        self.assertEqual(ds.total_cuts, 21)
        self.assertEqual(ds.total_notes, 143)

        expected = {
            ("Bound to the Demon King", "Episode 04"): (4, 24),
            ("Bound to the Demon King", "Episode 06"): (5, 20),
            ("Everyone But Her", "Episode 12"): (4, 27),
            ("The Haunted Crew", "Episode 01"): (3, 38),
            ("The Villain's Therapist", "Episode 01"): (5, 34),
        }
        actual = {ep.key: (len(ep.versions), ep.total_notes) for ep in ds.episodes}
        self.assertEqual(actual, expected)

        for ep in ds.episodes:
            self.assertTrue(ep.series_bible, f"Expected series.json for {ep.episode_id}")
            self.assertGreater(len(ep.cast_images), 0, f"Expected cast images for {ep.episode_id}")
            versions = [v.version for v in ep.versions]
            self.assertEqual(versions, list(range(1, len(ep.versions) + 1)))
            for cut in ep.versions:
                self.assertEqual(cut.video, f"v{cut.version}.mp4")

        for note in ds.all_notes():
            self.assertIn(note.category, ALL_CATEGORIES)
            self.assertFalse(is_malformed_timecode(note.timecode))

    def test_normalizes_replies_into_combined_text(self) -> None:
        ds = load_dataset(EXAMPLES_DIR)
        with_replies = ds.notes_with_replies()
        self.assertEqual(len(with_replies), 2)

        ep04_reply_note = ds.find_cut("Bound to the Demon King", "Episode 04", "v1").notes[4]
        self.assertEqual(ep04_reply_note.replies, (
            "somehow them both sitting in the cicrle does not land, maybe he should be observing her from the chair?",
        ))
        self.assertIn("[Reply:", ep04_reply_note.combined_text)
        self.assertIn("shouldnt she be here alone?", ep04_reply_note.combined_text)

        therapist_reply_note = ds.find_cut("The Villain's Therapist", "Episode 01", "v2").notes[1]
        self.assertEqual(therapist_reply_note.replies, ("be here inside?",))
        self.assertIn("[Reply: be here inside?]", therapist_reply_note.combined_text)

    def test_handles_malformed_0_60_0_timecode_and_rounding_overflow(self) -> None:
        ds = load_dataset(EXAMPLES_DIR)
        malformed = ds.malformed_timecode_notes()
        self.assertEqual(len(malformed), 1)
        bad_note = malformed[0]
        self.assertEqual(bad_note.series, "Bound to the Demon King")
        self.assertEqual(bad_note.episode, "Episode 04")
        self.assertEqual(bad_note.version, 1)
        self.assertEqual(bad_note.raw_timecode, "0:60.0")
        self.assertAlmostEqual(bad_note.time, 59.95)
        self.assertEqual(bad_note.timecode, "1:00.0")

        # When 'time' is omitted and only malformed 'timecode' is present
        synthetic = normalize_strategist_note(
            {"timecode": "0:60.0", "text": "frame is too long\\", "replies": ["trim 2s"]},
            series="Test Series",
            episode="Episode 01",
            version=1,
            video="v1.mp4",
            index=0,
        )
        self.assertTrue(synthetic.had_malformed_timecode)
        self.assertAlmostEqual(synthetic.time, 60.0)
        self.assertEqual(synthetic.timecode, "1:00.0")
        self.assertEqual(synthetic.text, "frame is too long")
        self.assertEqual(synthetic.combined_text, "frame is too long [Reply: trim 2s]")

    def test_timecode_parse_and_format_edge_cases(self) -> None:
        self.assertAlmostEqual(parse_timecode("0:60.0"), 60.0)
        self.assertAlmostEqual(parse_timecode("1:65.5"), 125.5)
        self.assertAlmostEqual(parse_timecode("0:02:15.6"), 135.6)
        self.assertAlmostEqual(parse_timecode("59.95s"), 59.95)
        self.assertAlmostEqual(parse_timecode(12.34), 12.34)

        self.assertEqual(format_timecode(59.95, decimals=1), "1:00.0")
        self.assertEqual(format_timecode(119.96, decimals=1), "2:00.0")
        self.assertEqual(format_timecode(0.0, decimals=1), "0:00.0")
        self.assertEqual(format_timecode(8.23, decimals=1), "0:08.2")

        for invalid in ("", "abc", "-1:00.0", -0.5, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                parse_timecode(invalid)  # type: ignore[arg-type]

    def test_prediction_loading_formats_and_normalization(self) -> None:
        ds = load_dataset(EXAMPLES_DIR)
        issue = normalize_predicted_issue(
            {
                "timecode": "0:60.0",
                "category": "Character Consistency",
                "severity": "HIGH",
                "description": "Face changes from previous shot.",
            }
        )
        self.assertAlmostEqual(issue.time, 60.0)
        self.assertEqual(issue.timecode, "1:00.0")
        self.assertEqual(issue.category, CATEGORY_CHARACTER_CONSISTENCY)
        self.assertEqual(issue.severity, "critical")
        self.assertEqual(normalize_category("Visual Defect"), CATEGORY_VISUAL_DEFECTS)
        self.assertEqual(normalize_category("prop_continuity"), CATEGORY_CONTINUITY)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Directory layout: <Series>/<Episode>/v1.json
            cut_file = tmp_path / "Bound to the Demon King" / "Episode 04" / "v1.json"
            cut_file.parent.mkdir(parents=True)
            cut_file.write_text(
                json.dumps(
                    {
                        "issues": [
                            {
                                "time": 98.5,
                                "timecode": "1:38.5",
                                "category": "continuity",
                                "severity": "critical",
                                "description": "Wet face disappears in next shot.",
                            }
                        ],
                        "cost_usd": 0.05,
                        "duration_seconds": 14.2,
                    }
                ),
                encoding="utf-8",
            )
            loaded_dir = load_predictions(tmp_path, dataset=ds)
            key = ("Bound to the Demon King", "Episode 04", 1)
            self.assertIn(key, loaded_dir)
            self.assertEqual(len(loaded_dir[key].issues), 1)
            self.assertAlmostEqual(loaded_dir[key].cost_usd or 0.0, 0.05)
            self.assertAlmostEqual(loaded_dir[key].duration_seconds or 0.0, 14.2)

            # Keyed map JSON layout
            keyed_json = {
                "The Haunted Crew/Episode 01/v2": {
                    "issues": [
                        {
                            "time": 11.2,
                            "category": "visual_defects",
                            "severity": "minor",
                            "description": "Elongated on-screen title text.",
                        }
                    ]
                }
            }
            loaded_map = load_predictions(keyed_json, dataset=ds)
            self.assertIn(("The Haunted Crew", "Episode 01", 2), loaded_map)


if __name__ == "__main__":
    unittest.main()
