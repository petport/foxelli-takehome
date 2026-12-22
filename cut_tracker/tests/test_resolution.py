"""Unit tests for strategist note and AI review issue resolution (`cut_tracker.resolution`)."""

from __future__ import annotations

from pathlib import Path
import unittest

from cut_tracker.aligner import AlignedSegment, AlignmentResult
from cut_tracker.resolution import load_notes, render_markdown_report, resolve_notes
from cut_tracker.timeline import VideoMetadata, VideoTimeline

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = WORKSPACE_ROOT / "microdrama-review-examples"


class TestNotesLoading(unittest.TestCase):
    def test_loads_strategist_notes_matching_old_cut_version(self) -> None:
        ep04_notes = EXAMPLES_DIR / "Bound to the Demon King" / "Episode 04" / "notes.json"
        self.assertTrue(ep04_notes.is_file())

        v1_loaded = load_notes(ep04_notes, old_cut_path="Bound to the Demon King/Episode 04/v1.mp4")
        self.assertEqual(v1_loaded.source_version, 1)
        self.assertEqual(v1_loaded.series, "Bound to the Demon King")
        self.assertEqual(v1_loaded.episode, "Episode 04")
        self.assertEqual(len(v1_loaded.notes), 12)
        self.assertAlmostEqual(v1_loaded.notes[0].time, 16.32)
        self.assertEqual(v1_loaded.notes[4].replies, (
            "somehow them both sitting in the cicrle does not land, maybe he should be observing her from the chair?",
        ))

        v2_loaded = load_notes(ep04_notes, old_cut_path="v2.mp4")
        self.assertEqual(v2_loaded.source_version, 2)
        self.assertEqual(len(v2_loaded.notes), 12)
        self.assertAlmostEqual(v2_loaded.notes[0].time, 12.58)

        v3_loaded = load_notes(ep04_notes, old_cut_path="v3.mp4")
        self.assertEqual(v3_loaded.source_version, 3)
        self.assertEqual(len(v3_loaded.notes), 0)

    def test_parses_all_143_strategist_notes_across_all_five_example_episodes(self) -> None:
        notes_files = sorted(EXAMPLES_DIR.glob("*/*/notes.json"))
        self.assertEqual(len(notes_files), 5)
        total_notes = 0
        for nf in notes_files:
            import json

            raw = json.loads(nf.read_text(encoding="utf-8"))
            for ver_entry in raw["versions"]:
                ver_num = ver_entry["version"]
                loaded = load_notes(nf, source_version=ver_num)
                self.assertEqual(loaded.source_version, ver_num)
                total_notes += len(loaded.notes)
                for note in loaded.notes:
                    self.assertGreaterEqual(note.time, 0.0)
                    self.assertTrue(note.timecode)
                    self.assertTrue(note.text)
        # README: 24 + 20 + 27 + 38 + 34 = 143 total strategist notes
        self.assertEqual(total_notes, 143)

    def test_loads_ai_review_issues_schema(self) -> None:
        ai_review_payload = {
            "issues": [
                {
                    "id": "iss-1",
                    "timecode": "0:14.5",
                    "category": "Visual defects",
                    "severity": "critical",
                    "description": "Character's left hand has six fingers on steering wheel.",
                },
                {
                    "id": "iss-2",
                    "time": 42.8,
                    "category": "Character consistency",
                    "severity": "minor",
                    "description": "Jacket lapel changes color between wide and close-up.",
                },
            ]
        }
        loaded = load_notes(ai_review_payload)
        self.assertEqual(len(loaded.notes), 2)
        self.assertAlmostEqual(loaded.notes[0].time, 14.5)
        self.assertEqual(loaded.notes[0].category, "Visual defects")
        self.assertEqual(loaded.notes[0].severity, "critical")
        self.assertEqual(loaded.notes[0].note_id, "iss-1")
        self.assertEqual(loaded.notes[1].timecode, "0:42.8")


class TestNoteResolutionClassification(unittest.TestCase):
    def test_all_four_resolution_classes_and_projected_timecodes(self) -> None:
        # Construct an explicit alignment covering 0..100s -> 0..92s:
        # [0..20]   unchanged (dt = 0.0)        -> persisting_unchanged
        # [20..32]  deleted   (12s removed)     -> fixed_by_deletion
        # [32..60]  unchanged (dt = -12.0s)     -> shifted_unresolved
        # [60..75]  modified  ([48..67] = +4s)  -> fixed_by_modification
        # [67..71]  inserted  (new 4s shot at old=75)
        # [75..100] unchanged ([71..96], dt=-4s)-> shifted_unresolved
        alignment = AlignmentResult(
            old_duration=100.0,
            new_duration=96.0,
            score=120.0,
            segments=[
                AlignedSegment("unchanged", 0.0, 20.0, 0.0, 20.0, delta_t=0.0, similarity=0.99),
                AlignedSegment("deleted", 20.0, 32.0, 20.0, 20.0, delta_t=None, similarity=None),
                AlignedSegment("unchanged", 32.0, 60.0, 20.0, 48.0, delta_t=-12.0, similarity=0.97),
                AlignedSegment("modified", 60.0, 75.0, 48.0, 67.0, delta_t=-12.0, similarity=0.71),
                AlignedSegment("inserted", 75.0, 75.0, 67.0, 71.0, delta_t=None, similarity=None),
                AlignedSegment("unchanged", 75.0, 100.0, 71.0, 96.0, delta_t=-4.0, similarity=0.98),
            ],
        )

        notes = [
            {"time": 12.4, "timecode": "0:12.4", "text": "Opening hook pacing is slow"},
            {"time": 25.0, "timecode": "0:25.0", "text": "Unnecessary hallway shot, remove"},
            {"time": 46.7, "timecode": "0:46.7", "text": "Audio lip-sync slightly off"},
            {"time": 67.5, "timecode": "1:07.5", "text": "Need closer framing on typing hands"},
            {"time": 88.2, "timecode": "1:28.2", "text": "Continuity: wet face disappeared"},
        ]

        report = resolve_notes(notes, alignment, shift_threshold=0.25)
        statuses = [r.status for r in report.resolved_notes]
        self.assertEqual(
            statuses,
            [
                "persisting_unchanged",
                "fixed_by_deletion",
                "shifted_unresolved",
                "fixed_by_modification",
                "shifted_unresolved",
            ],
        )
        self.assertEqual(
            report.counts,
            {
                "persisting_unchanged": 1,
                "fixed_by_deletion": 1,
                "fixed_by_modification": 1,
                "shifted_unresolved": 2,
            },
        )

        # Verify time projections
        r0, r1, r2, r3, r4 = report.resolved_notes
        self.assertAlmostEqual(r0.new_time or 0.0, 12.4, places=3)
        self.assertEqual(r0.new_timecode, "0:12.4")

        self.assertIsNone(r1.new_time)
        self.assertIsNone(r1.new_timecode)
        self.assertIsNone(r1.delta_t)

        self.assertAlmostEqual(r2.new_time or 0.0, 34.7, places=3)
        self.assertEqual(r2.new_timecode, "0:34.7")
        self.assertAlmostEqual(r2.delta_t or 0.0, -12.0, places=3)

        # Midpoint of [60..75] maps proportionally to midpoint of [48..67] = 57.5 -> "0:57.5"
        self.assertAlmostEqual(r3.new_time or 0.0, 57.5, places=3)
        self.assertEqual(r3.new_timecode, "0:57.5")

        self.assertAlmostEqual(r4.new_time or 0.0, 84.2, places=3)
        self.assertEqual(r4.new_timecode, "1:24.2")
        self.assertAlmostEqual(r4.delta_t or 0.0, -4.0, places=3)

        # Markdown rendering sanity check
        old_tl = VideoTimeline(VideoMetadata("v1.mp4", 100.0, 720, 1280, 25.0), 5.0, [], [], [])
        new_tl = VideoTimeline(VideoMetadata("v2.mp4", 96.0, 720, 1280, 25.0), 5.0, [], [], [])
        md = render_markdown_report(old_tl, new_tl, alignment, report)
        self.assertIn("`fixed_by_deletion`: **1**", md)
        self.assertIn("`fixed_by_modification`: **1**", md)
        self.assertIn("`shifted_unresolved`: **2**", md)
        self.assertIn("`persisting_unchanged`: **1**", md)
        self.assertIn("`1:24.2`", md)


if __name__ == "__main__":
    unittest.main()
