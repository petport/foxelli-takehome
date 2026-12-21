"""Deterministic unit tests for eval.version_diff cross-cut progression checks."""

from __future__ import annotations

from pathlib import Path
import unittest

from eval.dataset import CutPrediction, load_dataset, parse_cut_prediction_payload
from eval.version_diff import (
    estimate_persisting_issues,
    evaluate_dataset_version_diff,
    evaluate_episode_version_diff,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "microdrama-review-examples"


class TestVersionDiffHarness(unittest.TestCase):
    def test_cross_cut_decrease_passes_on_clean_final_cuts(self) -> None:
        ds = load_dataset(EXAMPLES_DIR)
        predictions: dict[tuple[str, str, int], CutPrediction] = {}

        # Simulate a well-behaved reviewer: detects ~60% of notes on annotated cuts,
        # and at most 1 residual issue on 0-note clean final cuts (v3-v5).
        for ep in ds.episodes:
            for cut in ep.versions:
                if cut.is_annotated:
                    sampled = [
                        {
                            "time": n.time,
                            "timecode": n.timecode,
                            "category": n.category,
                            "severity": "critical" if idx % 2 == 0 else "minor",
                            "description": n.combined_text,
                        }
                        for idx, n in enumerate(cut.notes)
                        if idx % 2 == 0
                    ]
                else:
                    sampled = (
                        [
                            {
                                "time": 5.0,
                                "timecode": "0:05.0",
                                "category": "story",
                                "severity": "minor",
                                "description": "Minor pacing beat.",
                            }
                        ]
                        if cut.version == 3
                        else []
                    )
                predictions[cut.key] = parse_cut_prediction_payload(
                    {"issues": sampled},
                    series=cut.series,
                    episode=cut.episode,
                    version=cut.version,
                    video=cut.video,
                )

        report = evaluate_dataset_version_diff(ds, predictions)
        # 4 of the 5 episodes have clean 0-note cuts in v3-v5; Everyone But Her Ep 12 has 1 note on v4
        self.assertEqual(report.episodes_checked, 4)
        self.assertEqual(report.episodes_passed, 4)
        self.assertEqual(report.episodes_failed, 0)
        self.assertEqual(report.episodes_skipped, 1)
        self.assertTrue(report.passed)
        self.assertIsNotNone(report.overall_relative_reduction)
        self.assertGreater(report.overall_relative_reduction or 0.0, 0.75)

        ebh_diff = next(d for d in report.episodes if d.series == "Everyone But Her")
        self.assertIsNone(ebh_diff.passed)
        self.assertEqual(ebh_diff.status, "skipped")

    def test_cross_cut_regression_fails_when_clean_cuts_do_not_decrease(self) -> None:
        ds = load_dataset(EXAMPLES_DIR)
        ep = ds.find_episode("The Villain's Therapist", "Episode 01")

        # Regression: v1/v2 have 3 issues, while clean v3/v4/v5 jump to 6 issues
        bad_preds: dict[tuple[str, str, int], CutPrediction] = {}
        for cut in ep.versions:
            count = 3 if cut.version in (1, 2) else 6
            issues = [
                {
                    "time": float(idx * 5 + 1),
                    "category": "visual_defects",
                    "severity": "minor",
                    "description": f"Synthetic issue {idx}",
                }
                for idx in range(count)
            ]
            bad_preds[cut.key] = parse_cut_prediction_payload(
                {"issues": issues},
                series=cut.series,
                episode=cut.episode,
                version=cut.version,
            )

        diff = evaluate_episode_version_diff(ep, bad_preds)
        self.assertFalse(diff.passed)
        self.assertEqual(diff.status, "failed")
        self.assertAlmostEqual(diff.mean_early_issues or 0.0, 3.0)
        self.assertAlmostEqual(diff.mean_clean_final_issues or 0.0, 6.0)

    def test_zero_early_issues_does_not_vacuously_pass(self) -> None:
        ds = load_dataset(EXAMPLES_DIR)
        ep = ds.find_episode("Bound to the Demon King", "Episode 04")
        zero_preds = {
            cut.key: parse_cut_prediction_payload(
                {"issues": []},
                series=cut.series,
                episode=cut.episode,
                version=cut.version,
            )
            for cut in ep.versions
        }
        diff = evaluate_episode_version_diff(ep, zero_preds)
        self.assertFalse(diff.passed)
        self.assertEqual(diff.status, "failed")

    def test_persisting_vs_resolved_issue_tracking_with_cut_drift(self) -> None:
        early = parse_cut_prediction_payload(
            {
                "issues": [
                    {
                        "time": 20.0,
                        "category": "continuity",
                        "severity": "critical",
                        "description": "Character wet face suddenly becomes dry.",
                    },
                    {
                        "time": 45.0,
                        "category": "audio",
                        "severity": "minor",
                        "description": "Robotic voice delivery without natural pauses.",
                    },
                ]
            },
            series="S",
            episode="E",
            version=1,
        )
        # In v4, the wet-face issue was fixed, while the robotic voice shifted by +6.5s due to earlier trim
        final = parse_cut_prediction_payload(
            {
                "issues": [
                    {
                        "time": 51.5,
                        "category": "audio",
                        "severity": "minor",
                        "description": "Voice sounds robotic with no pauses.",
                    }
                ]
            },
            series="S",
            episode="E",
            version=4,
        )
        resolved, persisting = estimate_persisting_issues(early.issues, final.issues)
        self.assertEqual(resolved, 1)
        self.assertEqual(persisting, 1)


if __name__ == "__main__":
    unittest.main()
