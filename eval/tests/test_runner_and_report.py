"""Deterministic unit tests for eval.runner and eval.report."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from eval.dataset import CutVersion, load_dataset
from eval.report import format_json_report, generate_markdown_scorecard
from eval.runner import discover_reviewer_cli, main, run_benchmark

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "microdrama-review-examples"


class TestRunnerAndReport(unittest.TestCase):
    def setUp(self) -> None:
        # Avoid running real FFmpeg shot detection across 2K example MP4s during unit tests.
        patcher = mock.patch("eval.matcher.detect_video_shots", return_value=())
        self.addCleanup(patcher.stop)
        patcher.start()

    def test_end_to_end_callable_and_markdown_scorecard_generation(self) -> None:
        ds = load_dataset(EXAMPLES_DIR)

        def deterministic_mock_reviewer(video_path: Path, cut: CutVersion) -> dict[str, object]:
            assert video_path.name == cut.video
            issues: list[dict[str, object]] = []
            if cut.is_annotated:
                # Hit every 2nd strategist note within +0.4s, plus 1 synthetic false positive
                for idx, note in enumerate(cut.notes):
                    if idx % 2 == 0:
                        issues.append(
                            {
                                "time": round(note.time + 0.4, 2),
                                "category": note.category,
                                "severity": "critical" if idx % 4 == 0 else "minor",
                                "description": note.combined_text,
                            }
                        )
                issues.append(
                    {
                        "time": 2.5,
                        "category": "visual_defects",
                        "severity": "minor",
                        "description": "Unrelated synthetic background flicker artifact.",
                    }
                )
            elif cut.version == 3:
                issues.append(
                    {
                        "time": 4.0,
                        "category": "story",
                        "severity": "minor",
                        "description": "Slight linger on closing shot.",
                    }
                )
            return {
                "issues": issues,
                "cost_usd": 0.06,
                "duration_seconds": 18.5,
            }

        result = run_benchmark(dataset=ds, reviewer_callable=deterministic_mock_reviewer)
        self.assertEqual(len(result.cut_results), 21)
        self.assertEqual(len(result.annotated_cut_results), 12)
        self.assertEqual(result.overall_metrics.gt_notes, 143)
        # Across the 12 annotated cuts, ceil(len(notes)/2) notes are matched:
        # Ep04: 6+6=12, Ep06: 8+2+1=11, Ep12: 3+4+7+1=15, Haunted: 19, Therapist: 12+5=17 -> 74 found
        self.assertEqual(result.overall_metrics.issues_found, 74)
        self.assertGreater(result.overall_metrics.recall, 0.50)
        self.assertAlmostEqual(result.overall_metrics.timecode_mae or 0.0, 0.4, places=2)
        self.assertAlmostEqual(result.overall_metrics.timecode_hit_rate or 0.0, 1.0)
        self.assertTrue(result.version_diff.passed)

        md = generate_markdown_scorecard(result)
        self.assertIn("## 1. Rubric Summary (`AI_Episode_Reviewer_Test_Task.pdf`)", md)
        self.assertIn("40%", md)
        self.assertIn("25%", md)
        self.assertIn("10%", md)
        self.assertIn("15%", md)
        self.assertIn("20% baseline", md)
        self.assertIn("## 2. Breakdown by Episode", md)
        self.assertIn("Bound to the Demon King — Episode 04", md)
        self.assertIn("The Villain's Therapist — Episode 01", md)
        self.assertIn("## 3. Breakdown by Category", md)
        self.assertIn("Core", md)
        self.assertIn("Additional (+)", md)
        self.assertIn("## 4. Cross-Cut Version Progression", md)
        self.assertIn("**Status: PASS**", md)
        # Verify concise 1-page length and valid Markdown table pipe counts
        self.assertLessEqual(len(md.splitlines()), 75)
        expected_cols: int | None = None
        for line in md.splitlines():
            if line.startswith("|"):
                cols = line.count("|")
                if expected_cols is None:
                    expected_cols = cols
                self.assertEqual(cols, expected_cols, f"Mismatched table column count in line: {line}")
            else:
                expected_cols = None

        parsed_json = json.loads(format_json_report(result))
        self.assertEqual(parsed_json["dataset"]["total_notes"], 143)
        self.assertEqual(parsed_json["version_diff"]["passed"], True)

    def test_cli_main_with_precomputed_predictions_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pred_file = tmp_path / "preds.json"
            out_md = tmp_path / "scorecard.md"
            out_json = tmp_path / "report.json"

            pred_payload = {
                "predictions": [
                    {
                        "series": "Bound to the Demon King",
                        "episode": "Episode 04",
                        "version": 1,
                        "cost_usd": 0.04,
                        "duration_seconds": 11.0,
                        "issues": [
                            {
                                "time": 98.8,
                                "timecode": "1:38.8",
                                "category": "continuity",
                                "severity": "critical",
                                "description": "Continuity missing: he just had a wet face and now it is dry.",
                            },
                            {
                                "time": 60.0,
                                "timecode": "1:00.0",
                                "category": "story",
                                "severity": "minor",
                                "description": "This frame is too long and gets boring to watch.",
                            },
                        ],
                    },
                    {
                        "series": "Bound to the Demon King",
                        "episode": "Episode 04",
                        "version": 3,
                        "cost_usd": 0.04,
                        "duration_seconds": 10.5,
                        "issues": [],
                    },
                ]
            }
            pred_file.write_text(json.dumps(pred_payload), encoding="utf-8")

            exit_code = main(
                [
                    "--examples-dir",
                    str(EXAMPLES_DIR),
                    "--predictions",
                    str(pred_file),
                    "--series",
                    "Bound to the Demon King",
                    "--episode",
                    "Episode 04",
                    "--output",
                    str(out_md),
                    "--json-output",
                    str(out_json),
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_json.is_file())

            report_data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report_data["overall_metrics"]["issues_found"], 2)
            self.assertEqual(report_data["overall_metrics"]["false_positives"], 0)
            self.assertEqual(report_data["version_diff"]["passed"], True)

    def test_command_invocation_and_reviewer_cli_autodiscovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_video = tmp_path / "Bound to the Demon King" / "Episode 04" / "v1.mp4"
            fake_video.parent.mkdir(parents=True)
            fake_video.write_bytes(b"fake-mp4-bytes")

            script = tmp_path / "mock_cli.py"
            script.write_text(
                "import json, sys\n"
                "print('Log banner before JSON')\n"
                "print(json.dumps({'issues': [{'time': 98.6, 'timecode': '1:38.6', "
                "'category': 'continuity', 'severity': 'critical', "
                "'description': 'Continuity missing: wet face in prior shot is now dry.'}]}))\n",
                encoding="utf-8",
            )

            cmd_res = run_benchmark(
                examples_dir=EXAMPLES_DIR,
                video_root=tmp_path,
                review_command=[sys.executable, str(script), "{video}"],
                series_filter="Bound to the Demon King",
                episode_filter="Episode 04",
                version_filter="v1",
            )
            self.assertEqual(cmd_res.overall_metrics.issues_found, 1)
            self.assertIsNotNone(cmd_res.overall_metrics.mean_duration_seconds)

            # Test automatic discovery of `reviewer.cli` when present on sys.path
            pkg_dir = tmp_path / "reviewer"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "cli.py").write_text(
                "def review_video(video_path):\n"
                "    return {'issues': [{'time': 56.2, 'timecode': '0:56.2', "
                "'category': 'visual_defects', 'severity': 'minor', "
                "'description': 'Cannot see properly what she is typing, needs closer shot.'}]}\n",
                encoding="utf-8",
            )

            saved_reviewer_mods = {
                name: mod
                for name, mod in list(sys.modules.items())
                if name == "reviewer" or name.startswith("reviewer.")
            }
            for name in saved_reviewer_mods:
                sys.modules.pop(name, None)

            sys.path.insert(0, str(tmp_path))
            try:
                fn, auto_cmd = discover_reviewer_cli()
                self.assertIsNotNone(fn)
                self.assertIsNone(auto_cmd)

                auto_res = run_benchmark(
                    examples_dir=EXAMPLES_DIR,
                    series_filter="Bound to the Demon King",
                    episode_filter="Episode 04",
                    version_filter=1,
                )
                self.assertEqual(auto_res.overall_metrics.issues_found, 1)
            finally:
                sys.path.remove(str(tmp_path))
                for name in [
                    k
                    for k in list(sys.modules.keys())
                    if k == "reviewer" or k.startswith("reviewer.")
                ]:
                    sys.modules.pop(name, None)
                sys.modules.update(saved_reviewer_mods)


if __name__ == "__main__":
    unittest.main()
