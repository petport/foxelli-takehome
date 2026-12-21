"""Deterministic unit tests for eval.matcher (bipartite matching, same-shot, LLM judge, rubric)."""

from __future__ import annotations

from pathlib import Path
import unittest

from eval.dataset import (
    CATEGORY_AUDIO,
    CATEGORY_CONTINUITY,
    CATEGORY_STORY,
    CATEGORY_VISUAL_DEFECTS,
    CutPrediction,
    CutVersion,
    PredictedIssue,
    StrategistNote,
    normalize_predicted_issue,
    normalize_strategist_note,
)
from eval.matcher import (
    JudgeVerdict,
    MatchConfig,
    ShotSpan,
    compute_category_breakdown,
    compute_rubric_metrics,
    hungarian_max_weight_matching,
    match_cut_predictions,
)


def _make_cut(raw_notes: list[dict[str, object]], version: int = 1) -> CutVersion:
    notes = tuple(
        normalize_strategist_note(
            item,
            series="Test Series",
            episode="Episode 01",
            version=version,
            video=f"v{version}.mp4",
            index=idx,
        )
        for idx, item in enumerate(raw_notes)
    )
    return CutVersion(
        series="Test Series",
        episode="Episode 01",
        version=version,
        video=f"v{version}.mp4",
        video_path=Path(f"/nonexistent/v{version}.mp4"),
        video_exists=False,
        notes=notes,
    )


class TestBipartiteMatcherAndRubric(unittest.TestCase):
    def test_hungarian_beats_greedy_assignment(self) -> None:
        # Greedy picks (0, 0) = 1.95 leaving row 1 and col 1 with 0.0 (total = 1.95, 1 match).
        # Optimal bipartite matching picks (0, 1) = 1.80 and (1, 0) = 1.78 (total = 3.58, 2 matches).
        weights = [
            [1.95, 1.80],
            [1.78, 0.00],
        ]
        pairs = hungarian_max_weight_matching(weights)
        self.assertEqual(pairs, [(0, 1), (1, 0)])

        # Rectangular and degenerate matrices
        self.assertEqual(hungarian_max_weight_matching([]), [])
        self.assertEqual(hungarian_max_weight_matching([[], []]), [])
        self.assertEqual(hungarian_max_weight_matching([[0.0, 0.0], [0.0, -1.0]]), [])
        rect_weights = [
            [0.0, 1.4, 0.0, 1.2],
            [1.7, 1.8, 0.0, 0.0],
        ]
        self.assertEqual(hungarian_max_weight_matching(rect_weights), [(0, 1), (1, 0)])

        # End-to-end cut test exhibiting the same bipartite contention inside ±3.0s
        cut = _make_cut(
            [
                {"time": 10.0, "text": "choppy transition from previous frame"},
                {"time": 11.2, "text": "voice sounds robotic with no natural pauses"},
            ]
        )
        preds = [
            normalize_predicted_issue(
                {
                    "time": 10.1,
                    "category": "audio",
                    "severity": "critical",
                    "description": "choppy transition from previous frame and robotic voice with no pauses",
                },
                index=0,
            ),
            normalize_predicted_issue(
                {
                    "time": 9.8,
                    "category": "continuity",
                    "severity": "minor",
                    "description": "abrupt choppy cut transition from previous frame",
                },
                index=1,
            ),
        ]
        res = match_cut_predictions(cut, preds)
        self.assertEqual(len(res.matches), 2)
        self.assertEqual(len(res.unmatched_notes), 0)
        self.assertEqual(len(res.unmatched_predictions), 0)

    def test_timecode_window_boundary_and_same_shot_override(self) -> None:
        cut = _make_cut(
            [
                {"time": 20.0, "text": "continuity missing, he was just with wet face, and now dry"},
                {"time": 40.0, "text": "not visible what is written on the envelope"},
            ]
        )
        # Pred 0 is exactly 3.0s away -> within ±3.0s window
        # Pred 1 is 4.8s away (44.8s vs 40.0s) -> outside ±3.0s, only matches when same-shot is given
        preds = [
            normalize_predicted_issue(
                {
                    "time": 23.0,
                    "category": "continuity",
                    "severity": "critical",
                    "description": "Character had a wet face in the prior shot and is dry now.",
                },
                index=0,
            ),
            normalize_predicted_issue(
                {
                    "time": 44.8,
                    "category": "visual_defects",
                    "severity": "minor",
                    "description": "Illegible text written on the envelope.",
                },
                index=1,
            ),
        ]

        without_shots = match_cut_predictions(cut, preds)
        self.assertEqual(len(without_shots.matches), 1)
        self.assertTrue(without_shots.matches[0].within_time_window)
        self.assertFalse(without_shots.matches[0].same_shot)
        self.assertEqual(len(without_shots.unmatched_notes), 1)
        self.assertEqual(len(without_shots.unmatched_predictions), 1)

        shots = (
            ShotSpan(shot_id=1, start=18.0, end=25.0),
            ShotSpan(shot_id=2, start=39.5, end=46.0),
        )
        with_shots = match_cut_predictions(cut, preds, shots=shots)
        self.assertEqual(len(with_shots.matches), 2)
        second_match = with_shots.matches[1]
        self.assertFalse(second_match.within_time_window)
        self.assertTrue(second_match.same_shot)
        self.assertAlmostEqual(second_match.time_error, 4.8)

        metrics = compute_rubric_metrics([with_shots])
        self.assertAlmostEqual(metrics.recall, 1.0)
        self.assertAlmostEqual(metrics.false_positive_rate, 0.0)
        # MAE = (3.0 + 4.8) / 2 = 3.9s; hit-rate within ±3.0s = 1 / 2 = 0.5
        self.assertAlmostEqual(metrics.timecode_mae or 0.0, 3.9)
        self.assertAlmostEqual(metrics.timecode_hit_rate or 0.0, 0.5)

    def test_rejects_semantically_unrelated_prediction_at_same_timestamp(self) -> None:
        cut = _make_cut([{"time": 15.0, "text": "remove V.O."}])
        unrelated_pred = [
            normalize_predicted_issue(
                {
                    "time": 15.0,
                    "category": "visual_defects",
                    "severity": "critical",
                    "description": "Distorted left hand rendered with six fingers.",
                }
            )
        ]
        res = match_cut_predictions(cut, unrelated_pred)
        self.assertEqual(len(res.matches), 0)
        self.assertEqual(len(res.unmatched_notes), 1)
        self.assertEqual(len(res.unmatched_predictions), 1)

    def test_matches_terse_stopword_heavy_strategist_note(self) -> None:
        # Real note from The Haunted Crew Ep 01 v2 @ 0:48.0: "what s this???"
        cut = _make_cut([{"time": 48.04, "text": "what s this???"}])
        paraphrase_pred = [
            normalize_predicted_issue(
                {
                    "time": 48.2,
                    "category": "story",
                    "severity": "minor",
                    "description": "Unclear shot: confusing visual where it is not clear what is shown.",
                }
            )
        ]
        res = match_cut_predictions(cut, paraphrase_pred)
        self.assertEqual(len(res.matches), 1)

    def test_llm_judge_callable_only_called_on_temporally_eligible_pairs(self) -> None:
        cut = _make_cut(
            [
                {"time": 10.0, "text": "fix fall shot"},
                {"time": 60.0, "text": "bigger door bang in the distance"},
            ]
        )
        preds = [
            normalize_predicted_issue(
                {
                    "time": 11.0,
                    "category": "story",
                    "severity": "minor",
                    "description": "Awkward body physics when character collapses to the floor.",
                }
            )
        ]

        calls: list[tuple[str, str]] = []

        def fake_judge(note: StrategistNote, pred: PredictedIssue) -> JudgeVerdict:
            calls.append((note.note_id, pred.issue_id))
            return JudgeVerdict(score=0.90, match=True, reason="Both describe the fall shot")

        cfg = MatchConfig(llm_judge=fake_judge, judge_weight=0.85)
        res = match_cut_predictions(cut, preds, config=cfg)

        # Note at 60.0s is 49s away from pred at 11.0s, so fake_judge must only run once
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(res.matches), 1)
        self.assertAlmostEqual(res.matches[0].judge_score or 0.0, 0.90)
        self.assertEqual(res.matches[0].judge_reason, "Both describe the fall shot")

    def test_rubric_weights_zero_prediction_guard_and_category_invariants(self) -> None:
        cut = _make_cut(
            [
                {"time": 10.0, "text": "continuity missing, wet face is dry", "category": "continuity"},
                {"time": 25.0, "text": "remove V.O.", "category": "audio"},
                {"time": 40.0, "text": "ending too weak", "category": "story"},
                {"time": 55.0, "text": "looks very much AI gen", "category": "visual_defects"},
            ]
        )

        # Zero predictions must NOT earn 25 free False Positive points
        empty_res = match_cut_predictions(
            cut,
            CutPrediction(
                series=cut.series,
                episode=cut.episode,
                version=cut.version,
                video=cut.video,
                issues=(),
            ),
        )
        empty_metrics = compute_rubric_metrics([empty_res])
        self.assertAlmostEqual(empty_metrics.recall, 0.0)
        self.assertAlmostEqual(empty_metrics.false_positive_rate, 0.0)
        self.assertAlmostEqual(empty_metrics.recall_points, 0.0)
        self.assertAlmostEqual(empty_metrics.false_positive_points, 0.0)
        self.assertAlmostEqual(empty_metrics.timecode_points, 0.0)

        # 2 matches (one with cross-category label), 1 false positive, cost=$0.08, duration=20s
        pred = CutPrediction(
            series=cut.series,
            episode=cut.episode,
            version=cut.version,
            video=cut.video,
            cost_usd=0.08,
            duration_seconds=20.0,
            issues=(
                normalize_predicted_issue(
                    {
                        "time": 10.6,
                        "category": "story",  # Intentionally differs from GT 'continuity'
                        "severity": "critical",
                        "description": "Continuity missing: character had a wet face and is now dry.",
                    },
                    index=0,
                ),
                normalize_predicted_issue(
                    {
                        "time": 25.0,
                        "category": "audio",
                        "severity": "minor",
                        "description": "Remove unnecessary voiceover V.O.",
                    },
                    index=1,
                ),
                normalize_predicted_issue(
                    {
                        "time": 80.0,
                        "category": "visual_defects",
                        "severity": "minor",
                        "description": "Hallucinated extra prop in background.",
                    },
                    index=2,
                ),
            ),
        )
        res = match_cut_predictions(cut, pred)
        metrics = compute_rubric_metrics([res])

        # Recall = 2/4 = 0.5 -> 20.0 / 40 pts; FPR = 1/3 -> Precision = 2/3 -> 16.6667 / 25 pts
        self.assertEqual(metrics.issues_found, 2)
        self.assertEqual(metrics.false_positives, 1)
        self.assertEqual(metrics.missed_notes, 2)
        self.assertAlmostEqual(metrics.recall, 0.5)
        self.assertAlmostEqual(metrics.recall_points, 20.0)
        self.assertAlmostEqual(metrics.false_positive_rate, 1.0 / 3.0)
        self.assertAlmostEqual(metrics.false_positive_points, 25.0 * (2.0 / 3.0))
        # MAE = (0.6 + 0.0) / 2 = 0.3s; Hit-rate = 1.0; Cost & speed both under ideal -> 10.0 pts
        self.assertAlmostEqual(metrics.timecode_mae or 0.0, 0.3)
        self.assertAlmostEqual(metrics.timecode_hit_rate or 0.0, 1.0)
        self.assertAlmostEqual(metrics.cost_speed_points or 0.0, 10.0)
        self.assertAlmostEqual(metrics.available_automated_weight, 85.0)

        by_cat = compute_category_breakdown([res])
        self.assertEqual(sum(c.issues_found for c in by_cat.values()), metrics.issues_found)
        self.assertEqual(sum(c.gt_notes for c in by_cat.values()), metrics.gt_notes)
        self.assertEqual(sum(c.false_positives for c in by_cat.values()), metrics.false_positives)
        self.assertEqual(
            sum(c.predicted_issues for c in by_cat.values()), metrics.predicted_issues
        )
        for cat_m in by_cat.values():
            self.assertGreaterEqual(cat_m.recall, 0.0)
            self.assertLessEqual(cat_m.recall, 1.0)
            self.assertGreaterEqual(cat_m.false_positive_rate, 0.0)
            self.assertLessEqual(cat_m.false_positive_rate, 1.0)

        self.assertAlmostEqual(by_cat[CATEGORY_CONTINUITY].recall, 1.0)
        self.assertAlmostEqual(by_cat[CATEGORY_AUDIO].recall, 1.0)
        self.assertAlmostEqual(by_cat[CATEGORY_STORY].recall, 0.0)
        self.assertAlmostEqual(by_cat[CATEGORY_VISUAL_DEFECTS].false_positive_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
