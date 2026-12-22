"""Cross-cut version progression harness verifying issue reduction from early to clean cuts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from eval.dataset import BenchmarkDataset, CutPrediction, EpisodeRecord, PredictedIssue
from eval.matcher import compute_semantic_similarity, hungarian_max_weight_matching


@dataclass(frozen=True)
class CutIssueSnapshot:
    """Issue counts on a single cut version within an episode."""

    version: int
    video: str
    gt_notes: int
    is_annotated_early: bool
    is_clean_final: bool
    predicted_issues: int
    critical_issues: int
    minor_issues: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "video": self.video,
            "gt_notes": self.gt_notes,
            "is_annotated_early": self.is_annotated_early,
            "is_clean_final": self.is_clean_final,
            "predicted_issues": self.predicted_issues,
            "critical_issues": self.critical_issues,
            "minor_issues": self.minor_issues,
        }


@dataclass(frozen=True)
class EpisodeVersionDiff:
    """Cross-cut verification result for one episode across v1..v5."""

    series: str
    episode: str
    snapshots: tuple[CutIssueSnapshot, ...]
    early_annotated_versions: tuple[int, ...]
    clean_final_versions: tuple[int, ...]
    mean_early_issues: float | None
    mean_clean_final_issues: float | None
    absolute_change: float | None
    relative_reduction: float | None
    early_critical_mean: float | None
    clean_final_critical_mean: float | None
    resolved_issue_count: int | None
    persisting_issue_count: int | None
    status: str
    passed: bool | None
    reason: str

    @property
    def episode_id(self) -> str:
        return f"{self.series}/{self.episode}"

    def trajectory_label(self) -> str:
        """Compact summary string such as 'v1: 14 -> v2: 8 -> v3*: 1 -> v4*: 0' (* = clean cut)."""
        parts: list[str] = []
        for snap in self.snapshots:
            clean_marker = "*" if snap.gt_notes == 0 else ""
            parts.append(f"v{snap.version}{clean_marker}: {snap.predicted_issues}")
        return " -> ".join(parts) if parts else "no cuts evaluated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "series": self.series,
            "episode": self.episode,
            "trajectory": self.trajectory_label(),
            "early_annotated_versions": list(self.early_annotated_versions),
            "clean_final_versions": list(self.clean_final_versions),
            "mean_early_issues": (
                round(self.mean_early_issues, 3) if self.mean_early_issues is not None else None
            ),
            "mean_clean_final_issues": (
                round(self.mean_clean_final_issues, 3)
                if self.mean_clean_final_issues is not None
                else None
            ),
            "absolute_change": (
                round(self.absolute_change, 3) if self.absolute_change is not None else None
            ),
            "relative_reduction": (
                round(self.relative_reduction, 4)
                if self.relative_reduction is not None
                else None
            ),
            "early_critical_mean": (
                round(self.early_critical_mean, 3)
                if self.early_critical_mean is not None
                else None
            ),
            "clean_final_critical_mean": (
                round(self.clean_final_critical_mean, 3)
                if self.clean_final_critical_mean is not None
                else None
            ),
            "resolved_issue_count": self.resolved_issue_count,
            "persisting_issue_count": self.persisting_issue_count,
            "status": self.status,
            "passed": self.passed,
            "reason": self.reason,
            "snapshots": [s.to_dict() for s in self.snapshots],
        }


@dataclass(frozen=True)
class VersionDiffReport:
    """Suite-wide summary of cross-cut issue progression across all episodes."""

    episodes: tuple[EpisodeVersionDiff, ...]
    episodes_checked: int
    episodes_passed: int
    episodes_failed: int
    episodes_skipped: int
    overall_mean_early_issues: float | None
    overall_mean_clean_final_issues: float | None
    overall_relative_reduction: float | None
    passed: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episodes_checked": self.episodes_checked,
            "episodes_passed": self.episodes_passed,
            "episodes_failed": self.episodes_failed,
            "episodes_skipped": self.episodes_skipped,
            "overall_mean_early_issues": (
                round(self.overall_mean_early_issues, 3)
                if self.overall_mean_early_issues is not None
                else None
            ),
            "overall_mean_clean_final_issues": (
                round(self.overall_mean_clean_final_issues, 3)
                if self.overall_mean_clean_final_issues is not None
                else None
            ),
            "overall_relative_reduction": (
                round(self.overall_relative_reduction, 4)
                if self.overall_relative_reduction is not None
                else None
            ),
            "passed": self.passed,
            "episodes": [ep.to_dict() for ep in self.episodes],
        }


def estimate_persisting_issues(
    early_issues: Sequence[PredictedIssue],
    final_issues: Sequence[PredictedIssue],
    *,
    drift_tolerance_seconds: float = 15.0,
    min_similarity: float = 0.28,
) -> tuple[int, int]:
    """Estimate (resolved_count, persisting_count) between an early cut and a later clean cut.

    Because later cuts re-trim or shift scenes, we allow a wider drift window (`±15.0s`)
    paired with semantic similarity to identify persisting vs resolved predicted issues.
    """
    if not early_issues:
        return (0, 0)
    if not final_issues:
        return (len(early_issues), 0)

    weights = [[0.0] * len(final_issues) for _ in range(len(early_issues))]
    for i, e_issue in enumerate(early_issues):
        for j, f_issue in enumerate(final_issues):
            dt = abs(f_issue.time - e_issue.time)
            if dt > drift_tolerance_seconds + 1e-9:
                continue
            sim = compute_semantic_similarity(
                e_issue.description,
                f_issue.description,
                note_category=e_issue.category,
                pred_category=f_issue.category,
            )
            if sim >= min_similarity:
                proximity = max(0.0, 1.0 - dt / max(drift_tolerance_seconds, 1e-6))
                weights[i][j] = 1.0 + sim + 0.1 * proximity

    persisting_pairs = hungarian_max_weight_matching(weights)
    persisting = len(persisting_pairs)
    resolved = max(0, len(early_issues) - persisting)
    return (resolved, persisting)


def evaluate_episode_version_diff(
    episode: EpisodeRecord,
    predictions: Mapping[tuple[str, str, int], CutPrediction],
    *,
    early_versions: Sequence[int] = (1, 2),
    final_versions: Sequence[int] = (3, 4, 5),
) -> EpisodeVersionDiff:
    """Verify that predicted issues on annotated early cuts (v1/v2) decrease on clean cuts (v3-v5)."""
    early_set = set(early_versions)
    final_set = set(final_versions)

    snapshots: list[CutIssueSnapshot] = []
    early_snaps: list[CutIssueSnapshot] = []
    clean_final_snaps: list[CutIssueSnapshot] = []
    evaluated_preds_by_ver: dict[int, CutPrediction] = {}

    has_any_clean_final_in_gt = any(
        cut.version in final_set and cut.is_clean_cut for cut in episode.versions
    )
    has_any_annotated_early_in_gt = any(
        cut.version in early_set and cut.is_annotated for cut in episode.versions
    )

    for cut in episode.versions:
        pred = predictions.get(cut.key)
        if pred is None:
            continue
        evaluated_preds_by_ver[cut.version] = pred
        crit_count = sum(1 for issue in pred.issues if issue.severity == "critical")
        minor_count = len(pred.issues) - crit_count
        is_early = (cut.version in early_set) and cut.is_annotated
        is_clean_final = (cut.version in final_set) and cut.is_clean_cut

        snap = CutIssueSnapshot(
            version=cut.version,
            video=cut.video,
            gt_notes=len(cut.notes),
            is_annotated_early=is_early,
            is_clean_final=is_clean_final,
            predicted_issues=len(pred.issues),
            critical_issues=crit_count,
            minor_issues=minor_count,
        )
        snapshots.append(snap)
        if is_early:
            early_snaps.append(snap)
        if is_clean_final:
            clean_final_snaps.append(snap)

    early_vers = tuple(s.version for s in early_snaps)
    clean_vers = tuple(s.version for s in clean_final_snaps)

    if not early_snaps or not clean_final_snaps:
        if not has_any_clean_final_in_gt:
            reason = "Skipped: episode has no 0-note clean cuts in v3-v5"
        elif not has_any_annotated_early_in_gt:
            reason = "Skipped: episode has no annotated early cuts in v1/v2"
        else:
            reason = "Skipped: predictions missing for either annotated early (v1/v2) or clean final (v3-v5) cuts"
        return EpisodeVersionDiff(
            series=episode.series,
            episode=episode.episode,
            snapshots=tuple(snapshots),
            early_annotated_versions=early_vers,
            clean_final_versions=clean_vers,
            mean_early_issues=sum(s.predicted_issues for s in early_snaps) / len(early_snaps)
            if early_snaps
            else None,
            mean_clean_final_issues=(
                sum(s.predicted_issues for s in clean_final_snaps) / len(clean_final_snaps)
                if clean_final_snaps
                else None
            ),
            absolute_change=None,
            relative_reduction=None,
            early_critical_mean=(
                sum(s.critical_issues for s in early_snaps) / len(early_snaps)
                if early_snaps
                else None
            ),
            clean_final_critical_mean=(
                sum(s.critical_issues for s in clean_final_snaps) / len(clean_final_snaps)
                if clean_final_snaps
                else None
            ),
            resolved_issue_count=None,
            persisting_issue_count=None,
            status="skipped",
            passed=None,
            reason=reason,
        )

    mean_early = sum(s.predicted_issues for s in early_snaps) / len(early_snaps)
    mean_final = sum(s.predicted_issues for s in clean_final_snaps) / len(clean_final_snaps)
    abs_change = mean_final - mean_early
    rel_reduction = ((mean_early - mean_final) / mean_early) if mean_early > 0.0 else 0.0

    early_crit_mean = sum(s.critical_issues for s in early_snaps) / len(early_snaps)
    final_crit_mean = sum(s.critical_issues for s in clean_final_snaps) / len(clean_final_snaps)

    # Compare the highest-issue (or first) annotated early cut to the latest evaluated clean final cut
    ref_early_pred = evaluated_preds_by_ver[early_snaps[0].version]
    ref_final_pred = evaluated_preds_by_ver[clean_final_snaps[-1].version]
    resolved_cnt, persisting_cnt = estimate_persisting_issues(
        ref_early_pred.issues, ref_final_pred.issues
    )

    # Strict decrease requirement: clean final cuts must have strictly fewer issues than annotated early cuts
    passed = (mean_early > 0.0) and (mean_final < mean_early)
    if passed:
        status = "passed"
        reason = (
            f"Issues decreased from {mean_early:.1f} (v1/v2 annotated) "
            f"to {mean_final:.1f} (v3-v5 clean), -{rel_reduction * 100.0:.1f}%"
        )
    elif mean_early == 0.0 and mean_final == 0.0:
        status = "failed"
        reason = "No issues detected on annotated early cuts (0.0 -> 0.0; expected >0 on v1/v2)"
    else:
        status = "failed"
        reason = (
            f"Issues did not decrease on clean final cuts: "
            f"{mean_early:.1f} (v1/v2 annotated) -> {mean_final:.1f} (v3-v5 clean)"
        )

    return EpisodeVersionDiff(
        series=episode.series,
        episode=episode.episode,
        snapshots=tuple(snapshots),
        early_annotated_versions=early_vers,
        clean_final_versions=clean_vers,
        mean_early_issues=mean_early,
        mean_clean_final_issues=mean_final,
        absolute_change=abs_change,
        relative_reduction=rel_reduction,
        early_critical_mean=early_crit_mean,
        clean_final_critical_mean=final_crit_mean,
        resolved_issue_count=resolved_cnt,
        persisting_issue_count=persisting_cnt,
        status=status,
        passed=passed,
        reason=reason,
    )


def evaluate_dataset_version_diff(
    dataset: BenchmarkDataset,
    predictions: Mapping[tuple[str, str, int], CutPrediction],
    *,
    early_versions: Sequence[int] = (1, 2),
    final_versions: Sequence[int] = (3, 4, 5),
) -> VersionDiffReport:
    """Run cross-cut version progression verification across all episodes in the dataset."""
    ep_diffs = tuple(
        evaluate_episode_version_diff(
            ep,
            predictions,
            early_versions=early_versions,
            final_versions=final_versions,
        )
        for ep in dataset.episodes
    )

    checked = [d for d in ep_diffs if d.passed is not None]
    passed_eps = [d for d in checked if d.passed is True]
    failed_eps = [d for d in checked if d.passed is False]
    skipped_eps = [d for d in ep_diffs if d.passed is None]

    if checked:
        overall_early = sum(
            d.mean_early_issues for d in checked if d.mean_early_issues is not None
        ) / len(checked)
        overall_final = sum(
            d.mean_clean_final_issues for d in checked if d.mean_clean_final_issues is not None
        ) / len(checked)
        overall_red = (
            (overall_early - overall_final) / overall_early if overall_early > 0.0 else 0.0
        )
        suite_passed: bool | None = len(failed_eps) == 0
    else:
        overall_early = None
        overall_final = None
        overall_red = None
        suite_passed = None

    return VersionDiffReport(
        episodes=ep_diffs,
        episodes_checked=len(checked),
        episodes_passed=len(passed_eps),
        episodes_failed=len(failed_eps),
        episodes_skipped=len(skipped_eps),
        overall_mean_early_issues=overall_early,
        overall_mean_clean_final_issues=overall_final,
        overall_relative_reduction=overall_red,
        passed=suite_passed,
    )
