"""Concise 1-page Markdown scorecard and JSON report generator for benchmark runs."""

from __future__ import annotations

import json
from typing import Sequence

from eval.matcher import (
    BASELINE_RECALL,
    WEIGHT_APPROACH,
    WEIGHT_COST_SPEED,
    WEIGHT_FALSE_POSITIVES,
    WEIGHT_ISSUES_FOUND,
    WEIGHT_TIMECODES,
)
from eval.runner import BenchmarkRunResult


def _fmt_pct(value: float | None, *, has_denom: bool = True) -> str:
    if value is None or not has_denom:
        return "N/A"
    return f"{value * 100.0:.1f}%"


def _fmt_sec(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.2f}s"


def _fmt_cost(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"${value:.4f}"


def _truncate(text: str, max_len: int = 84) -> str:
    cleaned = text.replace("|", "/").replace("\n", " ").strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def generate_markdown_scorecard(
    result: BenchmarkRunResult,
    *,
    title: str = "AI Episode Reviewer — Accuracy & Rubric Scorecard",
    max_diagnostic_samples: int = 3,
) -> str:
    """Render a concise Markdown scorecard suitable for a 1-page accuracy write-up."""
    m = result.overall_metrics
    tol = result.config.time_tolerance_seconds
    tight_tol = result.config.tight_time_tolerance_seconds

    delta_pp = m.recall_vs_baseline_delta * 100.0
    delta_sign = "+" if delta_pp >= 0.0 else ""
    baseline_str = (
        f"{_fmt_pct(m.recall, has_denom=m.has_ground_truth)} "
        f"({m.issues_found}/{m.gt_notes}; {delta_sign}{delta_pp:.1f} pp vs {BASELINE_RECALL * 100:.0f}% baseline)"
        if m.has_ground_truth
        else "N/A (0 GT notes)"
    )

    fpr_str = (
        f"{_fmt_pct(m.false_positive_rate)} ({m.false_positives}/{m.predicted_issues} FP; "
        f"{_fmt_pct(m.precision)} precision)"
        if m.predicted_issues > 0
        else "0.0% (0/0 predicted)"
    )

    tc_str = (
        f"MAE {_fmt_sec(m.timecode_mae)}, Hit ±{tol:.1f}s: {_fmt_pct(m.timecode_hit_rate)} "
        f"(±{tight_tol:.1f}s: {_fmt_pct(m.timecode_tight_hit_rate)})"
        if m.issues_found > 0
        else "N/A (0 matched)"
    )

    if m.mean_cost_usd is not None or m.mean_duration_seconds is not None:
        cs_parts: list[str] = []
        if m.mean_cost_usd is not None:
            cs_parts.append(f"{_fmt_cost(m.mean_cost_usd)}/cut")
        if m.mean_duration_seconds is not None:
            cs_parts.append(f"{m.mean_duration_seconds:.1f}s/cut")
        cs_str = ", ".join(cs_parts)
        cs_pts_str = (
            f"{m.cost_speed_points:.1f} / {WEIGHT_COST_SPEED:.0f}"
            if m.cost_speed_points is not None
            else "N/A"
        )
    else:
        cs_str = "N/A (precomputed predictions; no telemetry)"
        cs_pts_str = "N/A"

    lines: list[str] = [
        f"# {title}",
        "",
        (
            f"**Dataset:** {len(result.by_episode)}/{result.dataset.total_episodes} episodes | "
            f"{len(result.annotated_cut_results)} annotated cuts ({m.gt_notes} strategist notes) | "
            f"{len(result.cut_results)} total cuts evaluated | "
            f"**Matching:** bipartite ±{tol:.1f}s / same-shot (min sim {result.config.min_similarity:.2f}"
            f"{', LLM judge' if result.config.llm_judge is not None else ''})"
        ),
        "",
        "## 1. Rubric Summary (`AI_Episode_Reviewer_Test_Task.pdf`)",
        "",
        "| Rubric Area | Weight | Measured Result | Score |",
        "|---|---:|---|---:|",
        f"| **Issues Found (Recall)** | {WEIGHT_ISSUES_FOUND:.0f}% | {baseline_str} | {m.recall_points:.1f} / {WEIGHT_ISSUES_FOUND:.0f} |",
        f"| **False Positives (FPR)** | {WEIGHT_FALSE_POSITIVES:.0f}% | {fpr_str} | {m.false_positive_points:.1f} / {WEIGHT_FALSE_POSITIVES:.0f} |",
        f"| **Timecodes (MAE & Hit-Rate)** | {WEIGHT_TIMECODES:.0f}% | {tc_str} | {m.timecode_points:.1f} / {WEIGHT_TIMECODES:.0f} |",
        f"| **Cost & Speed** | {WEIGHT_COST_SPEED:.0f}% | {cs_str} | {cs_pts_str} |",
        f"| **Approach (Architecture)** | {WEIGHT_APPROACH:.0f}% | *Qualitative assessment in write-up* | — |",
        (
            f"| **Automated Total** | **{m.available_automated_weight:.0f}%** | "
            f"**F1: {_fmt_pct(m.f1)}** | "
            f"**{m.total_automated_points:.1f} / {m.available_automated_weight:.0f} "
            f"({_fmt_pct(m.normalized_automated_score)})** |"
        ),
        "",
        "## 2. Breakdown by Episode",
        "",
        "| Episode | Cuts | GT Notes | Found | Recall | Preds | FP | FPR | Time MAE | Hit ±3s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for ep_eval in result.by_episode:
        em = ep_eval.metrics
        lines.append(
            f"| {ep_eval.series} — {ep_eval.episode} | {em.cuts_evaluated} | {em.gt_notes} | "
            f"{em.issues_found} | {_fmt_pct(em.recall, has_denom=em.has_ground_truth)} | "
            f"{em.predicted_issues} | {em.false_positives} | "
            f"{_fmt_pct(em.false_positive_rate, has_denom=em.predicted_issues > 0)} | "
            f"{_fmt_sec(em.timecode_mae)} | {_fmt_pct(em.timecode_hit_rate)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Breakdown by Category",
            "",
            "| Category | Tier | GT Notes | Found | Recall | Predicted | FP | FPR | Time MAE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for cm in result.by_category.values():
        if cm.gt_notes == 0 and cm.predicted_issues == 0:
            continue
        tier_label = "Core" if cm.is_core else "Additional (+)"
        lines.append(
            f"| {cm.label} | {tier_label} | {cm.gt_notes} | {cm.issues_found} | "
            f"{_fmt_pct(cm.recall, has_denom=cm.has_ground_truth)} | {cm.predicted_issues} | "
            f"{cm.false_positives} | "
            f"{_fmt_pct(cm.false_positive_rate, has_denom=cm.predicted_issues > 0)} | "
            f"{_fmt_sec(cm.timecode_mae)} |"
        )

    vd = result.version_diff
    lines.extend(
        [
            "",
            "## 4. Cross-Cut Version Progression (`v1/v2` Annotated -> `v3–v5` Clean)",
            "",
        ]
    )

    if vd.passed is True:
        vd_badge = "PASS"
    elif vd.passed is False:
        vd_badge = "FAIL"
    else:
        vd_badge = "N/A"

    if vd.episodes_checked > 0 and vd.overall_mean_early_issues is not None and vd.overall_mean_clean_final_issues is not None:
        red_pct = (vd.overall_relative_reduction or 0.0) * 100.0
        lines.append(
            f"**Status: {vd_badge}** ({vd.episodes_passed}/{vd.episodes_checked} eligible episodes decreased; "
            f"mean issues {vd.overall_mean_early_issues:.1f} -> {vd.overall_mean_clean_final_issues:.1f}, "
            f"-{red_pct:.1f}% reduction; `*` denotes 0-note clean cuts)"
        )
    else:
        lines.append(
            f"**Status: {vd_badge}** (0 episodes had predictions across both annotated early `v1/v2` and clean `v3–v5` cuts)"
        )

    lines.extend(
        [
            "",
            "| Episode | Cut Trajectory (`*` = clean cut) | Early Mean | Clean Mean | Change | Check |",
            "|---|---|---:|---:|---:|---|",
        ]
    )

    for ep_vd in vd.episodes:
        early_s = f"{ep_vd.mean_early_issues:.1f}" if ep_vd.mean_early_issues is not None else "—"
        clean_s = (
            f"{ep_vd.mean_clean_final_issues:.1f}"
            if ep_vd.mean_clean_final_issues is not None
            else "—"
        )
        if ep_vd.relative_reduction is not None and ep_vd.mean_early_issues:
            chg_s = f"{-ep_vd.relative_reduction * 100.0:+.1f}%"
        elif ep_vd.absolute_change is not None:
            chg_s = f"{ep_vd.absolute_change:+.1f}"
        else:
            chg_s = "—"
        chk_s = "PASS" if ep_vd.passed is True else ("FAIL" if ep_vd.passed is False else "SKIP")
        lines.append(
            f"| {ep_vd.series} — {ep_vd.episode} | `{ep_vd.trajectory_label()}` | "
            f"{early_s} | {clean_s} | {chg_s} | {chk_s} |"
        )

    # Concise diagnostic sample of missed notes & false positives for the 1-page write-up
    missed_notes = [
        n for cut_res in result.annotated_cut_results for n in cut_res.unmatched_notes
    ]
    false_positives = [
        (cut_res, p)
        for cut_res in result.annotated_cut_results
        for p in cut_res.unmatched_predictions
    ]

    if max_diagnostic_samples > 0 and (missed_notes or false_positives):
        lines.extend(["", "## 5. Key Error Snapshot", ""])
        if missed_notes:
            sample_fn: Sequence[str] = [
                f"`{n.series} {n.episode} v{n.version} @{n.timecode}` ({n.category}): {_truncate(n.combined_text)}"
                for n in missed_notes[:max_diagnostic_samples]
            ]
            lines.append(f"- **Sample Missed Notes ({len(missed_notes)} total):** " + "; ".join(sample_fn))
        if false_positives:
            sample_fp: Sequence[str] = [
                f"`{cr.series} {cr.episode} v{cr.version} @{p.timecode}` ({p.category}): {_truncate(p.description)}"
                for cr, p in false_positives[:max_diagnostic_samples]
            ]
            lines.append(
                f"- **Sample False Positives ({len(false_positives)} total):** "
                + "; ".join(sample_fp)
            )

    lines.append("")
    return "\n".join(lines)


def format_json_report(result: BenchmarkRunResult, *, indent: int = 2) -> str:
    """Serialize full benchmark evaluation output as formatted JSON."""
    return json.dumps(result.to_dict(), indent=indent, ensure_ascii=False) + "\n"
