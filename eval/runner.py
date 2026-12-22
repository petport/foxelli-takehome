"""Evaluation runner supporting precomputed JSONs, shell commands, Python callables, and reviewer.cli."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from eval.dataset import (
    BenchmarkDataset,
    CutPrediction,
    CutVersion,
    EpisodeRecord,
    load_dataset,
    load_predictions,
    parse_cut_prediction_payload,
    parse_version_number,
)
from eval.matcher import (
    CategoryMetrics,
    CutMatchResult,
    EpisodeEvaluation,
    MatchConfig,
    RubricMetrics,
    ShotSpan,
    compute_category_breakdown,
    compute_rubric_metrics,
    match_cut_predictions,
)
from eval.version_diff import VersionDiffReport, evaluate_dataset_version_diff

_REVIEWER_CLI_CANDIDATE_FUNCS: tuple[str, ...] = (
    "review_video",
    "review_episode",
    "review",
    "analyze_video",
    "analyze",
    "run_review",
)


@dataclass(frozen=True)
class BenchmarkRunResult:
    """Complete evaluation results across dataset episodes, categories, and cross-cut versions."""

    dataset: BenchmarkDataset
    config: MatchConfig
    predictions: Mapping[tuple[str, str, int], CutPrediction]
    cut_results: tuple[CutMatchResult, ...]
    annotated_cut_results: tuple[CutMatchResult, ...]
    overall_metrics: RubricMetrics
    all_cuts_metrics: RubricMetrics
    by_category: Mapping[str, CategoryMetrics]
    by_episode: tuple[EpisodeEvaluation, ...]
    version_diff: VersionDiffReport
    include_unannotated_in_rubric: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": {
                "root_dir": str(self.dataset.root_dir),
                "total_episodes": self.dataset.total_episodes,
                "total_cuts": self.dataset.total_cuts,
                "total_notes": self.dataset.total_notes,
                "evaluated_cuts": len(self.cut_results),
                "annotated_cuts_evaluated": len(self.annotated_cut_results),
            },
            "config": {
                "time_tolerance_seconds": self.config.time_tolerance_seconds,
                "tight_time_tolerance_seconds": self.config.tight_time_tolerance_seconds,
                "enable_same_shot": self.config.enable_same_shot,
                "min_similarity": self.config.min_similarity,
                "llm_judge_enabled": self.config.llm_judge is not None,
                "include_unannotated_in_rubric": self.include_unannotated_in_rubric,
            },
            "overall_metrics": self.overall_metrics.to_dict(),
            "all_cuts_metrics": self.all_cuts_metrics.to_dict(),
            "by_category": {cat: cm.to_dict() for cat, cm in self.by_category.items()},
            "by_episode": [ep.to_dict() for ep in self.by_episode],
            "version_diff": self.version_diff.to_dict(),
        }


def resolve_callable(dotted_path: str) -> Callable[..., Any]:
    """Import and return a Python callable specified as 'pkg.module:func' or 'pkg.module.func'."""
    if ":" in dotted_path:
        mod_name, attr_path = dotted_path.split(":", 1)
    elif "." in dotted_path:
        mod_name, attr_path = dotted_path.rsplit(".", 1)
    else:
        raise ValueError(
            f"Callable path must look like 'module:function' or 'module.function', got {dotted_path!r}"
        )

    module = importlib.import_module(mod_name)
    target: Any = module
    for part in attr_path.split("."):
        target = getattr(target, part)
    if inspect.isclass(target):
        instance = target()
        for method_name in ("run", "review_episode", "review_video", "analyze", "review"):
            method = getattr(instance, method_name, None)
            if callable(method):
                return method
        raise TypeError(
            f"Resolved class {dotted_path!r} does not expose a supported review method"
        )
    if not callable(target):
        raise TypeError(f"Resolved object {dotted_path!r} is not callable")
    return target


def discover_reviewer_cli() -> tuple[Callable[..., Any] | None, list[str] | None]:
    """Detect `reviewer.cli` when present in the workspace/environment.

    Returns ``(callable_fn, subprocess_cmd_template)`` where at most one is populated,
    or ``(None, None)`` if `reviewer.cli` is not installed/present.
    """
    try:
        spec = importlib.util.find_spec("reviewer.cli")
    except (ModuleNotFoundError, ValueError):
        spec = None

    if spec is None:
        return (None, None)

    try:
        mod = importlib.import_module("reviewer.cli")
        for fn_name in _REVIEWER_CLI_CANDIDATE_FUNCS:
            candidate = getattr(mod, fn_name, None)
            if callable(candidate):
                return (candidate, None)
    except Exception:
        # Module exists as a CLI script (e.g. requires CLI args at import or only defines main)
        pass

    return (None, [sys.executable, "-m", "reviewer.cli", "{video}"])


def _extract_json_from_stdout(stdout_text: str) -> Any:
    """Parse JSON from command stdout, tolerating leading log lines before the JSON payload."""
    stripped = stdout_text.strip()
    if not stripped:
        raise ValueError("Reviewer command produced empty stdout and no output JSON file")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Fallback: scan from the last '{' or '[' backwards/forwards using JSONDecoder
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch in ("{", "["):
            try:
                obj, end = decoder.raw_decode(stripped[idx:])
                if not stripped[idx + end :].strip():
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON prediction output from command stdout: {stripped[:240]!r}")


def invoke_reviewer_callable(
    reviewer_fn: Callable[..., Any],
    cut: CutVersion,
    *,
    episode: EpisodeRecord | None = None,
) -> CutPrediction:
    """Invoke a Python review callable on a cut and normalize its output into a CutPrediction."""
    kwargs: dict[str, Any] = {}
    try:
        sig = inspect.signature(reviewer_fn)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        optional_context = {
            "cut": cut,
            "episode": episode,
            "series": cut.series,
            "episode_name": cut.episode,
            "version": cut.version,
        }
        for key, val in optional_context.items():
            if key in params:
                kwargs[key] = val
        if accepts_var_kw:
            kwargs["cut"] = cut
    except (TypeError, ValueError):
        kwargs = {}

    t0 = time.perf_counter()
    raw_output = reviewer_fn(cut.video_path, **kwargs)
    if inspect.isawaitable(raw_output):
        raw_output = asyncio.run(raw_output)
    elapsed = time.perf_counter() - t0

    if isinstance(raw_output, CutPrediction):
        if raw_output.duration_seconds is not None:
            return raw_output
        return CutPrediction(
            series=raw_output.series or cut.series,
            episode=raw_output.episode or cut.episode,
            version=raw_output.version,
            video=raw_output.video or cut.video,
            issues=raw_output.issues,
            cost_usd=raw_output.cost_usd,
            duration_seconds=elapsed,
            metadata=raw_output.metadata,
        )

    if isinstance(raw_output, str):
        payload = json.loads(raw_output)
    elif hasattr(raw_output, "model_dump") and callable(raw_output.model_dump):
        payload = raw_output.model_dump()
    elif hasattr(raw_output, "to_dict") and callable(raw_output.to_dict):
        payload = raw_output.to_dict()
    else:
        payload = raw_output

    return parse_cut_prediction_payload(
        payload,
        series=cut.series,
        episode=cut.episode,
        version=cut.version,
        video=cut.video,
        default_duration_seconds=elapsed,
    )


def invoke_reviewer_command(
    command: str | Sequence[str],
    cut: CutVersion,
    *,
    episode: EpisodeRecord | None = None,
    timeout_seconds: float = 600.0,
    require_video_exists: bool = True,
) -> CutPrediction:
    """Invoke an external CLI review command on a cut and normalize its JSON output."""
    if require_video_exists and not cut.video_exists:
        raise FileNotFoundError(
            f"Cannot invoke review command on missing video file: {cut.video_path}. "
            "Provide --video-root pointing to the .mp4 files or evaluate precomputed --predictions."
        )

    if isinstance(command, str):
        tokens = shlex.split(command)
    else:
        tokens = [str(tok) for tok in command]
    if not tokens:
        raise ValueError("Review command cannot be empty")

    ep_dir = str(episode.episode_dir) if episode is not None else str(cut.video_path.parent)
    series_dir = str(Path(ep_dir).parent)

    with tempfile.TemporaryDirectory(prefix="eval_review_") as tmp_dir:
        out_json = Path(tmp_dir) / "prediction.json"
        uses_video_placeholder = any(
            "{video}" in tok or "{video_path}" in tok for tok in tokens
        )
        uses_output_placeholder = any(
            "{output}" in tok or "{output_json}" in tok for tok in tokens
        )

        substitutions = {
            "video": str(cut.video_path),
            "video_path": str(cut.video_path),
            "output": str(out_json),
            "output_json": str(out_json),
            "series": cut.series,
            "episode": cut.episode,
            "version": str(cut.version),
            "episode_dir": ep_dir,
            "series_dir": series_dir,
        }
        cmd_args = [tok.format(**substitutions) for tok in tokens]
        if not uses_video_placeholder:
            cmd_args.append(str(cut.video_path))

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd_args,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        elapsed = time.perf_counter() - t0

        if proc.returncode != 0:
            stderr_snip = (proc.stderr or proc.stdout or "").strip()[:400]
            raise RuntimeError(
                f"Reviewer command exited with code {proc.returncode} on {cut.cut_id}: {stderr_snip}"
            )

        if uses_output_placeholder and out_json.is_file():
            payload = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            payload = _extract_json_from_stdout(proc.stdout)

    return parse_cut_prediction_payload(
        payload,
        series=cut.series,
        episode=cut.episode,
        version=cut.version,
        video=cut.video,
        default_duration_seconds=elapsed,
    )


def filter_cuts(
    dataset: BenchmarkDataset,
    *,
    series: str | None = None,
    episode: str | None = None,
    version: int | str | None = None,
    annotated_only: bool = False,
) -> list[tuple[EpisodeRecord, CutVersion]]:
    """Select target cuts from the dataset matching optional series/episode/version filters."""
    ver_num = parse_version_number(version) if version is not None else None
    s_norm = series.strip().lower() if series else None
    e_norm = episode.strip().lower() if episode else None

    selected: list[tuple[EpisodeRecord, CutVersion]] = []
    for ep in dataset.episodes:
        if s_norm and ep.series.lower() != s_norm:
            continue
        if e_norm and ep.episode.lower() != e_norm:
            continue
        for cut in ep.versions:
            if ver_num is not None and cut.version != ver_num:
                continue
            if annotated_only and not cut.is_annotated:
                continue
            selected.append((ep, cut))
    return selected


def run_benchmark(
    dataset: BenchmarkDataset | None = None,
    *,
    examples_dir: str | Path = "microdrama-review-examples",
    video_root: str | Path | None = None,
    predictions: str | Path | Mapping[Any, Any] | Sequence[Any] | None = None,
    reviewer_callable: Callable[..., Any] | str | None = None,
    review_command: str | Sequence[str] | None = None,
    series_filter: str | None = None,
    episode_filter: str | None = None,
    version_filter: int | str | None = None,
    annotated_only_live: bool = False,
    include_unannotated_in_rubric: bool = False,
    shots_by_cut: Mapping[tuple[str, str, int], Sequence[ShotSpan]] | None = None,
    config: MatchConfig | None = None,
    require_video_exists_for_command: bool = True,
) -> BenchmarkRunResult:
    """Execute the full strategist-note evaluation and cross-cut version-diff benchmark."""
    ds = dataset if dataset is not None else load_dataset(examples_dir, video_root=video_root)
    cfg = config or MatchConfig()

    target_pairs = filter_cuts(
        ds,
        series=series_filter,
        episode=episode_filter,
        version=version_filter,
        annotated_only=False,
    )
    if not target_pairs:
        raise ValueError("No dataset cuts matched the provided series/episode/version filters")

    default_cut: tuple[str, str, int] | None = (
        target_pairs[0][1].key if len(target_pairs) == 1 else None
    )

    resolved_preds: dict[tuple[str, str, int], CutPrediction] = {}

    if predictions is not None:
        if (
            isinstance(predictions, Mapping)
            and predictions
            and all(
                isinstance(k, tuple) and len(k) == 3 and isinstance(v, CutPrediction)
                for k, v in predictions.items()
            )
        ):
            resolved_preds = dict(predictions)  # type: ignore[arg-type]
        else:
            resolved_preds = load_predictions(predictions, dataset=ds, default_cut=default_cut)
    else:
        fn: Callable[..., Any] | None = None
        cmd: str | Sequence[str] | None = review_command
        if reviewer_callable is not None:
            fn = (
                resolve_callable(reviewer_callable)
                if isinstance(reviewer_callable, str)
                else reviewer_callable
            )
        elif cmd is None:
            fn, auto_cmd = discover_reviewer_cli()
            cmd = auto_cmd
            if fn is None and cmd is None:
                raise ValueError(
                    "No prediction source provided (pass `predictions`, `reviewer_callable`, "
                    "`review_command`, or ensure `reviewer.cli` is importable)"
                )

        live_pairs = (
            [(ep, cut) for ep, cut in target_pairs if cut.is_annotated]
            if annotated_only_live
            else target_pairs
        )
        for ep, cut in live_pairs:
            if fn is not None:
                resolved_preds[cut.key] = invoke_reviewer_callable(fn, cut, episode=ep)
            elif cmd is not None:
                resolved_preds[cut.key] = invoke_reviewer_command(
                    cmd,
                    cut,
                    episode=ep,
                    require_video_exists=require_video_exists_for_command,
                )

    # Evaluate every target cut that has predictions (or all annotated target cuts if precomputed)
    cut_results: list[CutMatchResult] = []
    results_by_ep: dict[tuple[str, str], list[CutMatchResult]] = {}

    for ep, cut in target_pairs:
        pred = resolved_preds.get(cut.key)
        if pred is None:
            # If precomputed predictions omitted unannotated clean cuts, skip them gracefully;
            # if an annotated cut in the filtered scope was omitted when other cuts of the suite exist,
            # only evaluate cuts present in resolved_preds unless resolved_preds is completely empty.
            continue

        cut_shots = shots_by_cut.get(cut.key) if shots_by_cut else None
        match_res = match_cut_predictions(cut, pred, config=cfg, shots=cut_shots)
        cut_results.append(match_res)
        results_by_ep.setdefault(ep.key, []).append(match_res)

    annotated_results = [r for r in cut_results if r.is_annotated]
    rubric_pool = cut_results if include_unannotated_in_rubric else (annotated_results or cut_results)

    overall_metrics = compute_rubric_metrics(rubric_pool, config=cfg)
    all_cuts_metrics = compute_rubric_metrics(cut_results, config=cfg)
    by_category = compute_category_breakdown(rubric_pool, config=cfg)

    episode_evals: list[EpisodeEvaluation] = []
    selected_ep_keys = {ep.key for ep, _ in target_pairs}
    for ep in ds.episodes:
        if ep.key not in selected_ep_keys:
            continue
        ep_cut_res = results_by_ep.get(ep.key, [])
        if not ep_cut_res:
            continue
        ep_annot = [r for r in ep_cut_res if r.is_annotated]
        ep_pool = ep_cut_res if include_unannotated_in_rubric else (ep_annot or ep_cut_res)
        episode_evals.append(
            EpisodeEvaluation(
                series=ep.series,
                episode=ep.episode,
                cut_results=tuple(ep_cut_res),
                metrics=compute_rubric_metrics(ep_pool, config=cfg),
                by_category=compute_category_breakdown(ep_pool, config=cfg),
            )
        )

    filtered_ds = BenchmarkDataset(
        root_dir=ds.root_dir,
        episodes=tuple(ep for ep in ds.episodes if ep.key in selected_ep_keys),
    )
    version_diff = evaluate_dataset_version_diff(filtered_ds, resolved_preds)

    return BenchmarkRunResult(
        dataset=filtered_ds,
        config=cfg,
        predictions=resolved_preds,
        cut_results=tuple(cut_results),
        annotated_cut_results=tuple(annotated_results),
        overall_metrics=overall_metrics,
        all_cuts_metrics=all_cuts_metrics,
        by_category=by_category,
        by_episode=tuple(episode_evals),
        version_diff=version_diff,
        include_unannotated_in_rubric=include_unannotated_in_rubric,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval.runner",
        description="Evaluate AI microdrama review predictions against strategist ground-truth notes.",
    )
    parser.add_argument(
        "--examples-dir",
        default="microdrama-review-examples",
        help="Path to microdrama-review-examples directory (default: microdrama-review-examples)",
    )
    parser.add_argument(
        "--video-root",
        default=None,
        help="Optional fallback root containing <Series>/<Episode>/v*.mp4 files",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--predictions",
        "-p",
        default=None,
        help="Path to precomputed prediction JSON file or directory",
    )
    source_group.add_argument(
        "--command",
        "-c",
        default=None,
        help="Reviewer CLI command template (supports {video}, {output}, {series}, {episode}, {version})",
    )
    source_group.add_argument(
        "--callable",
        dest="callable_path",
        default=None,
        help="Python reviewer callable as 'module.path:function'",
    )
    parser.add_argument("--series", default=None, help="Filter evaluation to a single series name")
    parser.add_argument("--episode", default=None, help="Filter evaluation to a single episode name")
    parser.add_argument("--version", default=None, help="Filter evaluation to a single cut (e.g. v1)")
    parser.add_argument(
        "--annotated-only",
        action="store_true",
        help="When running a live command/callable, only invoke on cuts that have strategist notes",
    )
    parser.add_argument(
        "--include-unannotated-in-rubric",
        action="store_true",
        help="Include predictions on 0-note clean cuts in False Positive Rate rubric denominator",
    )
    parser.add_argument(
        "--time-tolerance",
        type=float,
        default=3.0,
        help="Timecode matching window in seconds (default: 3.0)",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.24,
        help="Minimum semantic similarity score [0..1] required to match (default: 0.24)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Write Markdown scorecard report to this path (prints to stdout when omitted)",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        help="Optional path to write full JSON evaluation details",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from eval.report import format_json_report, generate_markdown_scorecard

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = MatchConfig(
        time_tolerance_seconds=args.time_tolerance,
        min_similarity=args.min_similarity,
    )
    result = run_benchmark(
        examples_dir=args.examples_dir,
        video_root=args.video_root,
        predictions=args.predictions,
        reviewer_callable=args.callable_path,
        review_command=args.command,
        series_filter=args.series,
        episode_filter=args.episode,
        version_filter=args.version,
        annotated_only_live=args.annotated_only,
        include_unannotated_in_rubric=args.include_unannotated_in_rubric,
        config=cfg,
    )

    markdown = generate_markdown_scorecard(result)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)
        if not markdown.endswith("\n"):
            sys.stdout.write("\n")

    if args.json_output:
        json_path = Path(args.json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(format_json_report(result), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
