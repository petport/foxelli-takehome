#!/usr/bin/env python3
"""Execute real video decomposition & review benchmarking on microdrama-review-examples/.

Runs `EpisodeReviewPipeline` across the example episode MP4 cuts, feeds both the
review predictions and extracted real shot boundaries (`ShotSpan`) into `eval.runner`,
and emits empirical recall, false-positive, timecode, version-diff, and latency/cost
reports in JSON and Markdown formats.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.dataset import BenchmarkDataset, CutPrediction, load_dataset, parse_cut_prediction_payload
from eval.matcher import GeminiLLMJudge, MatchConfig, ShotSpan
from eval.report import generate_markdown_scorecard
from eval.runner import filter_cuts, run_benchmark
from reviewer.env import load_dotenv_if_present
from reviewer.pipeline import EpisodeReviewPipeline, PipelineConfig


def auto_discover_video_root(examples_dir: Path) -> Path:
    """Locate the directory containing the example `.mp4` cuts (supporting git worktrees)."""
    resolved = examples_dir.resolve()
    if any(resolved.glob("*/*/*.mp4")):
        return resolved

    # Walk ancestor directories (e.g. main repository root outside `.harvester/worktrees/<branch>`)
    for ancestor in REPO_ROOT.resolve().parents:
        candidate = ancestor / examples_dir.name
        if candidate.is_dir() and any(candidate.glob("*/*/*.mp4")):
            return candidate.resolve()

    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/run_benchmark_report.py",
        description="Run real video decomposition and strategist-note benchmark on microdrama-review-examples/.",
    )
    parser.add_argument(
        "--examples-dir",
        default=str(REPO_ROOT / "microdrama-review-examples"),
        help="Path to microdrama-review-examples directory containing notes.json files.",
    )
    parser.add_argument(
        "--video-root",
        default=None,
        help="Optional directory root containing episode vN.mp4 files (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openai", "offline"],
        default="auto",
        help="VLM provider mode (default: auto; falls back to offline heuristic mode without API keys).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional VLM model override (e.g. gemini-3.8-flash, gemini-3.1-pro-preview, gpt-4o).",
    )
    parser.add_argument(
        "--visual-model",
        default=None,
        help="Optional stronger model override for Visual Craft chunks (e.g. gemini-3.1-pro-preview).",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "stills", "naive"],
        default="hybrid",
        help="Review architecture mode (default: hybrid).",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Use GeminiLLMJudge (gemini-3.5-flash-lite) for semantic matching against informal strategist notes.",
    )
    parser.add_argument(
        "--judge-model",
        default="gemini-3.5-flash-lite",
        help="Gemini model to use when --llm-judge is enabled (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--judge-cache",
        default=str(REPO_ROOT / "benchmark_runs" / "judge_cache.json"),
        help="Path to disk cache for LLM judge verdicts.",
    )
    parser.add_argument(
        "--asr",
        choices=["auto", "openai", "faster-whisper", "gemini", "none"],
        default="auto",
        help="ASR provider (default: auto).",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help="Frame sampling rate (FPS) for video decomposition (default: 2.0).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.55,
        help="Critic confidence threshold in [0, 1] (default: 0.55).",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Optional per-cut USD cost cap.",
    )
    parser.add_argument(
        "--series",
        default=None,
        help="Optional series name filter.",
    )
    parser.add_argument(
        "--episode",
        default=None,
        help="Optional episode name filter.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Optional cut version filter (e.g. v1, 2).",
    )
    parser.add_argument(
        "--annotated-only",
        action="store_true",
        help="Only run review pipeline on cuts that have strategist notes (skips clean final cuts).",
    )
    parser.add_argument(
        "--time-tolerance",
        type=float,
        default=5.0,
        help="Timecode match tolerance in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of episode cuts to review concurrently (default: 4).",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write full benchmark + decomposition telemetry JSON.",
    )
    parser.add_argument(
        "--output-markdown",
        default=None,
        help="Optional path to write Markdown scorecard report.",
    )
    return parser


def _process_cut_worker(
    task: tuple[int, int, Any, PipelineConfig],
) -> tuple[tuple[str, str, int], CutPrediction, tuple[ShotSpan, ...], dict[str, Any]]:
    idx, total, cut, pipeline_config = task
    print(
        f"[{idx}/{total}] Reviewing {cut.series} / {cut.episode} / v{cut.version} "
        f"({cut.video_path.name})...",
        file=sys.stderr,
        flush=True,
    )
    local_pipeline = EpisodeReviewPipeline(config=pipeline_config)
    output = local_pipeline.run(str(cut.video_path))
    pred = parse_cut_prediction_payload(
        output.to_dict(),
        series=cut.series,
        episode=cut.episode,
        version=cut.version,
        video=cut.video,
    )
    spans = tuple(
        ShotSpan(shot_id=s.shot_id, start=s.start_time, end=s.end_time)
        for s in output.decomposition.shots
    )
    stat = {
        "cut_id": cut.cut_id,
        "series": cut.series,
        "episode": cut.episode,
        "version": cut.version,
        "annotated": cut.is_annotated,
        "gt_notes": len(cut.notes),
        "predicted_issues": len(output.result.issues),
        "video_duration_sec": output.decomposition.metadata.duration,
        "resolution": f"{output.decomposition.metadata.width}x{output.decomposition.metadata.height}",
        "fps": round(output.decomposition.metadata.fps, 2),
        "backend": output.decomposition.backend,
        "shots_detected": len(output.decomposition.shots),
        "shot_pair_grids": len(output.decomposition.shot_pair_grids),
        "character_clusters": len(output.decomposition.character_clusters),
        "has_audio": output.audio.has_audio,
        "integrated_lufs": output.audio.integrated_lufs,
        "audio_anomalies": len(output.audio.anomalies),
        "cost_usd": output.result.cost_usd,
        "elapsed_seconds": output.result.elapsed_seconds,
        "provider": output.telemetry.provider,
        "model": output.telemetry.model,
    }
    return cut.key, pred, spans, stat


def execute_real_benchmark(
    *,
    examples_dir: Path,
    video_root: Path,
    pipeline_config: PipelineConfig,
    series_filter: str | None = None,
    episode_filter: str | None = None,
    version_filter: str | int | None = None,
    annotated_only: bool = False,
    time_tolerance: float = 5.0,
    workers: int = 4,
    use_llm_judge: bool = False,
    judge_model: str = "gemini-3.5-flash-lite",
    judge_cache: Path | None = None,
) -> tuple[Any, dict[str, Any], str]:
    """Run EpisodeReviewPipeline on real MP4 cuts and evaluate against strategist notes."""
    dataset: BenchmarkDataset = load_dataset(examples_dir, video_root=video_root)
    target_cuts = filter_cuts(
        dataset,
        series=series_filter,
        episode=episode_filter,
        version=version_filter,
        annotated_only=annotated_only,
    )

    missing_videos = [cut.video_path for _ep, cut in target_cuts if not cut.video_exists]
    if missing_videos:
        raise FileNotFoundError(
            f"{len(missing_videos)} target MP4 file(s) not found under {video_root} "
            f"(first missing: {missing_videos[0]})."
        )

    pipeline = EpisodeReviewPipeline(config=pipeline_config)
    predictions_map: dict[tuple[str, str, int], CutPrediction] = {}
    shots_by_cut: dict[tuple[str, str, int], tuple[ShotSpan, ...]] = {}
    decomposition_stats: list[dict[str, Any]] = []

    t_suite_start = time.monotonic()
    max_w = max(1, int(workers))
    total_cuts = len(target_cuts)
    worker_tasks = [
        (idx, total_cuts, cut, pipeline_config)
        for idx, (_ep, cut) in enumerate(target_cuts, start=1)
    ]
    if max_w == 1 or len(worker_tasks) <= 1:
        ordered_outputs = [_process_cut_worker(t) for t in worker_tasks]
    else:
        pool_size = min(max_w, len(worker_tasks))
        try:
            with ProcessPoolExecutor(max_workers=pool_size) as pool:
                ordered_outputs = list(pool.map(_process_cut_worker, worker_tasks))
        except (PermissionError, OSError):
            with ThreadPoolExecutor(max_workers=pool_size) as pool:
                ordered_outputs = list(pool.map(_process_cut_worker, worker_tasks))

    for key, pred, spans, stat in ordered_outputs:
        predictions_map[key] = pred
        shots_by_cut[key] = spans
        decomposition_stats.append(stat)

    total_wall_sec = round(time.monotonic() - t_suite_start, 3)

    llm_judge = None
    if use_llm_judge:
        llm_judge = GeminiLLMJudge(model=judge_model, cache_path=judge_cache)

    match_cfg = MatchConfig(
        time_tolerance_seconds=time_tolerance,
        llm_judge=llm_judge,
    )
    bench_result = run_benchmark(
        dataset=dataset,
        predictions=predictions_map,
        series_filter=series_filter,
        episode_filter=episode_filter,
        version_filter=version_filter,
        shots_by_cut=shots_by_cut,
        config=match_cfg,
    )

    judge_tag = f", judge={judge_model}" if use_llm_judge else ""
    markdown = generate_markdown_scorecard(
        bench_result,
        title=(
            f"AI Episode Reviewer — Empirical Benchmark "
            f"({pipeline.vlm_client.provider_name}/{pipeline.vlm_client.model_name}, "
            f"mode={pipeline_config.review_mode}{judge_tag})"
        ),
    )

    full_report = {
        "provider": pipeline.vlm_client.provider_name,
        "model": pipeline.vlm_client.model_name,
        "review_mode": pipeline_config.review_mode,
        "llm_judge_model": judge_model if use_llm_judge else None,
        "total_wall_seconds": total_wall_sec,
        "cuts_processed": len(decomposition_stats),
        "benchmark": bench_result.to_dict(),
        "decomposition_per_cut": decomposition_stats,
        "predictions": {
            f"{k[0]}/{k[1]}/v{k[2]}": pred.to_dict() for k, pred in predictions_map.items()
        },
    }
    return bench_result, full_report, markdown


def main(argv: list[str] | None = None) -> int:
    load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(argv)

    examples_dir = Path(args.examples_dir)
    video_root = Path(args.video_root).resolve() if args.video_root else auto_discover_video_root(examples_dir)

    config = PipelineConfig(
        provider=args.provider,
        model=args.model,
        visual_model=args.visual_model,
        review_mode=args.mode,
        asr_provider=args.asr,
        sample_fps=args.sample_fps,
        min_confidence=args.min_confidence,
        max_cost_usd=args.max_cost,
    )

    try:
        _bench, full_report, markdown = execute_real_benchmark(
            examples_dir=examples_dir,
            video_root=video_root,
            pipeline_config=config,
            series_filter=args.series,
            episode_filter=args.episode,
            version_filter=args.version,
            annotated_only=args.annotated_only,
            time_tolerance=args.time_tolerance,
            workers=args.workers,
            use_llm_judge=args.llm_judge,
            judge_model=args.judge_model,
            judge_cache=Path(args.judge_cache) if args.judge_cache else None,
        )
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    if args.output_json:
        json_path = Path(args.output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved JSON report -> {json_path}", file=sys.stderr)

    if args.output_markdown:
        md_path = Path(args.output_markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown scorecard -> {md_path}", file=sys.stderr)

    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
