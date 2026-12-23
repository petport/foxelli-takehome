"""Command-line interface for the multi-pass episode review engine."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from reviewer.env import load_dotenv_if_present
from reviewer.pipeline import EpisodeReviewPipeline, PipelineConfig, review_episode

__all__ = [
    "EpisodeReviewPipeline",
    "PipelineConfig",
    "build_parser",
    "main",
    "review_episode",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m reviewer.cli",
        description="Run multi-pass video decomposition and AI episode review on an MP4 file.",
    )
    parser.add_argument(
        "video",
        help="Path to input MP4 episode file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output JSON file path. If omitted, writes JSON to stdout.",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openai", "offline"],
        default="auto",
        help="Multimodal model provider (default: auto-detect from env, fallback to offline).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model override (e.g. gemini-3.8-flash, gemini-3.1-pro-preview, gpt-4o).",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "stills", "naive"],
        default="hybrid",
        help="Review architecture mode: hybrid (HUD video+audio chunks + global + stills + critic), stills, or naive single-pass.",
    )
    parser.add_argument(
        "--asr",
        choices=["auto", "openai", "faster-whisper", "gemini", "none"],
        default="auto",
        help="Speech-to-text ASR backend (default: auto).",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Optional directory to keep extracted keyframes, shot-pair grids, and audio WAV.",
    )
    parser.add_argument(
        "--diagnostics",
        default=None,
        help="Optional output path for full decomposition, audio, and pass-level telemetry JSON.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.55,
        help="Minimum critic confidence threshold in [0, 1] (default: 0.55).",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Optional USD cost budget cap.",
    )
    parser.add_argument(
        "--no-parallel",
        action="store_true",
        help="Run specialized analysis passes sequentially instead of in parallel.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose progress logging to stderr.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: video file not found: {video_path}", file=sys.stderr)
        return 2

    config = PipelineConfig(
        provider=args.provider,
        model=args.model,
        review_mode=args.mode,
        asr_provider=args.asr,
        work_dir=args.work_dir,
        keep_artifacts=bool(args.work_dir),
        parallel_passes=not args.no_parallel,
        min_confidence=args.min_confidence,
        max_cost_usd=args.max_cost,
    )

    try:
        pipeline = EpisodeReviewPipeline(config=config)
        output = pipeline.run(str(video_path))
    except Exception as exc:
        logging.getLogger(__name__).exception("Episode review failed: %s", exc)
        return 1

    payload_json = output.result.to_json(indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload_json + "\n", encoding="utf-8")
        print(
            f"Wrote review ({len(output.result.issues)} issues, "
            f"${output.result.cost_usd:.4f}, {output.result.elapsed_seconds:.2f}s) -> {out_path}",
            file=sys.stderr,
        )
    else:
        print(payload_json)

    if args.diagnostics:
        diag_path = Path(args.diagnostics)
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text(
            json.dumps(output.diagnostics_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
