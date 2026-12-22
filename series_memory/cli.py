"""CLI entry point for series_memory.

Usage:
  python -m series_memory.cli <video.mp4> [--series-dir <dir>] [--memory-db <path>] [--base-review <review.json>] -o <out.json>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

from .checker import (
    OpenAICompatibleVLMClient,
    SeriesConsistencyChecker,
    VLMClient,
)
from .memory_bank import SeriesMemoryBank


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m series_memory.cli",
        description=(
            "Check an episode video against series bible non-negotiables, canonical cast "
            "reference sheets, and persistent cross-episode SeriesMemoryBank."
        ),
    )
    parser.add_argument(
        "video",
        help="Path to the episode .mp4 video file to analyze.",
    )
    parser.add_argument(
        "--series-dir",
        default=None,
        help="Optional <Series> directory containing series.json and cast/*.jpg. "
        "If omitted, zero-metadata series auto-matching is used.",
    )
    parser.add_argument(
        "--memory-db",
        default=None,
        help="Optional path to persistent SeriesMemoryBank file (.db/.sqlite or .json).",
    )
    parser.add_argument(
        "--base-review",
        default=None,
        help="Optional path to base review JSON to enrich and merge with series consistency issues.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output JSON file path (prints JSON to stdout if omitted).",
    )
    parser.add_argument(
        "--series-root",
        default=None,
        help="Optional directory of multiple <Series>/ folders to seed into SeriesMemoryBank.",
    )
    parser.add_argument(
        "--ingest-notes",
        action="append",
        default=[],
        help="Optional strategist notes.json path(s) to ingest into SeriesMemoryBank before checking.",
    )
    parser.add_argument(
        "--episode",
        default=None,
        help="Optional episode identifier override (e.g. 'Episode 06').",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Keyframe sampling rate in frames per second (default: 1.0).",
    )
    parser.add_argument(
        "--no-update-memory",
        action="store_true",
        help="Do not write newly observed episode descriptors back to --memory-db.",
    )
    parser.add_argument(
        "--vlm-endpoint",
        default=None,
        help="Optional OpenAI-compatible multimodal chat completions endpoint URL.",
    )
    parser.add_argument(
        "--vlm-model",
        default="gemini-2.5-pro",
        help="Model name when --vlm-endpoint is configured.",
    )
    parser.add_argument(
        "--vlm-api-key-env",
        default="VLM_API_KEY",
        help="Environment variable holding the API key when --vlm-endpoint is configured.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"Error: video file not found: {video_path}", file=sys.stderr)
        return 2

    bank = SeriesMemoryBank(args.memory_db) if args.memory_db else SeriesMemoryBank()

    if args.series_root:
        bank.ingest_all_series(args.series_root)

    if args.series_dir:
        bank.ingest_series(args.series_dir)

    for notes_file in args.ingest_notes or []:
        bank.ingest_episode_notes(notes_file)

    base_review_data: Optional[Any] = None
    if args.base_review:
        br_path = Path(args.base_review)
        if not br_path.is_file():
            print(f"Error: base review file not found: {br_path}", file=sys.stderr)
            return 2
        base_review_data = json.loads(br_path.read_text(encoding="utf-8"))

    vlm_client: Optional[VLMClient] = None
    if args.vlm_endpoint:
        api_key = os.environ.get(args.vlm_api_key_env, "")
        vlm_client = OpenAICompatibleVLMClient(
            endpoint_url=args.vlm_endpoint,
            api_key=api_key,
            model=args.vlm_model,
        )

    checker = SeriesConsistencyChecker(
        memory_bank=bank,
        vlm_client=vlm_client,
        sample_fps=args.fps,
    )

    should_update_memory = bool(args.memory_db) and not args.no_update_memory
    result = checker.check_video(
        video_path=video_path,
        series_dir=args.series_dir,
        base_review=base_review_data,
        episode_label=args.episode,
        update_memory=should_update_memory,
    )

    if args.memory_db and should_update_memory:
        bank.save()

    rendered = json.dumps(result.to_dict(), indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
