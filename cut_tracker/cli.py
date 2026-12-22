"""Command-line interface for visual cut-to-cut alignment and note resolution tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from cut_tracker import build_report_payload, compare_cuts
from cut_tracker.resolution import DEFAULT_SHIFT_THRESHOLD, render_markdown_report
from cut_tracker.timeline import DEFAULT_SAMPLE_FPS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cut_tracker.cli",
        description="Align two versioned video cuts and propagate strategist notes or AI review issues.",
    )
    parser.add_argument("old_cut", help="Path to older video cut (e.g. v1.mp4)")
    parser.add_argument("new_cut", help="Path to newer video cut (e.g. v2.mp4)")
    parser.add_argument(
        "--notes",
        "-n",
        default=None,
        help="Path to strategist notes.json or AI review issues JSON file",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output JSON report path (writes to stdout if omitted)",
    )
    parser.add_argument(
        "--markdown",
        default=None,
        help="Optional output Markdown report path",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=DEFAULT_SAMPLE_FPS,
        help=f"Perceptual frame sampling rate in Hz (default: {DEFAULT_SAMPLE_FPS})",
    )
    parser.add_argument(
        "--shift-threshold",
        type=float,
        default=DEFAULT_SHIFT_THRESHOLD,
        help=f"Time shift threshold in seconds for shifted_unresolved (default: {DEFAULT_SHIFT_THRESHOLD})",
    )
    parser.add_argument(
        "--source-version",
        default=None,
        help="Explicit version selector when notes.json contains multiple versions",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "gstreamer", "ffmpeg"),
        default="auto",
        help="Media decoding backend (default: auto)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    old_tl, new_tl, alignment, resolution = compare_cuts(
        old_cut_path=args.old_cut,
        new_cut_path=args.new_cut,
        notes_path=args.notes,
        sample_fps=args.sample_fps,
        shift_threshold=args.shift_threshold,
        source_version=args.source_version,
        backend=args.backend,
    )

    payload = build_report_payload(old_tl, new_tl, alignment, resolution)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized, encoding="utf-8")
    else:
        sys.stdout.write(serialized)

    if args.markdown:
        md_text = render_markdown_report(old_tl, new_tl, alignment, resolution)
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
