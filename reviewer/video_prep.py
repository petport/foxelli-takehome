"""FFmpeg-based timecode+shot HUD encoding and overlapping chunk preparation for native video VLMs."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from reviewer.decompose import find_ffmpeg
from reviewer.schema import ShotInfo, format_timecode

logger = logging.getLogger(__name__)


@dataclass
class VideoChunkSpec:
    """Metadata and file path for an overlapping HUD-annotated video+audio chunk."""

    chunk_index: int
    start_time: float
    end_time: float
    shot_ids: list[int]
    path: str
    size_bytes: int = 0

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


@dataclass
class PreparedVideoAssets:
    """HUD-annotated full episode video and shot-aligned overlapping chunks."""

    full_hud_path: str | None = None
    full_hud_size_bytes: int = 0
    chunks: list[VideoChunkSpec] = field(default_factory=list)
    hud_enabled: bool = False
    prep_seconds: float = 0.0


def _find_monospace_font() -> str | None:
    """Locate a crisp readable monospace/sans font on Linux/macOS for FFmpeg drawtext."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def compute_overlapping_chunk_windows(
    duration: float,
    shots: list[ShotInfo],
    *,
    chunk_duration: float = 28.0,
    overlap: float = 4.0,
    min_tail_duration: float = 10.0,
) -> list[tuple[float, float, list[int]]]:
    """Partition an episode into overlapping ~28s windows snapped near shot boundaries.

    Returns a list of ``(start_time, end_time, shot_ids)`` tuples covering ``[0, duration]``.
    """
    if duration <= 0.0:
        return []
    if duration <= chunk_duration + min_tail_duration * 0.5:
        all_ids = [s.shot_id for s in shots]
        return [(0.0, round(duration, 2), all_ids)]

    boundaries = sorted({round(s.start_time, 3) for s in shots if 0.0 < s.start_time < duration})
    windows: list[tuple[float, float, list[int]]] = []
    start = 0.0
    max_windows = 24

    while start < duration - 0.5 and len(windows) < max_windows:
        raw_end = min(duration, start + chunk_duration)
        if duration - raw_end <= min_tail_duration:
            end = duration
        else:
            # Prefer snapping chunk end to a nearby shot boundary within ±2.5s
            nearby = [b for b in boundaries if abs(b - raw_end) <= 2.5 and b > start + 8.0]
            end = min(nearby, key=lambda b: abs(b - raw_end)) if nearby else raw_end

        end = round(min(duration, max(start + 1.0, end)), 2)
        chunk_shots = [
            s.shot_id for s in shots if s.end_time > start + 0.05 and s.start_time < end - 0.05
        ]
        windows.append((round(start, 2), end, chunk_shots))
        if end >= duration - 0.05:
            break

        raw_next = max(start + 6.0, end - overlap)
        nearby_start = [b for b in boundaries if abs(b - raw_next) <= 2.0 and b < end - 2.0 and b > start + 2.0]
        start = round(min(nearby_start, key=lambda b: abs(b - raw_next)) if nearby_start else raw_next, 2)

    return windows


def _build_hud_filter_script(
    shots: list[ShotInfo],
    *,
    target_height: int = 854,
    hud_height: int = 38,
    encode_fps: float = 4.0,
) -> str:
    """Build an FFmpeg filtergraph script that downscales, pads a top HUD bar, and burns M:SS.s | S##."""
    font = _find_monospace_font()
    font_opt = f"fontfile='{font}':" if font else ""

    # Scale to target height preserving aspect ratio with even width, then pad a clean top HUD strip
    # so the HUD never occludes video content or on-screen captions.
    parts: list[str] = [
        f"fps={encode_fps:.2f}",
        f"scale=-2:'min({target_height},ih)'",
        f"pad=iw:ih+{hud_height}:0:{hud_height}:color=0x10131a",
    ]

    # Live episode timecode M:SS.s (using pts seconds directly) on top-left
    tc_expr = (
        "%{eif\\:floor(t/60)\\:d}\\:"
        "%{eif\\:mod(floor(t)\\,60)\\:d\\:2}."
        "%{eif\\:mod(floor(t*10)\\,10)\\:d}"
    )
    parts.append(
        f"drawtext={font_opt}text='{tc_expr}':"
        "x=10:y=9:fontsize=20:fontcolor=0xf8fafc:"
        "box=1:boxcolor=0x10131a@0.9:boxborderw=4"
    )

    # Per-shot badge on top-right: S01, S02, ...
    for shot in shots:
        s_t = max(0.0, shot.start_time)
        e_t = max(s_t + 0.04, shot.end_time)
        label = f"S{shot.shot_id:02d}"
        parts.append(
            f"drawtext={font_opt}text='{label}':"
            f"enable='between(t,{s_t:.3f},{e_t:.3f})':"
            "x=w-tw-10:y=9:fontsize=20:fontcolor=0x38bdf8"
        )

    return ",\n".join(parts) + "\n"


def prepare_hud_video_assets(
    video_path: str,
    work_dir: str,
    shots: list[ShotInfo],
    duration: float,
    *,
    has_audio: bool = True,
    target_height: int = 854,
    encode_fps: float = 4.0,
    chunk_duration: float = 28.0,
    chunk_overlap: float = 4.0,
) -> PreparedVideoAssets:
    """Create a compact HUD-annotated full MP4 and shot-aligned overlapping MP4 chunks.

    Because the top HUD banner burns exact episode timecodes (`M:SS.s | S##`) onto every frame
    before slicing chunks, downstream video models read exact global timestamps directly off
    every chunk frame without temporal drift or local-vs-global offset confusion.
    """
    import time as _time

    t0 = _time.monotonic()
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        logger.warning("ffmpeg not found; skipping HUD video preparation.")
        return PreparedVideoAssets(prep_seconds=round(_time.monotonic() - t0, 3))

    prep_dir = Path(work_dir) / "video_prep"
    prep_dir.mkdir(parents=True, exist_ok=True)
    full_hud = prep_dir / "full_hud.mp4"
    filter_script = prep_dir / "hud_filter.txt"

    filter_text = _build_hud_filter_script(
        shots,
        target_height=target_height,
        encode_fps=encode_fps,
    )
    filter_script.write_text(filter_text, encoding="utf-8")

    audio_args = ["-c:a", "aac", "-ac", "1", "-ar", "16000", "-b:a", "48k"] if has_audio else ["-an"]

    def _run_encode(use_hud: bool) -> bool:
        vf_args = (
            ["-filter_script:v", str(filter_script)]
            if use_hud
            else ["-vf", f"fps={encode_fps:.2f},scale=-2:'min({target_height},ih)'"]
        )
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            *vf_args,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-g",
            str(max(4, int(round(encode_fps * 2.0)))),
            "-keyint_min",
            str(max(4, int(round(encode_fps * 2.0)))),
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            *audio_args,
            "-movflags",
            "+faststart",
            str(full_hud),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if proc.returncode != 0:
            logger.warning("FFmpeg HUD encode (use_hud=%s) failed: %s", use_hud, proc.stderr.strip()[:300])
            return False
        return full_hud.is_file() and full_hud.stat().st_size > 1024

    hud_ok = _run_encode(use_hud=True)
    if not hud_ok:
        # Fallback without drawtext HUD
        plain_ok = _run_encode(use_hud=False)
        if not plain_ok:
            return PreparedVideoAssets(prep_seconds=round(_time.monotonic() - t0, 3))

    full_size = full_hud.stat().st_size
    windows = compute_overlapping_chunk_windows(
        duration=duration,
        shots=shots,
        chunk_duration=chunk_duration,
        overlap=chunk_overlap,
    )

    chunks: list[VideoChunkSpec] = []
    if len(windows) <= 1 and windows:
        w_start, w_end, w_shots = windows[0]
        chunks.append(
            VideoChunkSpec(
                chunk_index=1,
                start_time=w_start,
                end_time=w_end,
                shot_ids=w_shots,
                path=str(full_hud),
                size_bytes=full_size,
            )
        )
    else:
        for idx, (w_start, w_end, w_shots) in enumerate(windows, start=1):
            chunk_path = prep_dir / f"chunk_{idx:02d}.mp4"
            dur = max(0.5, w_end - w_start)
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(full_hud),
                "-ss",
                f"{w_start:.3f}",
                "-t",
                f"{dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "25",
                "-pix_fmt",
                "yuv420p",
                *audio_args,
                "-avoid_negative_ts",
                "make_zero",
                "-movflags",
                "+faststart",
                str(chunk_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            if proc.returncode == 0 and chunk_path.is_file() and chunk_path.stat().st_size > 512:
                chunks.append(
                    VideoChunkSpec(
                        chunk_index=idx,
                        start_time=w_start,
                        end_time=w_end,
                        shot_ids=w_shots,
                        path=str(chunk_path),
                        size_bytes=chunk_path.stat().st_size,
                    )
                )
            else:
                logger.warning(
                    "Failed to slice chunk %d [%s-%s]: %s",
                    idx,
                    format_timecode(w_start),
                    format_timecode(w_end),
                    proc.stderr.strip()[:200],
                )

    return PreparedVideoAssets(
        full_hud_path=str(full_hud),
        full_hud_size_bytes=full_size,
        chunks=chunks,
        hud_enabled=hud_ok,
        prep_seconds=round(_time.monotonic() - t0, 3),
    )
