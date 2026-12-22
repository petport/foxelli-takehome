"""Video decoding, perceptual frame fingerprinting, and shot boundary detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Sequence

from PIL import Image

DEFAULT_SAMPLE_FPS: float = 5.0
FRAME_SCALE_SIZE: int = 64
SPATIAL_HSV_GRID: tuple[int, int] = (3, 3)
HSV_BINS: tuple[int, int, int] = (8, 4, 4)  # (Hue, Saturation, Value) -> 16 bins/cell * 9 cells = 144
STANDARD_SUBHISTS: int = SPATIAL_HSV_GRID[0] * SPATIAL_HSV_GRID[1] * 3  # 27
STANDARD_HIST_LEN: int = SPATIAL_HSV_GRID[0] * SPATIAL_HSV_GRID[1] * sum(HSV_BINS)  # 144
THERMOMETER_LEVELS: int = 16
THERMOMETER_MAX_L1: float = float(2 * STANDARD_SUBHISTS * THERMOMETER_LEVELS)  # 864.0


def format_timecode(seconds: float) -> str:
    """Format seconds into strategist-style `m:ss.s` timecode (e.g. `1:07.1`)."""
    clamped = max(0.0, float(seconds))
    total_tenths = int(round(clamped * 10.0))
    minutes, rem_tenths = divmod(total_tenths, 600)
    secs = rem_tenths / 10.0
    return f"{minutes}:{secs:04.1f}"


def parse_timecode(value: str | float | int) -> float:
    """Parse numeric seconds or `m:ss.s` / `hh:mm:ss.sss` timecode into seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        raise ValueError("Empty timecode string")
    if ":" not in text:
        return float(text)
    parts = text.split(":")
    if len(parts) == 2:
        minutes = int(parts[0])
        seconds = float(parts[1])
        return minutes * 60.0 + seconds
    if len(parts) == 3:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
        return hours * 3600.0 + minutes * 60.0 + seconds
    raise ValueError(f"Unsupported timecode format: {value!r}")


def compute_dhash(image: Image.Image) -> int:
    """Compute 64-bit horizontal difference perceptual hash (dHash) from an image."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = gray.tobytes()
    bits = 0
    bit_idx = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            if px[offset + col + 1] > px[offset + col]:
                bits |= 1 << bit_idx
            bit_idx += 1
    return bits


def compute_spatial_hsv_histogram(
    image: Image.Image,
    grid: tuple[int, int] = SPATIAL_HSV_GRID,
    bins: tuple[int, int, int] = HSV_BINS,
) -> tuple[float, ...]:
    """Compute normalized spatial HSV histogram across a `grid` of spatial regions.

    The returned tuple sums to 1.0 across all cells and HSV channels.
    """
    hsv = image.convert("HSV")
    width, height = hsv.size
    gx, gy = grid
    if width < gx or height < gy:
        hsv = hsv.resize((max(width, gx * 4), max(height, gy * 4)), Image.Resampling.BILINEAR)
        width, height = hsv.size

    h_ch, s_ch, v_ch = hsv.split()
    h_bins, s_bins, v_bins = bins
    num_subhists = float(gx * gy * 3)
    values: list[float] = []

    for iy in range(gy):
        y0 = (iy * height) // gy
        y1 = ((iy + 1) * height) // gy
        for ix in range(gx):
            x0 = (ix * width) // gx
            x1 = ((ix + 1) * width) // gx
            box = (x0, y0, x1, y1)
            cell_pixels = max(1, (x1 - x0) * (y1 - y0))
            denom = cell_pixels * num_subhists

            h_hist = h_ch.crop(box).histogram()
            s_hist = s_ch.crop(box).histogram()
            v_hist = v_ch.crop(box).histogram()

            for b in range(h_bins):
                lo = (b * 256) // h_bins
                hi = ((b + 1) * 256) // h_bins
                values.append(sum(h_hist[lo:hi]) / denom)
            for b in range(s_bins):
                lo = (b * 256) // s_bins
                hi = ((b + 1) * 256) // s_bins
                values.append(sum(s_hist[lo:hi]) / denom)
            for b in range(v_bins):
                lo = (b * 256) // v_bins
                hi = ((b + 1) * 256) // v_bins
                values.append(sum(v_hist[lo:hi]) / denom)

    return tuple(values)


def pack_hsv_thermometer(
    hist: Sequence[float],
    num_subhists: int = STANDARD_SUBHISTS,
    q_levels: int = THERMOMETER_LEVELS,
) -> int | None:
    """Pack a standard normalized spatial HSV histogram into a unary bitset for fast L1."""
    if len(hist) != STANDARD_HIST_LEN:
        return None
    max_allowed = (1.0 / num_subhists) + 1e-5
    scale = num_subhists * q_levels
    acc = 0
    shift = 0
    for val in hist:
        if val < -1e-6 or val > max_allowed:
            return None
        q = max(0, min(q_levels, int(round(val * scale))))
        if q:
            acc |= ((1 << q) - 1) << shift
        shift += q_levels
    return acc


def dhash_similarity(hash_a: int, hash_b: int) -> float:
    """Normalized perceptual dHash similarity in [0.0, 1.0]."""
    hamming = (int(hash_a) ^ int(hash_b)).bit_count()
    return max(0.0, 1.0 - (hamming / 64.0))


def hsv_similarity(hist_a: Sequence[float], hist_b: Sequence[float]) -> float:
    """Normalized histogram similarity (1 - 0.5 * L1 distance) in [0.0, 1.0]."""
    if len(hist_a) != len(hist_b):
        raise ValueError(f"Histogram length mismatch: {len(hist_a)} != {len(hist_b)}")
    if not hist_a:
        return 1.0
    l1 = sum(abs(a - b) for a, b in zip(hist_a, hist_b))
    return max(0.0, min(1.0, 1.0 - 0.5 * l1))


@dataclass(frozen=True)
class VideoMetadata:
    """Container and video stream metadata for an `.mp4` cut."""

    path: str
    duration: float
    width: int
    height: int
    fps: float
    backend: str = "gstreamer"

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "duration": round(self.duration, 4),
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 4),
            "backend": self.backend,
        }


@dataclass
class FrameFingerprint:
    """Timestamped perceptual frame signature combining dHash and spatial HSV histogram."""

    index: int
    timestamp: float
    dhash: int
    hsv_histogram: tuple[float, ...]
    _hsv_bits: int | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.hsv_histogram, tuple):
            self.hsv_histogram = tuple(float(x) for x in self.hsv_histogram)
        self._hsv_bits = pack_hsv_thermometer(self.hsv_histogram)


def frame_components_similarity(
    frame_a: FrameFingerprint,
    frame_b: FrameFingerprint,
    dhash_weight: float = 0.55,
    hsv_weight: float = 0.45,
) -> tuple[float, float, float]:
    """Return `(combined_sim, dhash_sim, hsv_sim)` between two frame fingerprints."""
    d_sim = 1.0 - ((frame_a.dhash ^ frame_b.dhash).bit_count() / 64.0)
    if frame_a._hsv_bits is not None and frame_b._hsv_bits is not None:
        h_sim = 1.0 - ((frame_a._hsv_bits ^ frame_b._hsv_bits).bit_count() / THERMOMETER_MAX_L1)
    else:
        h_sim = hsv_similarity(frame_a.hsv_histogram, frame_b.hsv_histogram)
    combined = dhash_weight * d_sim + hsv_weight * h_sim
    return combined, d_sim, h_sim


def frame_similarity(
    frame_a: FrameFingerprint,
    frame_b: FrameFingerprint,
    dhash_weight: float = 0.55,
    hsv_weight: float = 0.45,
) -> float:
    """Compute weighted perceptual similarity in [0.0, 1.0] between two frames."""
    combined, _, _ = frame_components_similarity(
        frame_a, frame_b, dhash_weight=dhash_weight, hsv_weight=hsv_weight
    )
    return max(0.0, min(1.0, combined))


@dataclass(frozen=True)
class Shot:
    """Contiguous shot interval between detected visual cut boundaries."""

    index: int
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int
    representative_dhash: int
    mean_hsv_histogram: tuple[float, ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "start_time": round(self.start_time, 4),
            "end_time": round(self.end_time, 4),
            "start_timecode": format_timecode(self.start_time),
            "end_timecode": format_timecode(self.end_time),
            "duration": round(self.duration, 4),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
        }


@dataclass
class VideoTimeline:
    """Extracted perceptual timeline and shot segmentation for a video cut."""

    metadata: VideoMetadata
    sample_fps: float
    frames: list[FrameFingerprint]
    shot_boundaries: list[float]
    shots: list[Shot]

    @property
    def duration(self) -> float:
        return self.metadata.duration

    def shot_at(self, timestamp: float) -> Shot | None:
        """Return the shot containing `timestamp`."""
        if not self.shots:
            return None
        t = max(0.0, min(self.duration, timestamp))
        for idx, shot in enumerate(self.shots):
            is_last = idx == len(self.shots) - 1
            if shot.start_time <= t < shot.end_time or (is_last and t <= shot.end_time + 1e-6):
                return shot
        return self.shots[-1]

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "path": self.metadata.path,
            "duration": round(self.duration, 4),
            "duration_timecode": format_timecode(self.duration),
            "width": self.metadata.width,
            "height": self.metadata.height,
            "fps": round(self.metadata.fps, 4),
            "backend": self.metadata.backend,
            "sample_fps": round(self.sample_fps, 4),
            "num_sampled_frames": len(self.frames),
            "num_shots": len(self.shots),
            "shot_boundaries": [round(b, 4) for b in self.shot_boundaries],
        }


def detect_shots(
    frames: Sequence[FrameFingerprint],
    sample_fps: float,
    duration: float | None = None,
    cut_threshold: float = 0.32,
    prominence_threshold: float = 0.10,
    min_shot_duration: float = 0.35,
) -> tuple[list[float], list[Shot]]:
    """Detect hard visual shot boundaries and aggregate shot descriptors."""
    n = len(frames)
    if duration is None:
        if n > 0 and sample_fps > 0:
            duration = max(frames[-1].timestamp + (1.0 / sample_fps), n / sample_fps)
        else:
            duration = 0.0

    if n == 0:
        return [], []

    if n == 1:
        only = frames[0]
        shot = Shot(
            index=0,
            start_time=0.0,
            end_time=max(duration, only.timestamp),
            start_frame=0,
            end_frame=1,
            representative_dhash=only.dhash,
            mean_hsv_histogram=only.hsv_histogram,
        )
        return [], [shot]

    dissim = [0.0] * n
    for i in range(1, n):
        comb, d_sim, h_sim = frame_components_similarity(frames[i - 1], frames[i])
        dissim[i] = max(1.0 - comb, 0.85 * (1.0 - d_sim), 0.85 * (1.0 - h_sim))

    candidates: list[tuple[float, int]] = []
    for i in range(1, n):
        t_i = frames[i].timestamp
        if duration >= 2.0 * min_shot_duration:
            if t_i < min_shot_duration - 1e-6 or (duration - t_i) < min_shot_duration - 1e-6:
                continue
        neighbors = [
            dissim[k]
            for k in range(max(1, i - 4), min(n, i + 5))
            if abs(k - i) >= 2
        ]
        baseline = sorted(neighbors)[len(neighbors) // 2] if neighbors else 0.0
        score = dissim[i]
        if score >= cut_threshold and (score - baseline) >= prominence_threshold:
            candidates.append((score, i))

    # Non-maximum suppression enforcing min_shot_duration between cuts
    candidates.sort(key=lambda item: (-item[0], item[1]))
    selected_indices: list[int] = []
    for _, idx in candidates:
        t_cand = frames[idx].timestamp
        if all(abs(t_cand - frames[chosen].timestamp) >= min_shot_duration - 1e-6 for chosen in selected_indices):
            selected_indices.append(idx)
    selected_indices.sort()

    boundaries = [round(frames[idx].timestamp, 6) for idx in selected_indices]
    split_points = [0] + selected_indices + [n]
    shots: list[Shot] = []

    for shot_idx in range(len(split_points) - 1):
        f_start = split_points[shot_idx]
        f_end = split_points[shot_idx + 1]
        t_start = 0.0 if shot_idx == 0 else frames[f_start].timestamp
        t_end = duration if shot_idx == len(split_points) - 2 else frames[f_end].timestamp
        sub_frames = frames[f_start:f_end]
        rep_dhash = sub_frames[len(sub_frames) // 2].dhash
        hist_len = len(sub_frames[0].hsv_histogram)
        if hist_len > 0:
            inv_count = 1.0 / len(sub_frames)
            mean_hist = tuple(
                sum(fr.hsv_histogram[b] for fr in sub_frames) * inv_count
                for b in range(hist_len)
            )
        else:
            mean_hist = ()

        shots.append(
            Shot(
                index=shot_idx,
                start_time=t_start,
                end_time=max(t_start, t_end),
                start_frame=f_start,
                end_frame=f_end,
                representative_dhash=rep_dhash,
                mean_hsv_histogram=mean_hist,
            )
        )

    return boundaries, shots


def _parse_gst_discoverer_output(path: str, text: str) -> VideoMetadata:
    duration = 0.0
    width = 0
    height = 0
    fps = 0.0

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if dur_match:
        hours = int(dur_match.group(1))
        minutes = int(dur_match.group(2))
        secs = float(dur_match.group(3))
        duration = hours * 3600.0 + minutes * 60.0 + secs

    width_match = re.search(r"Width:\s*(\d+)", text)
    if width_match:
        width = int(width_match.group(1))

    height_match = re.search(r"Height:\s*(\d+)", text)
    if height_match:
        height = int(height_match.group(1))

    fps_match = re.search(r"Frame rate:\s*(\d+)\s*/\s*(\d+)", text)
    if fps_match:
        num = int(fps_match.group(1))
        den = int(fps_match.group(2))
        if den > 0:
            fps = num / den

    return VideoMetadata(
        path=path,
        duration=duration,
        width=width,
        height=height,
        fps=fps if fps > 0 else 25.0,
        backend="gstreamer",
    )


def _discover_via_ffprobe(path: str) -> VideoMetadata:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    stream = streams[0] if streams else {}
    fmt = payload.get("format") or {}

    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    dur_raw = stream.get("duration") or fmt.get("duration") or 0.0
    duration = float(dur_raw)

    fps = 25.0
    rate_str = str(stream.get("r_frame_rate") or "")
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        den = float(den_s)
        if den > 0:
            fps = float(num_s) / den
    elif rate_str:
        fps = float(rate_str)

    return VideoMetadata(
        path=path,
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        backend="ffmpeg",
    )


def discover_video_metadata(video_path: str | os.PathLike[str], backend: str = "auto") -> VideoMetadata:
    """Inspect video duration, dimensions, and frame rate via GStreamer or FFmpeg."""
    resolved = str(Path(video_path))
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"Video file not found: {resolved}")

    use_gst = backend == "gstreamer" or (backend == "auto" and shutil.which("gst-discoverer-1.0") is not None)
    use_ffprobe = backend == "ffmpeg" or (backend == "auto" and not use_gst and shutil.which("ffprobe") is not None)

    if use_gst:
        proc = subprocess.run(
            ["gst-discoverer-1.0", resolved],
            capture_output=True,
            text=True,
            check=True,
        )
        return _parse_gst_discoverer_output(resolved, proc.stdout)

    if use_ffprobe:
        return _discover_via_ffprobe(resolved)

    raise RuntimeError(
        "Neither GStreamer (gst-discoverer-1.0) nor FFmpeg (ffprobe) is available on PATH."
    )


def _decode_raw_rgb_frames(
    video_path: str,
    raw_rgb_path: str,
    sample_fps: float,
    scale_size: int,
    backend: str,
) -> str:
    frac = Fraction(sample_fps).limit_denominator(1000)
    use_gst = backend == "gstreamer" or (backend == "auto" and shutil.which("gst-launch-1.0") is not None)
    use_ffmpeg = backend == "ffmpeg" or (backend == "auto" and not use_gst and shutil.which("ffmpeg") is not None)

    if use_gst:
        cmd = [
            "gst-launch-1.0",
            "-q",
            "filesrc",
            f"location={video_path}",
            "!",
            "decodebin",
            "name=dec",
            "dec.",
            "!",
            "queue",
            "!",
            "videoconvert",
            "!",
            "videorate",
            "!",
            f"video/x-raw,framerate={frac.numerator}/{frac.denominator}",
            "!",
            "videoscale",
            "!",
            f"video/x-raw,width={scale_size},height={scale_size}",
            "!",
            "videoconvert",
            "!",
            "video/x-raw,format=RGB",
            "!",
            "filesink",
            f"location={raw_rgb_path}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"GStreamer failed to decode {video_path!r} (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        return "gstreamer"

    if use_ffmpeg:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video_path,
            "-vf",
            f"fps={frac.numerator}/{frac.denominator},scale={scale_size}:{scale_size}:flags=bicubic",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-y",
            raw_rgb_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg failed to decode {video_path!r} (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        return "ffmpeg"

    raise RuntimeError(
        "Neither GStreamer (gst-launch-1.0) nor FFmpeg (ffmpeg) is available on PATH."
    )


def extract_timeline(
    video_path: str | os.PathLike[str],
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    cut_threshold: float = 0.32,
    min_shot_duration: float = 0.35,
    backend: str = "auto",
) -> VideoTimeline:
    """Decode a video cut into timestamped perceptual frame hashes and shot boundaries."""
    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be positive, got {sample_fps}")

    resolved = str(Path(video_path))
    metadata = discover_video_metadata(resolved, backend=backend)

    frames: list[FrameFingerprint] = []
    frame_bytes = FRAME_SCALE_SIZE * FRAME_SCALE_SIZE * 3

    with tempfile.TemporaryDirectory(prefix="cut_tracker_") as tmp_dir:
        raw_path = os.path.join(tmp_dir, "frames.rgb")
        used_backend = _decode_raw_rgb_frames(
            video_path=resolved,
            raw_rgb_path=raw_path,
            sample_fps=sample_fps,
            scale_size=FRAME_SCALE_SIZE,
            backend=backend,
        )
        if os.path.isfile(raw_path):
            with open(raw_path, "rb") as raw_file:
                idx = 0
                while True:
                    chunk = raw_file.read(frame_bytes)
                    if len(chunk) < frame_bytes:
                        break
                    img = Image.frombytes("RGB", (FRAME_SCALE_SIZE, FRAME_SCALE_SIZE), chunk)
                    dhash = compute_dhash(img)
                    hsv_hist = compute_spatial_hsv_histogram(img)
                    frames.append(
                        FrameFingerprint(
                            index=idx,
                            timestamp=round(idx / sample_fps, 6),
                            dhash=dhash,
                            hsv_histogram=hsv_hist,
                        )
                    )
                    idx += 1

    inferred_duration = len(frames) / sample_fps if frames else 0.0
    final_duration = metadata.duration if metadata.duration > 0 else inferred_duration
    if frames and final_duration < frames[-1].timestamp + (0.5 / sample_fps):
        final_duration = inferred_duration

    final_metadata = VideoMetadata(
        path=metadata.path,
        duration=final_duration,
        width=metadata.width,
        height=metadata.height,
        fps=metadata.fps,
        backend=used_backend,
    )

    boundaries, shots = detect_shots(
        frames=frames,
        sample_fps=sample_fps,
        duration=final_duration,
        cut_threshold=cut_threshold,
        min_shot_duration=min_shot_duration,
    )

    return VideoTimeline(
        metadata=final_metadata,
        sample_fps=sample_fps,
        frames=frames,
        shot_boundaries=boundaries,
        shots=shots,
    )
