"""Multi-signal video decomposition: shots, optical flow, keyframes, shot-pair grids, and character clusters."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat

from reviewer.schema import (
    CharacterCluster,
    DecompositionResult,
    FaceDetection,
    ShotInfo,
    ShotPairGrid,
    VideoMetadata,
    format_timecode,
)

logger = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    cv2 = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    np = None  # type: ignore


def find_ffmpeg() -> str | None:
    """Locate ffmpeg executable on PATH or via imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def find_ffprobe() -> str | None:
    """Locate ffprobe executable on PATH or alongside ffmpeg."""
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    ffmpeg_exe = find_ffmpeg()
    if ffmpeg_exe:
        sibling = Path(ffmpeg_exe).with_name("ffprobe")
        if sibling.exists():
            return str(sibling)
    return None


def find_gstreamer() -> str | None:
    """Locate gst-launch-1.0 executable for fallback media decoding."""
    return shutil.which("gst-launch-1.0")


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "0"}:
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        if den_f > 0:
            return float(num) / den_f
        return 30.0
    return float(rate_str)


def probe_video(video_path: str) -> VideoMetadata:
    """Extract video metadata via ffprobe, OpenCV, or GStreamer fallback."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ffprobe = find_ffprobe()
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            streams = data.get("streams", [])
            fmt = data.get("format", {})
            v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
            has_audio = any(s.get("codec_type") == "audio" for s in streams)
            if v_stream:
                width = int(v_stream.get("width") or 0)
                height = int(v_stream.get("height") or 0)
                # Respect rotation tags (common in vertical phone videos)
                rotation = 0
                tags = v_stream.get("tags") or {}
                if "rotate" in tags:
                    try:
                        rotation = int(tags["rotate"])
                    except ValueError:
                        rotation = 0
                for side in v_stream.get("side_data_list") or []:
                    if "rotation" in side:
                        try:
                            rotation = int(side["rotation"])
                        except ValueError:
                            pass
                if abs(rotation) in {90, 270}:
                    width, height = height, width

                fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate"))
                duration = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
                nb_frames_raw = v_stream.get("nb_frames")
                frame_count = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else int(round(duration * fps))
                return VideoMetadata(
                    path=str(path),
                    duration=max(0.0, duration),
                    fps=max(1.0, fps),
                    width=width,
                    height=height,
                    frame_count=max(1, frame_count),
                    has_audio=has_audio,
                    is_vertical=height >= width,
                )

    if cv2 is not None:
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            try:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                duration = (frame_count / fps) if fps > 0 and frame_count > 0 else 0.0
                return VideoMetadata(
                    path=str(path),
                    duration=max(0.0, duration),
                    fps=max(1.0, fps),
                    width=width,
                    height=height,
                    frame_count=max(1, frame_count),
                    has_audio=True,
                    is_vertical=height >= width,
                )
            finally:
                cap.release()

    gst_discover = shutil.which("gst-discoverer-1.0")
    if gst_discover:
        proc = subprocess.run(
            [gst_discover, "-v", str(path.resolve())],
            capture_output=True,
            text=True,
            check=False,
        )
        text = proc.stdout + "\n" + proc.stderr
        duration = 0.0
        dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
        if dur_match:
            h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
            duration = h * 3600.0 + m * 60.0 + s
        w_match = re.search(r"Width:\s*(\d+)", text)
        h_match = re.search(r"Height:\s*(\d+)", text)
        fps_match = re.search(r"Frame rate:\s*(\d+/\d+|\d+(?:\.\d+)?)", text)
        width = int(w_match.group(1)) if w_match else 720
        height = int(h_match.group(1)) if h_match else 1280
        fps = _parse_fps(fps_match.group(1)) if fps_match else 30.0
        has_audio = bool(re.search(r"audio\s*:", text, re.IGNORECASE))
        return VideoMetadata(
            path=str(path),
            duration=max(0.0, duration),
            fps=max(1.0, fps),
            width=width,
            height=height,
            frame_count=max(1, int(round(duration * fps))),
            has_audio=has_audio,
            is_vertical=height >= width,
        )

    raise RuntimeError(
        "Unable to probe video metadata: none of ffprobe, OpenCV (cv2), or gst-discoverer-1.0 are available."
    )


def parse_ffmpeg_scdet_output(stderr_text: str) -> list[tuple[float, float]]:
    """Parse FFmpeg scdet filter log lines into (timestamp_sec, score) pairs."""
    results: list[tuple[float, float]] = []
    # Example: [scdet @ 0x...] lavfi.scd.score: 34.123, lavfi.scd.time: 4.400
    pattern = re.compile(
        r"lavfi\.scd\.score:\s*([0-9]+(?:\.[0-9]+)?).*?lavfi\.scd\.time:\s*([0-9]+(?:\.[0-9]+)?)"
    )
    for match in pattern.finditer(stderr_text):
        score = float(match.group(1))
        ts = float(match.group(2))
        results.append((ts, score))
    return results


def detect_ffmpeg_scene_cuts(video_path: str, threshold: float = 12.0) -> list[float]:
    """Run FFmpeg scdet filter on a downscaled stream to get fast candidate shot boundaries."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return []
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(video_path),
        "-vf",
        f"fps=8,scale=270:-2,scdet=threshold={threshold}:sc_pass=0",
        "-an",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    return [ts for ts, _score in parse_ffmpeg_scdet_output(proc.stderr) if ts > 0.1]


# --- Image/frame feature math (pure Pillow + optional OpenCV/NumPy) ---


def _pil_color_histogram(img: Image.Image) -> list[float]:
    """Compute a normalized 48-bin RGB+HSV color histogram for shot comparison."""
    small = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    rgb_hist = small.histogram()  # 768 bins (256 * 3)
    # Downsample each channel into 8 bins -> 24 bins
    bins: list[float] = []
    for ch in range(3):
        offset = ch * 256
        for b in range(8):
            bins.append(float(sum(rgb_hist[offset + b * 32 : offset + (b + 1) * 32])))
    hsv = small.convert("HSV")
    hsv_hist = hsv.histogram()
    for ch in range(3):
        offset = ch * 256
        for b in range(8):
            bins.append(float(sum(hsv_hist[offset + b * 32 : offset + (b + 1) * 32])))
    total = sum(bins) or 1.0
    return [v / total for v in bins]


def histogram_bhattacharyya_distance(hist_a: list[float], hist_b: list[float]) -> float:
    """Compute Bhattacharyya distance in [0.0, 1.0] between two normalized histograms."""
    if not hist_a or not hist_b or len(hist_a) != len(hist_b):
        return 0.0
    bc = sum(math.sqrt(max(0.0, a) * max(0.0, b)) for a, b in zip(hist_a, hist_b))
    bc = min(1.0, max(0.0, bc))
    return math.sqrt(max(0.0, 1.0 - bc))


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two feature vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-9 or norm_b <= 1e-9:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


@dataclass
class FrameSample:
    """Lightweight per-sample visual statistics."""

    time: float
    frame_index: int
    brightness_mean: float
    brightness_std: float
    sharpness: float
    center_saliency: float
    histogram: list[float]
    motion_from_prev: float = 0.0
    luma_delta_prev: float = 0.0
    hist_delta_prev: float = 0.0


def compute_frame_metrics_pil(img: Image.Image) -> tuple[float, float, float, float, list[float]]:
    """Compute brightness_mean, brightness_std, sharpness, center_saliency, and histogram via Pillow."""
    gray = img.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
    stat = ImageStat.Stat(gray)
    brightness_mean = float(stat.mean[0])
    brightness_std = float(stat.stddev[0])

    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_stat = ImageStat.Stat(edges)
    sharpness = float(edge_stat.var[0])

    # Center 50% vs whole frame edge energy ratio -> center saliency
    w, h = edges.size
    center_crop = edges.crop((w // 4, h // 4, (3 * w) // 4, (3 * h) // 4))
    center_energy = float(ImageStat.Stat(center_crop).mean[0])
    total_energy = float(edge_stat.mean[0]) + 1e-6
    center_saliency = min(1.0, max(0.0, (center_energy / total_energy) * 0.5))

    hist = _pil_color_histogram(img)
    return brightness_mean, brightness_std, sharpness, center_saliency, hist


def compute_pair_motion_pil(img_a: Image.Image, img_b: Image.Image) -> tuple[float, float]:
    """Estimate frame-to-frame motion magnitude and luma MAD via Pillow."""
    ga = img_a.convert("L").resize((96, 96), Image.Resampling.BILINEAR)
    gb = img_b.convert("L").resize((96, 96), Image.Resampling.BILINEAR)
    diff = ImageChops.difference(ga, gb)
    mad = float(ImageStat.Stat(diff).mean[0])  # 0..255
    # Normalize onto a scale comparable to optical-flow pixels/frame (~0..15)
    motion_est = mad / 8.0
    return motion_est, mad


def detect_shot_boundaries_from_scores(
    timestamps: list[float],
    hist_deltas: list[float],
    luma_deltas: list[float],
    duration: float,
    extra_cuts: list[float] | None = None,
    hist_threshold: float = 0.32,
    combined_threshold: float = 0.42,
    min_shot_duration: float = 0.25,
) -> list[tuple[float, float]]:
    """Combine histogram/luma deltas and optional FFmpeg scdet cuts into clean shot intervals."""
    if duration <= 0.0:
        return [(0.0, 0.0)]

    cut_times: list[float] = []
    # Adaptive threshold floor based on episode median delta
    if hist_deltas:
        sorted_h = sorted(hist_deltas)
        median_h = sorted_h[len(sorted_h) // 2]
        adaptive_hist = max(hist_threshold, median_h * 2.4 + 0.08)
    else:
        adaptive_hist = hist_threshold

    for idx in range(1, len(timestamps)):
        h_d = hist_deltas[idx] if idx < len(hist_deltas) else 0.0
        l_d = luma_deltas[idx] if idx < len(luma_deltas) else 0.0
        combined = h_d * 0.75 + min(1.0, l_d / 60.0) * 0.55
        if h_d >= adaptive_hist or combined >= combined_threshold:
            # Local peak suppression against immediate previous frame
            prev_h = hist_deltas[idx - 1] if idx - 1 >= 0 else 0.0
            if h_d >= prev_h * 0.9 or idx == 1:
                cut_times.append(timestamps[idx])

    if extra_cuts:
        for t in extra_cuts:
            if min_shot_duration < t < duration - min_shot_duration:
                cut_times.append(t)

    # Sort and merge cuts closer than min_shot_duration
    cut_times.sort()
    merged: list[float] = []
    for t in cut_times:
        if t < min_shot_duration or t > duration - min_shot_duration:
            continue
        if not merged or (t - merged[-1]) >= min_shot_duration:
            merged.append(round(t, 3))

    boundaries = [0.0] + merged + [round(duration, 3)]
    intervals: list[tuple[float, float]] = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if b - a >= 0.05:
            intervals.append((a, b))
    if not intervals:
        intervals = [(0.0, round(duration, 3))]
    return intervals


# --- Face / character detection and appearance clustering ---


def _extract_appearance_descriptor(img: Image.Image, bbox: tuple[float, float, float, float]) -> list[float]:
    """Compute a normalized face + upper-body clothing HSV descriptor for clustering."""
    w, h = img.size
    x, y, bw, bh = bbox
    x1 = max(0, int(x * w))
    y1 = max(0, int(y * h))
    x2 = min(w, int((x + bw) * w))
    y2 = min(h, int((y + bh) * h))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return []
    face_crop = img.crop((x1, y1, x2, y2))
    face_hist = _pil_color_histogram(face_crop)

    # Upper torso / outfit region below the face
    ty1 = min(h - 1, y2)
    ty2 = min(h, int(y2 + bh * 1.4))
    tx1 = max(0, int(x1 - bw * 0.35))
    tx2 = min(w, int(x2 + bw * 0.35))
    if ty2 > ty1 + 6 and tx2 > tx1 + 6:
        torso_crop = img.crop((tx1, ty1, tx2, ty2))
        torso_hist = _pil_color_histogram(torso_crop)
    else:
        torso_hist = [0.0] * len(face_hist)

    # Weight face features slightly higher than outfit
    return [v * 1.3 for v in face_hist] + [v * 0.8 for v in torso_hist]


def detect_faces_in_image(
    img_path: str,
    crop_dir: Path,
    shot_id: int,
) -> tuple[list[FaceDetection], str]:
    """Detect faces (OpenCV Haar cascade or skin/portrait heuristic) and classify shot scale."""
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    detections: list[FaceDetection] = []

    if cv2 is not None and np is not None:
        try:
            cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(cascade_path):
                cascade = cv2.CascadeClassifier(cascade_path)
                bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                min_dim = max(24, int(min(w, h) * 0.06))
                rects = cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.12,
                    minNeighbors=5,
                    minSize=(min_dim, min_dim),
                )
                for idx, (rx, ry, rw, rh) in enumerate(rects[:4]):
                    bbox = (rx / w, ry / h, rw / w, rh / h)
                    area_ratio = (rw * rh) / float(w * h)
                    # Save padded face + hair + collar crop for consistency strip
                    pad_x = int(rw * 0.35)
                    pad_top = int(rh * 0.45)
                    pad_bot = int(rh * 0.75)
                    cx1 = max(0, rx - pad_x)
                    cy1 = max(0, ry - pad_top)
                    cx2 = min(w, rx + rw + pad_x)
                    cy2 = min(h, ry + rh + pad_bot)
                    crop_path = str(crop_dir / f"shot_{shot_id:03d}_face_{idx}.jpg")
                    img.crop((cx1, cy1, cx2, cy2)).save(crop_path, quality=88)
                    desc = _extract_appearance_descriptor(img, bbox)
                    detections.append(
                        FaceDetection(
                            bbox=bbox,
                            area_ratio=area_ratio,
                            crop_path=crop_path,
                            descriptor=desc,
                        )
                    )
        except Exception as exc:
            logger.debug("OpenCV Haar face detection failed on %s: %s", img_path, exc)

    # Heuristic skin-cluster fallback when Haar finds nothing (common in dark/stylized/profile AI frames)
    if not detections:
        skin_bbox = _heuristic_skin_portrait_bbox(img)
        if skin_bbox is not None:
            x, y, bw, bh = skin_bbox
            area_ratio = bw * bh
            cx1 = max(0, int((x - bw * 0.25) * w))
            cy1 = max(0, int((y - bh * 0.3) * h))
            cx2 = min(w, int((x + bw * 1.25) * w))
            cy2 = min(h, int((y + bh * 1.6) * h))
            crop_path = str(crop_dir / f"shot_{shot_id:03d}_face_0.jpg")
            img.crop((cx1, cy1, cx2, cy2)).save(crop_path, quality=88)
            desc = _extract_appearance_descriptor(img, skin_bbox)
            detections.append(
                FaceDetection(
                    bbox=skin_bbox,
                    area_ratio=area_ratio,
                    crop_path=crop_path,
                    descriptor=desc,
                )
            )

    if detections:
        max_area = max(d.area_ratio for d in detections)
        max_h = max(d.bbox[3] for d in detections)
        if max_area >= 0.055 or max_h >= 0.26:
            scale = "close_up"
        elif max_area >= 0.015 or max_h >= 0.13:
            scale = "medium"
        else:
            scale = "wide"
    else:
        scale = "wide"

    return detections, scale


def _heuristic_skin_portrait_bbox(img: Image.Image) -> tuple[float, float, float, float] | None:
    """Fast pure-Pillow upper-frame skin-tone cluster detector as fallback."""
    small = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    pixels = small.load()
    xs: list[int] = []
    ys: list[int] = []
    # Restrict search to upper 75% of frame where faces appear
    for y in range(2, 50):
        for x in range(4, 60):
            r, g, b = pixels[x, y]
            if r > 95 and g > 40 and b > 20 and (max(r, g, b) - min(r, g, b)) > 15 and r > g and r > b and abs(r - g) > 12:
                xs.append(x)
                ys.append(y)
    count = len(xs)
    if count < 28 or count > 1800:
        return None
    xs.sort()
    ys.sort()
    # Trim 10% outliers for a tight face box
    lo = int(count * 0.1)
    hi = max(lo + 1, int(count * 0.9))
    x1, x2 = xs[lo], xs[hi - 1]
    y1, y2 = ys[lo], ys[hi - 1]
    bw = (x2 - x1 + 1) / 64.0
    bh = (y2 - y1 + 1) / 64.0
    if bw < 0.06 or bh < 0.06 or bw > 0.75 or bh > 0.75:
        return None
    aspect = bw / max(bh, 1e-4)
    if aspect < 0.35 or aspect > 2.4:
        return None
    return (x1 / 64.0, y1 / 64.0, bw, bh)


def cluster_character_detections(
    shots: list[ShotInfo],
    output_dir: Path,
    similarity_threshold: float = 0.80,
) -> list[CharacterCluster]:
    """Cluster recurring faces/outfits across shots and stitch consistency strips."""
    entries: list[tuple[ShotInfo, FaceDetection]] = []
    for shot in shots:
        for face in shot.faces:
            if face.descriptor and face.crop_path and os.path.exists(face.crop_path):
                entries.append((shot, face))

    if not entries:
        return []

    raw_clusters: list[dict[str, Any]] = []
    for shot, face in entries:
        best_idx = -1
        best_sim = -1.0
        for idx, cl in enumerate(raw_clusters):
            sim = cosine_similarity(face.descriptor, cl["centroid"])
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        if best_idx >= 0 and best_sim >= similarity_threshold:
            cl = raw_clusters[best_idx]
            cl["items"].append((shot, face))
            n = len(cl["items"])
            cl["centroid"] = [
                (c * (n - 1) + v) / n for c, v in zip(cl["centroid"], face.descriptor)
            ]
        else:
            raw_clusters.append(
                {
                    "centroid": list(face.descriptor),
                    "items": [(shot, face)],
                }
            )

    strips_dir = output_dir / "character_strips"
    strips_dir.mkdir(parents=True, exist_ok=True)
    clusters: list[CharacterCluster] = []
    cluster_num = 0
    for cl in raw_clusters:
        items: list[tuple[ShotInfo, FaceDetection]] = cl["items"]
        unique_shots: dict[int, tuple[ShotInfo, FaceDetection]] = {}
        for shot, face in items:
            if shot.shot_id not in unique_shots:
                unique_shots[shot.shot_id] = (shot, face)
        if len(unique_shots) < 2:
            continue
        cluster_num += 1
        cid = f"C{cluster_num}"
        ordered = [unique_shots[sid] for sid in sorted(unique_shots.keys())]
        shot_ids = [s.shot_id for s, _ in ordered]
        timestamps = [s.mid_time for s, _ in ordered]
        crop_paths = [f.crop_path for _, f in ordered if f.crop_path]

        # Compute intra-cluster appearance variance (1 - mean cosine similarity to centroid)
        centroid = cl["centroid"]
        dists = [1.0 - cosine_similarity(f.descriptor, centroid) for _, f in ordered]
        variance = sum(dists) / max(1, len(dists))

        strip_path = str(strips_dir / f"character_{cid}.jpg")
        _render_character_strip(cid, ordered[:8], strip_path)
        clusters.append(
            CharacterCluster(
                cluster_id=cid,
                shot_ids=shot_ids,
                timestamps=timestamps,
                crop_paths=crop_paths,
                strip_image_path=strip_path,
                appearance_variance=variance,
            )
        )

    return clusters


def _render_character_strip(
    cluster_id: str,
    appearances: list[tuple[ShotInfo, FaceDetection]],
    out_path: str,
    tile_size: int = 220,
) -> None:
    """Stitch recurring character appearances side-by-side with shot/timecode headers."""
    header_h = 30
    gap = 6
    n = len(appearances)
    canvas_w = n * tile_size + max(0, n - 1) * gap
    canvas_h = header_h + tile_size
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)

    for idx, (shot, face) in enumerate(appearances):
        x0 = idx * (tile_size + gap)
        label = f"{cluster_id} S{shot.shot_id:02d} {format_timecode(shot.mid_time)}"
        draw.rectangle([x0, 0, x0 + tile_size, header_h], fill=(32, 34, 42))
        draw.text((x0 + 6, 8), label, fill=(245, 245, 250))
        if face.crop_path and os.path.exists(face.crop_path):
            crop = Image.open(face.crop_path).convert("RGB")
            crop.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
            px = x0 + (tile_size - crop.width) // 2
            py = header_h + (tile_size - crop.height) // 2
            canvas.paste(crop, (px, py))

    canvas.save(out_path, quality=90)


def build_face_timeline_sheets(
    shots: list[ShotInfo],
    output_dir: Path,
    cols: int = 4,
    rows: int = 3,
    tile_size: int = 280,
    max_sheets: int = 3,
) -> list[str]:
    """Build chronological high-res character portrait sheets across all face-bearing shots.

    Unlike appearance-clustered strips (which can drop a drifted shot into an orphan 1-shot cluster),
    chronological portrait sheets place every character appearance side-by-side in episode order so a
    vision model can directly catch face/identity drift, disappearing eye bags/wounds, wet->dry flips,
    and within-scene hair/wardrobe breaks.
    """
    entries: list[tuple[ShotInfo, str]] = []
    for shot in shots:
        if shot.faces:
            # Pick the largest face crop in the shot
            best_face = max(shot.faces, key=lambda f: f.area_ratio)
            if best_face.crop_path and os.path.exists(best_face.crop_path):
                entries.append((shot, best_face.crop_path))
                continue
        # Fallback: include upper-center crop for close_up/medium shots if Haar missed a dark/profile face
        if shot.shot_scale in {"close_up", "medium"}:
            mid_kf = _shot_keyframe_path(shot, "mid")
            if mid_kf and os.path.exists(mid_kf):
                entries.append((shot, mid_kf))

    if len(entries) < 2:
        return []

    per_sheet = cols * rows
    max_tiles = per_sheet * max_sheets
    if len(entries) > max_tiles:
        # Uniformly subsample while preserving first and last appearances
        step = (len(entries) - 1) / float(max_tiles - 1)
        entries = [entries[int(round(i * step))] for i in range(max_tiles)]

    sheets_dir = output_dir / "face_timeline"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    header_h = 30
    gap = 8
    sheet_paths: list[str] = []

    for sheet_idx, start_i in enumerate(range(0, len(entries), per_sheet), start=1):
        chunk = entries[start_i : start_i + per_sheet]
        actual_rows = math.ceil(len(chunk) / cols)
        canvas_w = cols * tile_size + (cols + 1) * gap
        canvas_h = actual_rows * (tile_size + header_h) + (actual_rows + 1) * gap
        canvas = Image.new("RGB", (canvas_w, canvas_h), (16, 18, 24))
        draw = ImageDraw.Draw(canvas)

        for idx, (shot, img_path) in enumerate(chunk):
            r, c = divmod(idx, cols)
            x = gap + c * (tile_size + gap)
            y = gap + r * (tile_size + header_h + gap)
            draw.rectangle([x, y, x + tile_size, y + header_h], fill=(32, 36, 48))
            label = f"S{shot.shot_id:02d} {format_timecode(shot.mid_time)}"
            draw.text((x + 8, y + 8), label, fill=(248, 250, 252))
            try:
                im = Image.open(img_path).convert("RGB")
                # Center-crop upper portrait if it's a full vertical frame fallback
                if im.height > im.width * 1.35:
                    top_h = int(im.height * 0.65)
                    im = im.crop((0, 0, im.width, top_h))
                im.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
                px = x + (tile_size - im.width) // 2
                py = y + header_h + (tile_size - im.height) // 2
                canvas.paste(im, (px, py))
            except Exception:
                continue

        out_path = str(sheets_dir / f"face_timeline_{sheet_idx:02d}.jpg")
        canvas.save(out_path, quality=92)
        sheet_paths.append(out_path)

    return sheet_paths


# --- Adjacent shot-pair comparison grids & episode storyboard contact sheets ---


def _shot_keyframe_path(shot: ShotInfo, role: str) -> str | None:
    if not shot.keyframes:
        return None
    for kf in shot.keyframes:
        if kf.get("role") == role and kf.get("path") and os.path.exists(kf["path"]):
            return str(kf["path"])
    # Fallback to first or last available keyframe
    if role == "end":
        return str(shot.keyframes[-1]["path"])
    return str(shot.keyframes[0]["path"])


def build_shot_pair_grids(shots: list[ShotInfo], output_dir: Path, target_h: int = 512) -> list[ShotPairGrid]:
    """Create side-by-side comparison grids for every adjacent shot pair."""
    pairs_dir = output_dir / "shot_pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    grids: list[ShotPairGrid] = []

    for idx in range(len(shots) - 1):
        shot_a = shots[idx]
        shot_b = shots[idx + 1]
        path_a = _shot_keyframe_path(shot_a, "end")
        path_b = _shot_keyframe_path(shot_b, "start")
        if not path_a or not path_b:
            continue

        img_a = Image.open(path_a).convert("RGB")
        img_b = Image.open(path_b).convert("RGB")
        scale_a = target_h / max(1, img_a.height)
        scale_b = target_h / max(1, img_b.height)
        wa = max(64, int(round(img_a.width * scale_a)))
        wb = max(64, int(round(img_b.width * scale_b)))
        img_a = img_a.resize((wa, target_h), Image.Resampling.LANCZOS)
        img_b = img_b.resize((wb, target_h), Image.Resampling.LANCZOS)

        header_h = 34
        divider = 6
        canvas = Image.new("RGB", (wa + divider + wb, header_h + target_h), (18, 18, 22))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas.width, header_h], fill=(28, 30, 38))
        header_text = (
            f"S{shot_a.shot_id:02d} end ({format_timecode(shot_a.end_time)})  -->  "
            f"S{shot_b.shot_id:02d} start ({format_timecode(shot_b.start_time)}) | "
            f"dLuma={shot_b.brightness_delta_prev:+.1f} dHist={shot_b.histogram_delta_prev:.2f}"
        )
        draw.text((10, 10), header_text, fill=(245, 245, 250))
        canvas.paste(img_a, (0, header_h))
        draw.rectangle([wa, header_h, wa + divider, header_h + target_h], fill=(220, 60, 60))
        canvas.paste(img_b, (wa + divider, header_h))

        out_path = str(pairs_dir / f"pair_{idx + 1:03d}_S{shot_a.shot_id:02d}_S{shot_b.shot_id:02d}.jpg")
        canvas.save(out_path, quality=88)
        grids.append(
            ShotPairGrid(
                pair_index=idx + 1,
                shot_a_id=shot_a.shot_id,
                shot_b_id=shot_b.shot_id,
                boundary_time=round(shot_b.start_time, 3),
                image_path=out_path,
                brightness_jump=round(shot_b.brightness_delta_prev, 2),
                histogram_delta=round(shot_b.histogram_delta_prev, 4),
            )
        )

    return grids


def build_grouped_pair_sheets(
    pair_grids: list[ShotPairGrid],
    output_dir: Path,
    pairs_per_sheet: int = 4,
    max_sheet_width: int = 1400,
) -> list[str]:
    """Pack adjacent shot-pair comparisons into 2x2 sheets for cost-efficient VLM review."""
    if not pair_grids:
        return []
    sheets_dir = output_dir / "pair_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths: list[str] = []

    for sheet_idx in range(0, len(pair_grids), pairs_per_sheet):
        chunk = pair_grids[sheet_idx : sheet_idx + pairs_per_sheet]
        imgs = [Image.open(g.image_path).convert("RGB") for g in chunk]
        cols = 2 if len(imgs) > 1 else 1
        rows = math.ceil(len(imgs) / cols)
        gap = 10
        cell_w = min(max(im.width for im in imgs), (max_sheet_width - gap * (cols + 1)) // cols)
        resized: list[Image.Image] = []
        for im in imgs:
            scale = cell_w / max(1, im.width)
            nh = max(64, int(round(im.height * scale)))
            resized.append(im.resize((cell_w, nh), Image.Resampling.LANCZOS))
        cell_h = max(im.height for im in resized)
        canvas_w = cols * cell_w + (cols + 1) * gap
        canvas_h = rows * cell_h + (rows + 1) * gap
        canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 14, 18))
        for i, im in enumerate(resized):
            r, c = divmod(i, cols)
            x = gap + c * (cell_w + gap)
            y = gap + r * (cell_h + gap)
            canvas.paste(im, (x, y))
        out_path = str(sheets_dir / f"pair_sheet_{sheet_idx // pairs_per_sheet + 1:02d}.jpg")
        canvas.save(out_path, quality=88)
        sheet_paths.append(out_path)

    return sheet_paths


def build_storyboard_contact_sheets(
    shots: list[ShotInfo],
    output_dir: Path,
    cols: int = 3,
    rows: int = 3,
    tile_w: int = 320,
) -> list[str]:
    """Create labeled storyboard contact sheets covering every shot midpoint."""
    if not shots:
        return []
    sheets_dir = output_dir / "storyboards"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    sheet_paths: list[str] = []

    for start_idx in range(0, len(shots), per_sheet):
        chunk = shots[start_idx : start_idx + per_sheet]
        tiles: list[tuple[ShotInfo, Image.Image]] = []
        for shot in chunk:
            kf_path = _shot_keyframe_path(shot, "mid")
            if not kf_path:
                continue
            im = Image.open(kf_path).convert("RGB")
            scale = tile_w / max(1, im.width)
            th = max(80, min(580, int(round(im.height * scale))))
            tiles.append((shot, im.resize((tile_w, th), Image.Resampling.LANCZOS)))
        if not tiles:
            continue

        header_h = 30
        gap = 8
        tile_h = max(im.height for _, im in tiles)
        actual_rows = math.ceil(len(tiles) / cols)
        canvas_w = cols * tile_w + (cols + 1) * gap
        canvas_h = actual_rows * (tile_h + header_h) + (actual_rows + 1) * gap
        canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 15, 20))
        draw = ImageDraw.Draw(canvas)

        for i, (shot, im) in enumerate(tiles):
            r, c = divmod(i, cols)
            x = gap + c * (tile_w + gap)
            y = gap + r * (tile_h + header_h + gap)
            draw.rectangle([x, y, x + tile_w, y + header_h], fill=(30, 32, 42))
            static_tag = " STATIC" if shot.is_static else ""
            label = (
                f"S{shot.shot_id:02d} {format_timecode(shot.start_time)} "
                f"({shot.duration:.1f}s) [{shot.shot_scale.upper()}]{static_tag}"
            )
            draw.text((x + 6, y + 8), label, fill=(245, 245, 250))
            canvas.paste(im, (x, y + header_h))

        out_path = str(sheets_dir / f"storyboard_{start_idx // per_sheet + 1:02d}.jpg")
        canvas.save(out_path, quality=86)
        sheet_paths.append(out_path)

    return sheet_paths


# --- Main VideoDecomposer ---


class VideoDecomposer:
    """Decomposes a single MP4 into shots, optical flow, keyframes, grids, and character clusters."""

    def __init__(
        self,
        sample_fps: float = 4.0,
        keyframe_max_height: int = 960,
        min_shot_duration: float = 0.25,
        static_motion_threshold: float = 0.35,
    ) -> None:
        self.sample_fps = sample_fps
        self.keyframe_max_height = keyframe_max_height
        self.min_shot_duration = min_shot_duration
        self.static_motion_threshold = static_motion_threshold

    def decompose(self, video_path: str, work_dir: str, *, build_grids: bool = True) -> DecompositionResult:
        """Run full video decomposition and write visual artifacts under work_dir."""
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        metadata = probe_video(video_path)

        ffmpeg = find_ffmpeg()
        if ffmpeg:
            # Fast single-pass FFmpeg downscaled decode (~15-20x faster than random H.264 OpenCV seeks)
            backend = "ffmpeg+opencv" if (cv2 is not None and np is not None) else "ffmpeg+pillow"
            samples, extra_cuts, frame_map = self._sample_with_ffmpeg(video_path, metadata, work)
            shots = self._build_shots(metadata, samples, extra_cuts)
            self._extract_keyframes_from_map(shots, work, frame_map)
        elif cv2 is not None and np is not None:
            backend = "opencv"
            samples, extra_cuts = self._sample_with_opencv(video_path, metadata, use_ffmpeg_scdet=False)
            shots = self._build_shots(metadata, samples, extra_cuts)
            self._extract_keyframes_opencv_or_ffmpeg(video_path, metadata, shots, work, ffmpeg)
        elif find_gstreamer():
            backend = "gstreamer+pillow"
            samples, frame_map = self._sample_with_gstreamer(video_path, metadata, work)
            shots = self._build_shots(metadata, samples, extra_cuts=[])
            self._extract_keyframes_from_map(shots, work, frame_map)
        else:
            raise RuntimeError(
                "No video decoding backend available. Install opencv-python-headless/ffmpeg or gstreamer."
            )

        # Face detection, shot scale classification, and character clustering
        crops_dir = work / "face_crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        for shot in shots:
            mid_kf = _shot_keyframe_path(shot, "mid")
            if mid_kf:
                faces, scale = detect_faces_in_image(mid_kf, crops_dir, shot.shot_id)
                shot.faces = faces
                shot.shot_scale = scale

        character_clusters = cluster_character_detections(shots, work)
        face_timeline_sheets = build_face_timeline_sheets(shots, work)
        if build_grids:
            pair_grids = build_shot_pair_grids(shots, work)
            grouped_pair_sheets = build_grouped_pair_sheets(pair_grids, work)
            contact_sheets = build_storyboard_contact_sheets(shots, work)
        else:
            pair_grids = []
            grouped_pair_sheets = []
            contact_sheets = []

        return DecompositionResult(
            metadata=metadata,
            shots=shots,
            shot_pair_grids=pair_grids,
            grouped_pair_sheet_paths=grouped_pair_sheets,
            contact_sheet_paths=contact_sheets,
            character_clusters=character_clusters,
            work_dir=str(work),
            backend=backend,
            face_timeline_sheet_paths=face_timeline_sheets,
        )

    def _sample_with_opencv(
        self,
        video_path: str,
        metadata: VideoMetadata,
        use_ffmpeg_scdet: bool = True,
    ) -> tuple[list[FrameSample], list[float]]:
        """Sample frames via OpenCV with Farneback optical flow and HSV histogram deltas."""
        extra_cuts = detect_ffmpeg_scene_cuts(video_path) if use_ffmpeg_scdet else []
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {video_path}")

        step = max(1, int(round(metadata.fps / max(0.5, self.sample_fps))))
        samples: list[FrameSample] = []
        prev_gray = None
        prev_hist = None
        frame_idx = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    ts = frame_idx / max(1.0, metadata.fps)
                    small = cv2.resize(frame, (160, 160), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

                    hist_cv = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
                    hist_cv = hist_cv.flatten().astype("float64")
                    total = float(hist_cv.sum()) or 1.0
                    hist = (hist_cv / total).tolist()

                    b_mean = float(gray.mean())
                    b_std = float(gray.std())
                    lap = cv2.Laplacian(gray, cv2.CV_64F)
                    sharpness = float(lap.var())

                    # Center saliency via Laplacian energy
                    h_g, w_g = gray.shape
                    abs_lap = np.abs(lap)
                    center_e = float(abs_lap[h_g // 4 : (3 * h_g) // 4, w_g // 4 : (3 * w_g) // 4].mean())
                    total_e = float(abs_lap.mean()) + 1e-6
                    center_saliency = min(1.0, max(0.0, (center_e / total_e) * 0.5))

                    motion = 0.0
                    luma_delta = 0.0
                    hist_delta = 0.0
                    if prev_gray is not None and prev_hist is not None:
                        flow = cv2.calcOpticalFlowFarneback(
                            prev_gray,
                            gray,
                            None,
                            pyr_scale=0.5,
                            levels=3,
                            winsize=13,
                            iterations=3,
                            poly_n=5,
                            poly_sigma=1.1,
                            flags=0,
                        )
                        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                        motion = float(mag.mean())
                        luma_delta = float(np.abs(gray.astype("float32") - prev_gray.astype("float32")).mean())
                        hist_delta = histogram_bhattacharyya_distance(prev_hist, hist)

                    samples.append(
                        FrameSample(
                            time=ts,
                            frame_index=frame_idx,
                            brightness_mean=b_mean,
                            brightness_std=b_std,
                            sharpness=sharpness,
                            center_saliency=center_saliency,
                            histogram=hist,
                            motion_from_prev=motion,
                            luma_delta_prev=luma_delta,
                            hist_delta_prev=hist_delta,
                        )
                    )
                    prev_gray = gray
                    prev_hist = hist
                frame_idx += 1
        finally:
            cap.release()

        return samples, extra_cuts

    def _sample_with_ffmpeg(
        self,
        video_path: str,
        metadata: VideoMetadata,
        work: Path,
    ) -> tuple[list[FrameSample], list[float], list[tuple[float, str]]]:
        """Extract analysis frames via FFmpeg and analyze with Pillow."""
        ffmpeg = find_ffmpeg()
        assert ffmpeg is not None
        extra_cuts = detect_ffmpeg_scene_cuts(video_path)
        sample_dir = work / "_analysis_frames"
        sample_dir.mkdir(parents=True, exist_ok=True)
        pattern = str(sample_dir / "frame_%05d.jpg")
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={self.sample_fps},scale=-2:'min({self.keyframe_max_height},ih)'",
            "-an",
            "-q:v",
            "4",
            pattern,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg frame sampling failed: {proc.stderr.strip()}")
        frame_files = sorted(sample_dir.glob("frame_*.jpg"))
        samples, frame_map = self._analyze_extracted_frames(frame_files, metadata)
        return samples, extra_cuts, frame_map

    def _sample_with_gstreamer(
        self,
        video_path: str,
        metadata: VideoMetadata,
        work: Path,
    ) -> tuple[list[FrameSample], list[tuple[float, str]]]:
        """Extract analysis frames via gst-launch-1.0 and analyze with Pillow."""
        gst = find_gstreamer()
        assert gst is not None
        sample_dir = work / "_analysis_frames"
        sample_dir.mkdir(parents=True, exist_ok=True)
        out_pattern = str(sample_dir / "frame_%05d.jpg")
        fps_int = max(1, int(round(self.sample_fps)))
        scale_pipeline: list[str] = []
        if (
            metadata.width > 0
            and metadata.height > 0
            and metadata.height > self.keyframe_max_height
        ):
            target_h = (self.keyframe_max_height // 2) * 2
            target_w = max(2, (int(round(metadata.width * target_h / metadata.height)) // 2) * 2)
            scale_pipeline = [
                "videoscale",
                "!",
                f"video/x-raw,width={target_w},height={target_h}",
                "!",
            ]

        cmd = [
            gst,
            "-q",
            "filesrc",
            f"location={Path(video_path).resolve()}",
            "!",
            "qtdemux",
            "name=demux",
            "demux.video_0",
            "!",
            "queue",
            "!",
            "decodebin",
            "!",
            "videorate",
            "!",
            f"video/x-raw,framerate={fps_int}/1",
            "!",
            "videoconvert",
            "!",
            *scale_pipeline,
            "jpegenc",
            "quality=90",
            "!",
            "multifilesink",
            f"location={out_pattern}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if proc.returncode != 0:
            # Fallback for non-MP4/QuickTime containers
            fallback_cmd = [
                gst,
                "-q",
                "filesrc",
                f"location={Path(video_path).resolve()}",
                "!",
                "decodebin",
                "!",
                "videorate",
                "!",
                f"video/x-raw,framerate={fps_int}/1",
                "!",
                "videoconvert",
                "!",
                "jpegenc",
                "quality=90",
                "!",
                "multifilesink",
                f"location={out_pattern}",
            ]
            proc = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=180, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"GStreamer frame extraction failed: {proc.stderr.strip()}")
        frame_files = sorted(sample_dir.glob("frame_*.jpg"))
        if not frame_files:
            raise RuntimeError(f"GStreamer extracted zero frames from {video_path}")
        return self._analyze_extracted_frames(frame_files, metadata)

    def _analyze_extracted_frames(
        self,
        frame_files: list[Path],
        metadata: VideoMetadata,
    ) -> tuple[list[FrameSample], list[tuple[float, str]]]:
        """Analyze a sorted sequence of JPEG frames using Pillow."""
        samples: list[FrameSample] = []
        frame_map: list[tuple[float, str]] = []
        prev_img: Image.Image | None = None
        prev_hist: list[float] | None = None

        n = len(frame_files)
        effective_dt = (metadata.duration / max(1, n)) if metadata.duration > 0 else (1.0 / self.sample_fps)

        for idx, fpath in enumerate(frame_files):
            ts = min(metadata.duration, idx * effective_dt) if metadata.duration > 0 else idx / self.sample_fps
            img = Image.open(fpath).convert("RGB")
            b_mean, b_std, sharpness, center_sal, hist = compute_frame_metrics_pil(img)
            motion = 0.0
            luma_delta = 0.0
            hist_delta = 0.0
            if prev_img is not None and prev_hist is not None:
                motion, luma_delta = compute_pair_motion_pil(prev_img, img)
                hist_delta = histogram_bhattacharyya_distance(prev_hist, hist)

            samples.append(
                FrameSample(
                    time=ts,
                    frame_index=int(round(ts * metadata.fps)),
                    brightness_mean=b_mean,
                    brightness_std=b_std,
                    sharpness=sharpness,
                    center_saliency=center_sal,
                    histogram=hist,
                    motion_from_prev=motion,
                    luma_delta_prev=luma_delta,
                    hist_delta_prev=hist_delta,
                )
            )
            frame_map.append((ts, str(fpath)))
            prev_img = img
            prev_hist = hist

        return samples, frame_map

    def _build_shots(
        self,
        metadata: VideoMetadata,
        samples: list[FrameSample],
        extra_cuts: list[float],
    ) -> list[ShotInfo]:
        """Partition sampled frames into contiguous shots and aggregate shot-level metrics."""
        timestamps = [s.time for s in samples]
        hist_deltas = [s.hist_delta_prev for s in samples]
        luma_deltas = [s.luma_delta_prev for s in samples]

        duration = metadata.duration
        if duration <= 0.0 and timestamps:
            duration = timestamps[-1] + 1.0 / max(1.0, self.sample_fps)
            metadata.duration = duration

        intervals = detect_shot_boundaries_from_scores(
            timestamps=timestamps,
            hist_deltas=hist_deltas,
            luma_deltas=luma_deltas,
            duration=duration,
            extra_cuts=extra_cuts,
            min_shot_duration=self.min_shot_duration,
        )

        shots: list[ShotInfo] = []
        prev_brightness: float | None = None
        prev_end_hist: list[float] | None = None

        for shot_idx, (start_t, end_t) in enumerate(intervals, start=1):
            shot_dur = max(0.0, end_t - start_t)
            mid_t = start_t + shot_dur * 0.5
            in_shot = [s for s in samples if start_t <= s.time < end_t]
            if not in_shot and samples:
                nearest = min(samples, key=lambda s: abs(s.time - mid_t))
                in_shot = [nearest]

            # Exclude the very first sample's cut-transition delta when measuring intra-shot motion
            intra_motions = [s.motion_from_prev for s in in_shot[1:]] if len(in_shot) > 1 else [0.0]
            mean_motion = sum(intra_motions) / max(1, len(intra_motions))
            peak_motion = max(intra_motions) if intra_motions else 0.0
            if len(intra_motions) > 1:
                motion_var = sum((m - mean_motion) ** 2 for m in intra_motions) / len(intra_motions)
            else:
                motion_var = 0.0

            b_mean = sum(s.brightness_mean for s in in_shot) / max(1, len(in_shot))
            b_std = sum(s.brightness_std for s in in_shot) / max(1, len(in_shot))
            sharpness = sum(s.sharpness for s in in_shot) / max(1, len(in_shot))
            center_sal = sum(s.center_saliency for s in in_shot) / max(1, len(in_shot))

            b_delta_prev = (b_mean - prev_brightness) if prev_brightness is not None else 0.0
            first_hist = in_shot[0].histogram if in_shot else []
            h_delta_prev = (
                histogram_bhattacharyya_distance(prev_end_hist, first_hist)
                if prev_end_hist is not None and first_hist
                else 0.0
            )

            shots.append(
                ShotInfo(
                    shot_id=shot_idx,
                    start_time=round(start_t, 3),
                    end_time=round(end_t, 3),
                    duration=round(shot_dur, 3),
                    mid_time=round(mid_t, 3),
                    start_frame=int(round(start_t * metadata.fps)),
                    end_frame=int(round(end_t * metadata.fps)),
                    mean_motion=mean_motion,
                    peak_motion=peak_motion,
                    motion_variance=motion_var,
                    is_static=mean_motion < self.static_motion_threshold and peak_motion < (self.static_motion_threshold * 2.2),
                    brightness_mean=b_mean,
                    brightness_std=b_std,
                    brightness_delta_prev=b_delta_prev,
                    sharpness=sharpness,
                    histogram_delta_prev=h_delta_prev,
                    center_saliency=center_sal,
                )
            )
            prev_brightness = b_mean
            if in_shot:
                prev_end_hist = in_shot[-1].histogram

        return shots

    def _keyframe_schedule(self, shot: ShotInfo) -> list[tuple[str, float]]:
        """Choose 1-3 keyframe timestamps (start, mid, end) based on shot duration."""
        if shot.duration < 0.7:
            return [("mid", shot.mid_time)]
        if shot.duration < 1.6:
            return [
                ("start", shot.start_time + shot.duration * 0.2),
                ("end", shot.start_time + shot.duration * 0.8),
            ]
        return [
            ("start", shot.start_time + shot.duration * 0.15),
            ("mid", shot.mid_time),
            ("end", shot.start_time + shot.duration * 0.85),
        ]

    def _save_highres_image(self, img: Image.Image, out_path: Path) -> None:
        if img.height > self.keyframe_max_height:
            scale = self.keyframe_max_height / float(img.height)
            nw = max(1, int(round(img.width * scale)))
            img = img.resize((nw, self.keyframe_max_height), Image.Resampling.LANCZOS)
        img.save(str(out_path), quality=90)

    def _extract_keyframes_opencv_or_ffmpeg(
        self,
        video_path: str,
        metadata: VideoMetadata,
        shots: list[ShotInfo],
        work: Path,
        ffmpeg: str | None,
    ) -> None:
        kf_dir = work / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video_path))
        try:
            for shot in shots:
                kfs: list[dict[str, Any]] = []
                for role, ts in self._keyframe_schedule(shot):
                    out_path = kf_dir / f"shot_{shot.shot_id:03d}_{role}.jpg"
                    target_frame = min(
                        max(0, metadata.frame_count - 1),
                        int(round(ts * metadata.fps)),
                    )
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        self._save_highres_image(Image.fromarray(rgb), out_path)
                        kfs.append({"role": role, "time": round(ts, 3), "path": str(out_path)})
                    elif ffmpeg:
                        if self._ffmpeg_grab_frame(ffmpeg, video_path, ts, out_path):
                            kfs.append({"role": role, "time": round(ts, 3), "path": str(out_path)})
                shot.keyframes = kfs
        finally:
            cap.release()

    def _ffmpeg_grab_frame(self, ffmpeg: str, video_path: str, ts: float, out_path: Path) -> bool:
        vf = f"scale=-2:'min({self.keyframe_max_height},ih)'"
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, ts):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-q:v",
            "2",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc.returncode == 0 and out_path.exists()

    def _extract_keyframes_ffmpeg(
        self,
        video_path: str,
        metadata: VideoMetadata,
        shots: list[ShotInfo],
        work: Path,
        ffmpeg: str,
        fallback_frames: list[tuple[float, str]],
    ) -> None:
        kf_dir = work / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        for shot in shots:
            kfs: list[dict[str, Any]] = []
            for role, ts in self._keyframe_schedule(shot):
                out_path = kf_dir / f"shot_{shot.shot_id:03d}_{role}.jpg"
                if self._ffmpeg_grab_frame(ffmpeg, video_path, ts, out_path):
                    kfs.append({"role": role, "time": round(ts, 3), "path": str(out_path)})
                elif fallback_frames:
                    nearest_path = min(fallback_frames, key=lambda pair: abs(pair[0] - ts))[1]
                    self._save_highres_image(Image.open(nearest_path).convert("RGB"), out_path)
                    kfs.append({"role": role, "time": round(ts, 3), "path": str(out_path)})
            shot.keyframes = kfs

    def _extract_keyframes_from_map(
        self,
        shots: list[ShotInfo],
        work: Path,
        frame_map: list[tuple[float, str]],
    ) -> None:
        kf_dir = work / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        for shot in shots:
            kfs: list[dict[str, Any]] = []
            for role, ts in self._keyframe_schedule(shot):
                out_path = kf_dir / f"shot_{shot.shot_id:03d}_{role}.jpg"
                nearest_path = min(frame_map, key=lambda pair: abs(pair[0] - ts))[1]
                self._save_highres_image(Image.open(nearest_path).convert("RGB"), out_path)
                kfs.append({"role": role, "time": round(ts, 3), "path": str(out_path)})
            shot.keyframes = kfs


def decompose_video(video_path: str, work_dir: str, **kwargs: Any) -> DecompositionResult:
    """Convenience entry point to decompose an MP4 file."""
    return VideoDecomposer(**kwargs).decompose(video_path, work_dir)
