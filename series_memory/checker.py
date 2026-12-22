"""SeriesConsistencyChecker: GStreamer/FFmpeg keyframe decoding, pluggable VLM client,
deterministic offline cast face/wardrobe visual drift detector, and series bible
non-negotiable violation checker.

Outputs issues strictly compliant with the shared issue schema:
  {"time": float, "timecode": "m:ss.s", "category": str, "severity": "critical"|"minor", "description": str}
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Optional, Protocol, Sequence
import urllib.request

from PIL import Image

from .bible import NonNegotiableRule, SeriesBible
from .cast_matcher import (
    CastCatalog,
    ImageDescriptor,
    descriptor_similarity,
    extract_frame_regions,
    score_regions_against_look,
)
from .memory_bank import (
    CharacterMemoryRecord,
    ObservedVisualMemory,
    SeriesAutoMatchResult,
    SeriesMemoryBank,
    SeriesMemoryRecord,
    _infer_gender_leads,
    _resolve_note_characters,
    _score_regions_against_observed,
    parse_episode_number,
)


VALID_SEVERITIES = {"critical", "minor"}
CANONICAL_CATEGORIES = {
    "Character consistency",
    "Continuity",
    "Visual defects",
    "Audio",
    "Story",
}


def format_timecode(seconds: float) -> str:
    """Format seconds as 'm:ss.s' (matching strategist notes.json convention)."""
    clamped = max(0.0, float(seconds))
    total_tenths = int(round(clamped * 10.0))
    minutes = total_tenths // 600
    rem_tenths = total_tenths % 600
    secs = rem_tenths // 10
    tenths = rem_tenths % 10
    return f"{minutes}:{secs:02d}.{tenths}"


def parse_timecode(tc: str) -> float:
    """Parse 'm:ss.s' or 'hh:mm:ss.s' timecode string into float seconds."""
    s = tc.strip()
    if not s:
        return 0.0
    parts = s.split(":")
    try:
        if len(parts) == 2:
            return round(int(parts[0]) * 60.0 + float(parts[1]), 2)
        if len(parts) == 3:
            return round(int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2]), 2)
        return round(float(s), 2)
    except ValueError:
        return 0.0


def normalize_category(raw_cat: str) -> str:
    """Map free-form category labels onto canonical shared categories."""
    c = raw_cat.strip()
    if c in CANONICAL_CATEGORIES:
        return c
    low = c.lower()
    if any(k in low for k in ("character", "cast", "face", "identity", "wardrobe", "outfit")):
        return "Character consistency"
    if any(k in low for k in ("continuity", "prop", "location", "lighting")):
        return "Continuity"
    if any(k in low for k in ("defect", "visual", "vfx", "glitch", "hand", "dark")):
        return "Visual defects"
    if any(k in low for k in ("audio", "voice", "v.o", "vo", "sound", "tone", "dialogue")):
        return "Audio"
    if any(k in low for k in ("story", "hook", "pacing", "duration", "arc", "bible")):
        return "Story"
    return "Continuity"


def normalize_severity(raw_sev: str) -> str:
    low = str(raw_sev or "").strip().lower()
    if low in VALID_SEVERITIES:
        return low
    if low in {"high", "major", "error", "fatal", "blocker"}:
        return "critical"
    return "minor"


@dataclass
class ReviewIssue:
    """Single review issue conforming to the shared issue schema."""

    time: float
    timecode: str
    category: str
    severity: str
    description: str
    extra_fields: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        time_sec: float,
        category: str,
        severity: str,
        description: str,
        extra_fields: Optional[dict[str, Any]] = None,
    ) -> "ReviewIssue":
        t = round(max(0.0, float(time_sec)), 2)
        clean_desc = re.sub(r"\s+", " ", str(description)).strip()
        if clean_desc and clean_desc[-1] not in ".!?":
            clean_desc += "."
        return cls(
            time=t,
            timecode=format_timecode(t),
            category=normalize_category(category),
            severity=normalize_severity(severity),
            description=clean_desc,
            extra_fields=dict(extra_fields) if extra_fields else {},
        )

    def to_dict(self, preserve_extra: bool = False) -> dict[str, Any]:
        base: dict[str, Any] = {}
        if preserve_extra and self.extra_fields:
            base.update(self.extra_fields)
        base.update(
            {
                "time": round(self.time, 2),
                "timecode": self.timecode,
                "category": self.category,
                "severity": self.severity,
                "description": self.description,
            }
        )
        return base


def validate_issue_schema(issue: dict[str, Any]) -> bool:
    """Verify an issue dict satisfies the shared issue schema contract."""
    required = ("time", "timecode", "category", "severity", "description")
    if not isinstance(issue, dict):
        return False
    for k in required:
        if k not in issue:
            return False
    if not isinstance(issue["time"], (int, float)) or float(issue["time"]) < 0.0:
        return False
    if not isinstance(issue["timecode"], str) or not re.match(r"^\d+:\d{2}\.\d$", issue["timecode"]):
        return False
    if not isinstance(issue["category"], str) or not issue["category"].strip():
        return False
    if issue["severity"] not in VALID_SEVERITIES:
        return False
    if not isinstance(issue["description"], str) or not issue["description"].strip():
        return False
    return True


@dataclass
class DecodedFrame:
    """Single decoded video keyframe with timestamp and PIL RGB image."""

    index: int
    timestamp: float
    timecode: str
    image: Image.Image


# ---------------------------------------------------------------------------
# GStreamer / FFmpeg Keyframe Decoder & MP4 Test Synthesis Helper
# ---------------------------------------------------------------------------


def decode_video_keyframes(
    video_path: str | Path,
    sample_fps: float = 1.0,
    max_frames: int = 300,
) -> tuple[list[DecodedFrame], float]:
    """Decode keyframes from an .mp4 video via GStreamer (PyGObject or gst-launch-1.0)
    with FFmpeg CLI fallback. Returns (decoded_frames, total_duration_seconds).
    """
    vpath = Path(video_path).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    errors: list[str] = []

    # 1. Primary: in-process GStreamer pipeline via PyGObject (handles spaces/apostrophes safely)
    try:
        return _decode_via_pygobject_gst(vpath, sample_fps=sample_fps, max_frames=max_frames)
    except Exception as exc:
        errors.append(f"PyGObject Gst failed: {exc}")

    # 2. Fallback: gst-launch-1.0 subprocess
    if shutil.which("gst-launch-1.0"):
        try:
            return _decode_via_gst_launch_cli(vpath, sample_fps=sample_fps, max_frames=max_frames)
        except Exception as exc:
            errors.append(f"gst-launch-1.0 failed: {exc}")

    # 3. Fallback: ffmpeg subprocess
    if shutil.which("ffmpeg"):
        try:
            return _decode_via_ffmpeg_cli(vpath, sample_fps=sample_fps, max_frames=max_frames)
        except Exception as exc:
            errors.append(f"ffmpeg failed: {exc}")

    raise RuntimeError(f"Unable to decode video {vpath} via GStreamer or FFmpeg: {'; '.join(errors)}")


def _decode_via_pygobject_gst(
    video_path: Path,
    sample_fps: float,
    max_frames: int,
) -> tuple[list[DecodedFrame], float]:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)

    pipeline = Gst.Pipeline.new("keyframe-decoder")
    filesrc = Gst.ElementFactory.make("filesrc", "src")
    decodebin = Gst.ElementFactory.make("decodebin", "dec")
    videoconvert = Gst.ElementFactory.make("videoconvert", "conv")
    capsfilter = Gst.ElementFactory.make("capsfilter", "caps")
    appsink = Gst.ElementFactory.make("appsink", "sink")

    if not all([pipeline, filesrc, decodebin, videoconvert, capsfilter, appsink]):
        raise RuntimeError("Missing required GStreamer core/video elements")

    filesrc.set_property("location", str(video_path))
    capsfilter.set_property("caps", Gst.Caps.from_string("video/x-raw,format=RGB"))
    appsink.set_property("emit-signals", False)
    appsink.set_property("sync", False)
    appsink.set_property("max-buffers", 4)
    appsink.set_property("drop", False)

    for elem in (filesrc, decodebin, videoconvert, capsfilter, appsink):
        pipeline.add(elem)

    if not filesrc.link(decodebin):
        raise RuntimeError("Failed to link filesrc -> decodebin")
    if not videoconvert.link(capsfilter) or not capsfilter.link(appsink):
        raise RuntimeError("Failed to link videoconvert -> capsfilter -> appsink")

    def _on_pad_added(_element: Any, pad: Any) -> None:
        caps = pad.get_current_caps() or pad.query_caps(None)
        if not caps or caps.is_empty():
            return
        name = caps.get_structure(0).get_name()
        if name.startswith("video/"):
            sink_pad = videoconvert.get_static_pad("sink")
            if sink_pad and not sink_pad.is_linked():
                pad.link(sink_pad)

    decodebin.connect("pad-added", _on_pad_added)

    ret = pipeline.set_state(Gst.State.PLAYING)
    if ret == Gst.StateChangeReturn.FAILURE:
        pipeline.set_state(Gst.State.NULL)
        raise RuntimeError("GStreamer pipeline failed to enter PLAYING state")

    min_interval = 1.0 / max(sample_fps, 0.05)
    next_sample_ts = 0.0
    frames: list[DecodedFrame] = []
    max_end_ts = 0.0
    raw_idx = 0

    try:
        while True:
            sample = appsink.emit("pull-sample")
            if sample is None:
                # Check bus for explicit error vs normal EOS
                bus = pipeline.get_bus()
                err_msg = bus.pop_filtered(Gst.MessageType.ERROR)
                if err_msg is not None:
                    gerr, debug = err_msg.parse_error()
                    if not frames:
                        raise RuntimeError(f"{gerr.message} ({debug})")
                break

            buf = sample.get_buffer()
            caps = sample.get_caps()
            st = caps.get_structure(0)
            width = int(st.get_value("width"))
            height = int(st.get_value("height"))

            if buf.pts != Gst.CLOCK_TIME_NONE:
                pts_sec = float(buf.pts) / float(Gst.SECOND)
            else:
                pts_sec = raw_idx * min_interval

            dur_sec = (
                float(buf.duration) / float(Gst.SECOND)
                if buf.duration != Gst.CLOCK_TIME_NONE
                else 0.0
            )
            max_end_ts = max(max_end_ts, pts_sec + dur_sec)
            raw_idx += 1

            if len(frames) < max_frames and (not frames or pts_sec + 1e-4 >= next_sample_ts):
                ok, mapinfo = buf.map(Gst.MapFlags.READ)
                if ok:
                    try:
                        # Handle rowstride padding safely if stride > width * 3
                        raw_bytes = bytes(mapinfo.data)
                        expected_len = width * height * 3
                        if len(raw_bytes) == expected_len:
                            im = Image.frombytes("RGB", (width, height), raw_bytes)
                        else:
                            stride = max(width * 3, len(raw_bytes) // max(height, 1))
                            im = Image.frombytes("RGB", (width, height), raw_bytes, "raw", "RGB", stride, 1)
                    finally:
                        buf.unmap(mapinfo)
                    ts_rounded = round(pts_sec, 2)
                    frames.append(
                        DecodedFrame(
                            index=len(frames),
                            timestamp=ts_rounded,
                            timecode=format_timecode(ts_rounded),
                            image=im,
                        )
                    )
                    next_sample_ts = pts_sec + min_interval

        ok_dur, dur_ns = pipeline.query_duration(Gst.Format.TIME)
        if ok_dur and dur_ns > 0:
            max_end_ts = max(max_end_ts, float(dur_ns) / float(Gst.SECOND))
    finally:
        pipeline.set_state(Gst.State.NULL)

    if not frames:
        raise RuntimeError(f"Decoded 0 video frames from {video_path}")

    return frames, round(max_end_ts, 2)


def _decode_via_gst_launch_cli(
    video_path: Path,
    sample_fps: float,
    max_frames: int,
) -> tuple[list[DecodedFrame], float]:
    num = max(1, int(round(sample_fps * 10)))
    den = 10
    with tempfile.TemporaryDirectory() as td:
        out_pattern = str(Path(td) / "frame_%05d.png")
        cmd = [
            "gst-launch-1.0",
            "-q",
            "filesrc",
            f"location={video_path}",
            "!",
            "decodebin",
            "!",
            "videorate",
            "!",
            f"video/x-raw,framerate={num}/{den}",
            "!",
            "videoconvert",
            "!",
            "pngenc",
            "!",
            "multifilesink",
            f"location={out_pattern}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        pngs = sorted(Path(td).glob("frame_*.png"))[:max_frames]
        frames: list[DecodedFrame] = []
        interval = 1.0 / max(sample_fps, 0.05)
        for idx, p in enumerate(pngs):
            ts = round(idx * interval, 2)
            with Image.open(p) as im:
                frames.append(
                    DecodedFrame(
                        index=idx,
                        timestamp=ts,
                        timecode=format_timecode(ts),
                        image=im.convert("RGB"),
                    )
                )
        if not frames:
            raise RuntimeError("gst-launch-1.0 produced 0 frames")
        return frames, round(len(pngs) * interval, 2)


def _decode_via_ffmpeg_cli(
    video_path: Path,
    sample_fps: float,
    max_frames: int,
) -> tuple[list[DecodedFrame], float]:
    with tempfile.TemporaryDirectory() as td:
        out_pattern = str(Path(td) / "frame_%05d.jpg")
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps}",
            "-frames:v",
            str(max_frames),
            out_pattern,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        jpgs = sorted(Path(td).glob("frame_*.jpg"))[:max_frames]
        frames: list[DecodedFrame] = []
        interval = 1.0 / max(sample_fps, 0.05)
        for idx, p in enumerate(jpgs):
            ts = round(idx * interval, 2)
            with Image.open(p) as im:
                frames.append(
                    DecodedFrame(
                        index=idx,
                        timestamp=ts,
                        timecode=format_timecode(ts),
                        image=im.convert("RGB"),
                    )
                )
        if not frames:
            raise RuntimeError("ffmpeg produced 0 frames")
        return frames, round(len(jpgs) * interval, 2)


def encode_frames_to_mp4(
    segments: Sequence[tuple[Image.Image, float]],
    output_path: str | Path,
    fps: int = 4,
    size: tuple[int, int] = (360, 640),
) -> Path:
    """Encode a list of (PIL.Image, duration_seconds) segments into an H.264/MPEG4 .mp4 file via GStreamer."""
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = size

    pipeline = Gst.Pipeline.new("mp4-encoder")
    appsrc = Gst.ElementFactory.make("appsrc", "src")
    videoconvert = Gst.ElementFactory.make("videoconvert", "conv")
    encoder = Gst.ElementFactory.make("x264enc", "enc")
    if encoder is not None:
        encoder.set_property("speed-preset", "ultrafast")
        encoder.set_property("tune", "zerolatency")
    else:
        encoder = Gst.ElementFactory.make("avenc_mpeg4", "enc")
    mp4mux = Gst.ElementFactory.make("mp4mux", "mux")
    filesink = Gst.ElementFactory.make("filesink", "sink")

    if not all([pipeline, appsrc, videoconvert, encoder, mp4mux, filesink]):
        raise RuntimeError("Missing GStreamer MP4 encoding elements")

    appsrc.set_property("is-live", False)
    appsrc.set_property("format", Gst.Format.TIME)
    appsrc.set_property(
        "caps",
        Gst.Caps.from_string(f"video/x-raw,format=RGB,width={width},height={height},framerate={fps}/1"),
    )
    filesink.set_property("location", str(out))

    for elem in (appsrc, videoconvert, encoder, mp4mux, filesink):
        pipeline.add(elem)

    if not (
        appsrc.link(videoconvert)
        and videoconvert.link(encoder)
        and encoder.link(mp4mux)
        and mp4mux.link(filesink)
    ):
        raise RuntimeError("Failed to link GStreamer MP4 encoder pipeline")

    pipeline.set_state(Gst.State.PLAYING)
    frame_dur_ns = Gst.SECOND // max(fps, 1)
    buf_idx = 0

    try:
        for img, seg_dur in segments:
            rgb = img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            raw = rgb.tobytes()
            count = max(1, int(round(seg_dur * fps)))
            for _ in range(count):
                buf = Gst.Buffer.new_allocate(None, len(raw), None)
                buf.fill(0, raw)
                pts = buf_idx * frame_dur_ns
                buf.pts = pts
                buf.dts = pts
                buf.duration = frame_dur_ns
                appsrc.emit("push-buffer", buf)
                buf_idx += 1

        appsrc.emit("end-of-stream")
        bus = pipeline.get_bus()
        msg = bus.timed_pop_filtered(
            30 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR
        )
        if msg is not None and msg.type == Gst.MessageType.ERROR:
            gerr, debug = msg.parse_error()
            raise RuntimeError(f"GStreamer encode error: {gerr.message} ({debug})")
    finally:
        pipeline.set_state(Gst.State.NULL)

    return out


# ---------------------------------------------------------------------------
# Pluggable VLM Client Interface & Adapters
# ---------------------------------------------------------------------------


class VLMClient(Protocol):
    """Protocol for pluggable Vision-Language Model clients used by SeriesConsistencyChecker."""

    def analyze_frames(
        self,
        frames: Sequence[DecodedFrame],
        bible: SeriesBible,
        cast_catalog: CastCatalog,
        memory_context: dict[str, Any],
        episode_number: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Inspect sampled keyframes against series bible, cast references, and episode memory.

        May return either schema-ready issue dicts or structured observation dicts
        (e.g. {'time': 95.1, 'character': 'Sera', 'issue_type': 'face_mismatch', 'description': '...'}).
        """
        ...


class CallableVLMClient:
    """Adapter wrapping a Python callable into a VLMClient."""

    def __init__(
        self,
        fn: Callable[
            [Sequence[DecodedFrame], SeriesBible, CastCatalog, dict[str, Any], Optional[int]],
            list[dict[str, Any]],
        ],
    ) -> None:
        self._fn = fn

    def analyze_frames(
        self,
        frames: Sequence[DecodedFrame],
        bible: SeriesBible,
        cast_catalog: CastCatalog,
        memory_context: dict[str, Any],
        episode_number: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        return list(self._fn(frames, bible, cast_catalog, memory_context, episode_number))


class OpenAICompatibleVLMClient:
    """Optional stdlib HTTP client for OpenAI-compatible multimodal chat endpoints."""

    def __init__(
        self,
        endpoint_url: str,
        api_key: str,
        model: str = "gemini-2.5-pro",
        max_keyframes: int = 12,
        timeout_sec: int = 60,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.model = model
        self.max_keyframes = max_keyframes
        self.timeout_sec = timeout_sec

    def analyze_frames(
        self,
        frames: Sequence[DecodedFrame],
        bible: SeriesBible,
        cast_catalog: CastCatalog,
        memory_context: dict[str, Any],
        episode_number: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        if not frames:
            return []
        step = max(1, len(frames) // max(1, self.max_keyframes))
        sampled = list(frames)[::step][: self.max_keyframes]
        prompt = build_vlm_grounding_prompt(bible, cast_catalog, memory_context, episode_number)
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for fr in sampled:
            buf = io.BytesIO()
            fr.image.convert("RGB").resize((360, 640)).save(buf, format="JPEG", quality=78)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            content.append({"type": "text", "text": f"Frame @ {fr.timecode} ({fr.timestamp:.2f}s):"})
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            )

        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_text = payload["choices"][0]["message"]["content"]
        # Extract JSON array from response
        m = re.search(r"\[.*\]", raw_text, re.DOTALL)
        if not m:
            return []
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, list) else []


def build_vlm_grounding_prompt(
    bible: SeriesBible,
    cast_catalog: CastCatalog,
    memory_context: dict[str, Any],
    episode_number: Optional[int] = None,
) -> str:
    """Build structured VLM prompt grounding review in the series bible, cast visuals, and memory."""
    ep_line = f"Episode {episode_number}" if episode_number is not None else "Current Episode"
    rules_block = "\n".join(f"- [{r.rule_id}] {r.text}" for r in bible.non_negotiables[:12])
    char_lines: list[str] = []
    mem_chars = (memory_context or {}).get("characters") or {}
    for rec in cast_catalog.characters:
        if not rec.in_bible and not rec.looks:
            continue
        mc = mem_chars.get(rec.canonical_name) or {}
        ward = "; ".join((mc.get("wardrobe_motifs") or rec.wardrobe_motifs)[:2]) or "see cast sheet"
        props = "; ".join((mc.get("prop_motifs") or rec.prop_motifs)[:2]) or "none"
        tones = "; ".join((mc.get("speaking_tone_rules") or rec.speaking_tone_rules)[:2]) or "standard"
        char_lines.append(
            f"- {rec.canonical_name} ({rec.role}): wardrobe=[{ward}] | props=[{props}] | tone=[{tones}]"
        )

    return (
        f"Review {bible.series_name} ({ep_line}) for cast face/wardrobe mismatches and series bible "
        f"non-negotiable violations.\n\n"
        f"NON-NEGOTIABLES:\n{rules_block}\n\n"
        f"CAST & CROSS-EPISODE MEMORY:\n" + "\n".join(char_lines) + "\n\n"
        "Return a JSON array of objects with keys: time (float seconds), timecode ('m:ss.s'), "
        "category ('Character consistency'|'Continuity'|'Visual defects'|'Audio'|'Story'), "
        "severity ('critical'|'minor'), description (one concise sentence)."
    )


# ---------------------------------------------------------------------------
# Internal Shot Analysis Structures
# ---------------------------------------------------------------------------


@dataclass
class _ShotObservation:
    shot_index: int
    start_time: float
    end_time: float
    rep_frame: DecodedFrame
    regions: dict[str, ImageDescriptor]
    best_character: Optional[str]
    best_look_rel_path: str
    best_overall: float
    best_face: float
    best_wardrobe: float
    second_character: Optional[str]
    second_overall: float
    face_leader_char: Optional[str]
    face_leader_score: float
    face_leader_wardrobe: float
    wardrobe_leader_char: Optional[str]
    wardrobe_leader_score: float
    wardrobe_leader_face: float
    per_char_scores: dict[str, tuple[float, float, float]]  # char -> (overall, face, wardrobe)
    prior_mem_scores: dict[str, tuple[float, float]]  # char -> (prior_face, prior_wardrobe)


@dataclass
class CheckResult:
    """Structured output from SeriesConsistencyChecker."""

    video: str
    series: str
    series_match: dict[str, Any]
    episode_number: Optional[int]
    frame_count: int
    duration: float
    issues: list[ReviewIssue]
    cast_timeline: list[dict[str, Any]] = field(default_factory=list)
    memory_context: dict[str, Any] = field(default_factory=dict)
    base_review_passthrough: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.base_review_passthrough:
            out.update(self.base_review_passthrough)
        out.update(
            {
                "video": self.video,
                "series": self.series,
                "series_match": self.series_match,
                "episode_number": self.episode_number,
                "frame_count": self.frame_count,
                "duration": round(self.duration, 2),
                "issues": [iss.to_dict(preserve_extra=bool(iss.extra_fields)) for iss in self.issues],
                "cast_timeline": self.cast_timeline,
                "memory_context": self.memory_context,
            }
        )
        return out


# ---------------------------------------------------------------------------
# SeriesConsistencyChecker
# ---------------------------------------------------------------------------


class SeriesConsistencyChecker:
    """Checks an episode video against its series bible, cast reference sheets,
    and cross-episode SeriesMemoryBank using deterministic visual drift analysis
    plus an optional pluggable VLM client.
    """

    def __init__(
        self,
        memory_bank: Optional[SeriesMemoryBank] = None,
        vlm_client: Optional[VLMClient] = None,
        sample_fps: float = 1.0,
    ) -> None:
        self.memory_bank = memory_bank if memory_bank is not None else SeriesMemoryBank()
        self.vlm_client = vlm_client
        self.sample_fps = sample_fps

    def check_video(
        self,
        video_path: str | Path,
        series_dir: Optional[str | Path] = None,
        base_review: Optional[dict[str, Any] | list[dict[str, Any]]] = None,
        episode_label: Optional[str] = None,
        update_memory: bool = False,
    ) -> CheckResult:
        """Decode keyframes via GStreamer/FFmpeg, resolve series (explicit or zero-metadata auto-match),
        run visual drift + bible non-negotiable + VLM/base-review checks, and optionally update memory.
        """
        vpath = Path(video_path).resolve()
        frames, duration = decode_video_keyframes(vpath, sample_fps=self.sample_fps)
        return self.check_frames(
            frames=frames,
            duration=duration,
            video_label=str(vpath),
            video_path_for_discovery=vpath,
            series_dir=series_dir,
            base_review=base_review,
            episode_label=episode_label,
            update_memory=update_memory,
        )

    def check_frames(
        self,
        frames: Sequence[DecodedFrame],
        duration: float,
        video_label: str = "episode.mp4",
        video_path_for_discovery: Optional[Path] = None,
        series_dir: Optional[str | Path] = None,
        base_review: Optional[dict[str, Any] | list[dict[str, Any]]] = None,
        episode_label: Optional[str] = None,
        update_memory: bool = False,
    ) -> CheckResult:
        """Run full consistency & non-negotiable analysis on decoded keyframes."""
        srec, match_meta = self._resolve_series_record(
            frames=frames,
            series_dir=series_dir,
            video_path=video_path_for_discovery,
            base_review=base_review,
        )

        ep_num = self._infer_episode_number(
            episode_label=episode_label,
            video_label=video_label,
            video_path=video_path_for_discovery,
            base_review=base_review,
        )
        ep_id = (
            episode_label
            or (f"Episode {ep_num:02d}" if ep_num is not None else Path(video_label).stem)
        )

        mem_ctx = self.memory_bank.build_checker_context(srec.series_name)
        shots = self._segment_and_score_shots(frames, duration, srec, current_ep_id=ep_id)

        collected_issues: list[ReviewIssue] = []

        # 1. Deterministic offline visual cast face/wardrobe drift checks
        collected_issues.extend(self._detect_visual_cast_drift(shots, srec))

        # 2. Deterministic bible visual_style & runtime non-negotiable checks
        collected_issues.extend(
            self._detect_bible_visual_and_runtime_violations(shots, duration, srec)
        )

        # 3. Pluggable VLM client analysis (if configured)
        if self.vlm_client is not None:
            vlm_raw = self.vlm_client.analyze_frames(
                frames=frames,
                bible=srec.bible,
                cast_catalog=srec.cast_catalog,
                memory_context=mem_ctx,
                episode_number=ep_num,
            )
            collected_issues.extend(
                self._ground_external_observations(vlm_raw, srec, ep_num, is_base_review=False)
            )

        # 4. Base-review enrichment & bible non-negotiable cross-checking
        passthrough: dict[str, Any] = {}
        if base_review is not None:
            if isinstance(base_review, dict):
                passthrough = {k: v for k, v in base_review.items() if k != "issues"}
                raw_base_issues = list(base_review.get("issues") or [])
            elif isinstance(base_review, list):
                raw_base_issues = list(base_review)
            else:
                raw_base_issues = []
            collected_issues.extend(
                self._ground_external_observations(raw_base_issues, srec, ep_num, is_base_review=True)
            )

        merged_issues = _deduplicate_and_sort_issues(collected_issues)

        if update_memory:
            self.memory_bank.record_episode_frames(
                series_name=srec.series_name,
                episode_id=ep_id,
                timed_frames=[(fr.timestamp, fr.image) for fr in frames],
            )
            if self.memory_bank.db_path is not None:
                self.memory_bank.save()
            mem_ctx = self.memory_bank.build_checker_context(srec.series_name)

        cast_timeline = [
            {
                "shot_index": sh.shot_index,
                "start_time": round(sh.start_time, 2),
                "end_time": round(sh.end_time, 2),
                "timecode": format_timecode(sh.start_time),
                "character": sh.best_character,
                "look": sh.best_look_rel_path,
                "overall_score": round(sh.best_overall, 4),
                "face_score": round(sh.best_face, 4),
                "wardrobe_score": round(sh.best_wardrobe, 4),
            }
            for sh in shots
        ]

        return CheckResult(
            video=video_label,
            series=srec.series_name,
            series_match=match_meta,
            episode_number=ep_num,
            frame_count=len(frames),
            duration=duration,
            issues=merged_issues,
            cast_timeline=cast_timeline,
            memory_context=mem_ctx,
            base_review_passthrough=passthrough,
        )

    # ------------------------------------------------------------------
    # Series Resolution (Explicit --series-dir OR Zero-Metadata Auto-Match)
    # ------------------------------------------------------------------

    def _resolve_series_record(
        self,
        frames: Sequence[DecodedFrame],
        series_dir: Optional[str | Path],
        video_path: Optional[Path],
        base_review: Optional[dict[str, Any] | list[dict[str, Any]]],
    ) -> tuple[SeriesMemoryRecord, dict[str, Any]]:
        if series_dir is not None:
            srec = self.memory_bank.ingest_series(series_dir)
            return srec, {
                "series_name": srec.series_name,
                "match_source": "explicit_series_dir",
                "confidence": 1.0,
            }

        # If memory bank is empty, check if video lives inside <Series>/<Episode>/vN.mp4 or ./microdrama-review-examples exists
        if not self.memory_bank.series_names:
            if video_path is not None:
                for anc in [video_path.parent, video_path.parent.parent]:
                    if (anc / "series.json").is_file():
                        srec = self.memory_bank.ingest_series(anc)
                        return srec, {
                            "series_name": srec.series_name,
                            "match_source": "ancestor_series_json",
                            "confidence": 1.0,
                        }
            default_examples = Path("microdrama-review-examples")
            if default_examples.is_dir():
                self.memory_bank.ingest_all_series(default_examples)

        if not self.memory_bank.series_names:
            raise ValueError(
                "No series registered in SeriesMemoryBank and no --series-dir provided."
            )

        text_hints: list[str] = []
        if isinstance(base_review, dict):
            if base_review.get("series"):
                text_hints.append(str(base_review["series"]))
            for iss in base_review.get("issues") or []:
                if isinstance(iss, dict) and iss.get("description"):
                    text_hints.append(str(iss["description"]))
        elif isinstance(base_review, list):
            for iss in base_review:
                if isinstance(iss, dict) and iss.get("description"):
                    text_hints.append(str(iss["description"]))

        auto_res: Optional[SeriesAutoMatchResult] = self.memory_bank.auto_match_series(
            frames=[fr.image for fr in frames],
            text_hints=text_hints,
        )
        assert auto_res is not None
        srec = self.memory_bank.get_series(auto_res.series_name)
        assert srec is not None
        return srec, auto_res.to_dict()

    def _infer_episode_number(
        self,
        episode_label: Optional[str],
        video_label: str,
        video_path: Optional[Path],
        base_review: Optional[dict[str, Any] | list[dict[str, Any]]],
    ) -> Optional[int]:
        for cand in (
            episode_label,
            str(base_review.get("episode")) if isinstance(base_review, dict) and base_review.get("episode") else None,
            str(video_path) if video_path is not None else None,
            video_label,
        ):
            if cand:
                n = parse_episode_number(cand)
                if n is not None:
                    return n
        return None

    # ------------------------------------------------------------------
    # Shot Segmentation & Cast Visual Scoring
    # ------------------------------------------------------------------

    def _segment_and_score_shots(
        self,
        frames: Sequence[DecodedFrame],
        total_duration: float,
        srec: SeriesMemoryRecord,
        current_ep_id: str,
    ) -> list[_ShotObservation]:
        if not frames:
            return []

        frame_regs = [(fr, extract_frame_regions(fr.image)) for fr in frames]

        # Group consecutive visually similar frames into shots
        raw_groups: list[list[tuple[DecodedFrame, dict[str, ImageDescriptor]]]] = []
        for fr, regs in frame_regs:
            if not raw_groups:
                raw_groups.append([(fr, regs)])
                continue
            prev_fr, prev_regs = raw_groups[-1][-1]
            sim = descriptor_similarity(prev_regs["full"], regs["full"])
            face_sim = descriptor_similarity(prev_regs["face"], regs["face"])
            if sim >= 0.88 and face_sim >= 0.84:
                raw_groups[-1].append((fr, regs))
            else:
                raw_groups.append([(fr, regs)])

        shots: list[_ShotObservation] = []
        for idx, grp in enumerate(raw_groups):
            start_t = grp[0][0].timestamp
            end_t = (
                raw_groups[idx + 1][0][0].timestamp
                if idx + 1 < len(raw_groups)
                else max(total_duration, grp[-1][0].timestamp + 0.5)
            )
            # Pick representative frame near shot midpoint for cleaner steady-state scoring
            rep_fr, rep_regs = grp[len(grp) // 2]
            # Keep shot onset timestamp on the observation for accurate issue timecoding!
            shots.append(
                self._score_single_shot(
                    shot_index=idx,
                    start_time=start_t,
                    end_time=end_t,
                    rep_frame=rep_fr,
                    regions=rep_regs,
                    srec=srec,
                    current_ep_id=current_ep_id,
                )
            )
        return shots

    def _score_single_shot(
        self,
        shot_index: int,
        start_time: float,
        end_time: float,
        rep_frame: DecodedFrame,
        regions: dict[str, ImageDescriptor],
        srec: SeriesMemoryRecord,
        current_ep_id: str,
    ) -> _ShotObservation:
        ranked_overall: list[tuple[float, float, float, str, str]] = []
        per_char: dict[str, tuple[float, float, float]] = {}
        prior_mem: dict[str, tuple[float, float]] = {}

        face_leader_char: Optional[str] = None
        face_leader_score = 0.0
        face_leader_ward = 0.0

        ward_leader_char: Optional[str] = None
        ward_leader_score = 0.0
        ward_leader_face = 0.0

        for crec in srec.cast_catalog.characters:
            cmem = srec.character_memories.get(crec.canonical_name)
            prior_obs: list[ObservedVisualMemory] = (
                [ov for ov in cmem.observed_visuals if ov.episode_id != current_ep_id]
                if cmem is not None
                else []
            )
            if not crec.looks and not prior_obs:
                continue

            best_ov = 0.0
            best_f = 0.0
            best_w = 0.0
            best_lk_path = ""
            max_f_any = 0.0
            max_w_any = 0.0

            for lk in crec.looks:
                ov, f_s, w_s, _ = score_regions_against_look(regions, lk)
                max_f_any = max(max_f_any, f_s)
                max_w_any = max(max_w_any, w_s)
                if ov > best_ov:
                    best_ov = ov
                    best_f = f_s
                    best_w = w_s
                    best_lk_path = lk.rel_path

            if prior_obs:
                best_pf = 0.0
                best_pw = 0.0
                for obs in prior_obs:
                    ov_m, f_m, w_m, _ = _score_regions_against_observed(regions, obs)
                    best_pf = max(best_pf, f_m)
                    best_pw = max(best_pw, w_m)
                    max_f_any = max(max_f_any, f_m)
                    max_w_any = max(max_w_any, w_m)
                    if ov_m > best_ov:
                        best_ov = ov_m
                        best_f = f_m
                        best_w = w_m
                        best_lk_path = f"memory:{obs.episode_id}"
                prior_mem[crec.canonical_name] = (best_pf, best_pw)

            per_char[crec.canonical_name] = (best_ov, max_f_any, max_w_any)
            ranked_overall.append((best_ov, max_f_any, max_w_any, crec.canonical_name, best_lk_path))

            if max_f_any > face_leader_score:
                face_leader_score = max_f_any
                face_leader_char = crec.canonical_name
                face_leader_ward = max_w_any

            if max_w_any > ward_leader_score:
                ward_leader_score = max_w_any
                ward_leader_char = crec.canonical_name
                ward_leader_face = max_f_any

        ranked_overall.sort(key=lambda x: x[0], reverse=True)
        if ranked_overall:
            b_ov, b_f, b_w, b_char, b_path = ranked_overall[0]
            s_char = ranked_overall[1][3] if len(ranked_overall) > 1 else None
            s_ov = ranked_overall[1][0] if len(ranked_overall) > 1 else 0.0
        else:
            b_ov, b_f, b_w, b_char, b_path, s_char, s_ov = 0.0, 0.0, 0.0, None, "", None, 0.0

        return _ShotObservation(
            shot_index=shot_index,
            start_time=start_time,
            end_time=end_time,
            rep_frame=rep_frame,
            regions=regions,
            best_character=b_char,
            best_look_rel_path=b_path,
            best_overall=b_ov,
            best_face=b_f,
            best_wardrobe=b_w,
            second_character=s_char,
            second_overall=s_ov,
            face_leader_char=face_leader_char,
            face_leader_score=face_leader_score,
            face_leader_wardrobe=face_leader_ward,
            wardrobe_leader_char=ward_leader_char,
            wardrobe_leader_score=ward_leader_score,
            wardrobe_leader_face=ward_leader_face,
            per_char_scores=per_char,
            prior_mem_scores=prior_mem,
        )

    # ------------------------------------------------------------------
    # Deterministic Visual Drift & Bible Non-Negotiable Detectors
    # ------------------------------------------------------------------

    def _detect_visual_cast_drift(
        self,
        shots: Sequence[_ShotObservation],
        srec: SeriesMemoryRecord,
    ) -> list[ReviewIssue]:
        issues: list[ReviewIssue] = []

        # Collect strong anchor face/wardrobe baselines per character within this episode
        anchor_face_by_char: dict[str, float] = {}
        for sh in shots:
            if sh.regions["full"].mean_brightness < 14.0:
                continue
            if sh.best_character and sh.best_overall >= 0.75 and sh.best_face >= 0.74:
                anchor_face_by_char[sh.best_character] = max(
                    anchor_face_by_char.get(sh.best_character, 0.0), sh.best_face
                )

        for idx, sh in enumerate(shots):
            if sh.regions["full"].mean_brightness < 14.0:
                continue

            flagged_this_shot = False

            # 1. Face matches canonical character strongly, but wardrobe drifts sharply
            if (
                sh.face_leader_char is not None
                and sh.face_leader_score >= 0.73
                and sh.face_leader_wardrobe < 0.52
                and (sh.face_leader_score - sh.face_leader_wardrobe) >= 0.21
            ):
                cname = sh.face_leader_char
                cmem = srec.character_memories.get(cname)
                motif_hint = (
                    f"expected '{cmem.wardrobe_motifs[0]}'"
                    if cmem and cmem.wardrobe_motifs
                    else "canonical cast sheet outfit"
                )
                issues.append(
                    ReviewIssue.create(
                        time_sec=sh.start_time,
                        category="Character consistency",
                        severity="critical",
                        description=(
                            f"{cname}'s wardrobe mismatches {motif_hint} "
                            f"(face similarity {sh.face_leader_score:.2f} vs wardrobe {sh.face_leader_wardrobe:.2f})"
                        ),
                    )
                )
                flagged_this_shot = True

            # 2. Wardrobe matches canonical character strongly, but face looks like a different person
            if (
                not flagged_this_shot
                and sh.wardrobe_leader_char is not None
                and sh.wardrobe_leader_score >= 0.70
                and sh.wardrobe_leader_face < 0.64
                and (sh.wardrobe_leader_score - sh.wardrobe_leader_face) >= 0.18
                and sh.face_leader_score < 0.70
            ):
                cname = sh.wardrobe_leader_char
                cmem = srec.character_memories.get(cname)
                prior_clause = (
                    f" and {', '.join(cmem.episodes_seen)} memory"
                    if cmem and cmem.episodes_seen
                    else ""
                )
                issues.append(
                    ReviewIssue.create(
                        time_sec=sh.start_time,
                        category="Character consistency",
                        severity="critical",
                        description=(
                            f"{cname}'s face drifts from canonical cast reference{prior_clause} "
                            f"despite matching outfit (wardrobe {sh.wardrobe_leader_score:.2f} vs face {sh.wardrobe_leader_face:.2f})"
                        ),
                    )
                )
                flagged_this_shot = True

            # 3. Sandwiched scene-track character replacement / cross-episode face drift:
            #    Character C is anchored in surrounding shots (or prior episode memory), and an intermediate
            #    shot shows an ungrounded/drifted face that matches NO registered cast character cleanly.
            if not flagged_this_shot and sh.best_overall < 0.65 and sh.face_leader_score < 0.65:
                prev_char = self._nearest_anchored_character(shots, idx, direction=-1)
                next_char = self._nearest_anchored_character(shots, idx, direction=+1)
                expected_char = (
                    prev_char
                    if (prev_char and prev_char == next_char)
                    else (prev_char or next_char)
                )
                # Only trigger on portrait-like non-empty frames (adequate contrast/edges)
                if (
                    expected_char is not None
                    and sh.regions["face"].contrast >= 18.0
                    and sh.regions["face"].edge_density >= 0.03
                ):
                    _, exp_f, _ = sh.per_char_scores.get(expected_char, (0.0, 0.0, 0.0))
                    anchor_f = anchor_face_by_char.get(expected_char, 0.78)
                    if anchor_f - exp_f >= 0.18:
                        cmem = srec.character_memories.get(expected_char)
                        prior_ep = (
                            f" and {cmem.episodes_seen[0]} memory"
                            if cmem and cmem.episodes_seen
                            else ""
                        )
                        issues.append(
                            ReviewIssue.create(
                                time_sec=sh.start_time,
                                category="Character consistency",
                                severity="critical",
                                description=(
                                    f"{expected_char} looks like a different character in this shot, "
                                    f"drifting from cast reference{prior_ep} (face similarity {exp_f:.2f} vs baseline {anchor_f:.2f})"
                                ),
                            )
                        )
                        flagged_this_shot = True

            # 4. Direct Cross-Episode Memory Drift: prior episode recorded high-confidence appearance for C,
            #    shot partially matches C as top candidate, but diverges sharply from prior-episode memory.
            if not flagged_this_shot and sh.best_character in sh.prior_mem_scores:
                cname = sh.best_character
                assert cname is not None
                pf, pw = sh.prior_mem_scores[cname]
                if 0.50 <= sh.best_overall < 0.68 and (pf < 0.55 or pw < 0.48):
                    cmem = srec.character_memories.get(cname)
                    ep_list = ", ".join(cmem.episodes_seen) if cmem and cmem.episodes_seen else "prior episodes"
                    issues.append(
                        ReviewIssue.create(
                            time_sec=sh.start_time,
                            category="Character consistency",
                            severity="critical",
                            description=(
                                f"{cname}'s appearance diverges from cross-episode visual memory established in "
                                f"{ep_list} (prior face similarity {pf:.2f}, wardrobe {pw:.2f})"
                            ),
                        )
                    )

        return issues

    def _nearest_anchored_character(
        self,
        shots: Sequence[_ShotObservation],
        center_idx: int,
        direction: int,
        max_hops: int = 2,
    ) -> Optional[str]:
        for step in range(1, max_hops + 1):
            j = center_idx + direction * step
            if 0 <= j < len(shots):
                cand = shots[j]
                if cand.best_character and cand.best_overall >= 0.74 and cand.best_face >= 0.72:
                    return cand.best_character
        return None

    def _detect_bible_visual_and_runtime_violations(
        self,
        shots: Sequence[_ShotObservation],
        duration: float,
        srec: SeriesMemoryRecord,
    ) -> list[ReviewIssue]:
        issues: list[ReviewIssue] = []
        bible = srec.bible

        # 1. Production episode runtime constraint (e.g. The Villain's Therapist: max 2:30/episode)
        for rule in bible.non_negotiables:
            c = rule.episode_constraint
            if isinstance(c, dict) and c.get("type") == "max_duration_sec":
                max_sec = float(c["max_sec"])
                if duration > max_sec + 3.0:
                    issues.append(
                        ReviewIssue.create(
                            time_sec=max_sec,
                            category="Story",
                            severity="critical",
                            description=(
                                f"Episode duration ({format_timecode(duration)}) violates series bible "
                                f"non-negotiable [{rule.rule_id}] limit of {format_timecode(max_sec)}"
                            ),
                        )
                    )

        vs_low = bible.visual_style.raw_text.lower()
        tone_low = bible.tone.lower()
        forbid_glowing_eyes = "glowing eyes" in vs_low and "forbidden" in vs_low
        require_readable_night = "night footage must stay readable" in tone_low
        forbid_black_tactical = "nobody in generic all-black tactical gear" in vs_low
        malphas_dark_palette = "malphas shifts toward deep black" in vs_low

        for sh in shots:
            full_d = sh.regions["full"]
            face_d = sh.regions["face"]
            ward_d = sh.regions["wardrobe"]

            if full_d.mean_brightness < 4.0:
                continue

            # 2. Night readability violation (e.g. The Haunted Crew)
            if (
                require_readable_night
                and (sh.end_time - sh.start_time) >= 1.5
                and 4.0 <= full_d.mean_brightness <= 17.0
                and full_d.contrast < 8.5
            ):
                issues.append(
                    ReviewIssue.create(
                        time_sec=sh.start_time,
                        category="Visual defects",
                        severity="minor",
                        description=(
                            "Shot is crushed into unreadable low-contrast darkness, violating series bible "
                            "rule that night footage must stay readable"
                        ),
                    )
                )

            # 3. Forbidden glowing-eyes / neon supernatural VFX (e.g. The Villain's Therapist)
            if (
                forbid_glowing_eyes
                and face_d.mean_saturation > 190.0
                and face_d.mean_brightness > 155.0
            ):
                subj = sh.best_character if sh.best_overall >= 0.60 else "character"
                issues.append(
                    ReviewIssue.create(
                        time_sec=sh.start_time,
                        category="Visual defects",
                        severity="critical",
                        description=(
                            f"Forbidden high-saturation supernatural glow/VFX detected on {subj}, "
                            f"violating bible visual_style ban on glowing eyes and visible energy waves"
                        ),
                    )
                )

            # 4. Malphas jet-black suit & dark ember palette rule (Bound to the Demon King)
            if (
                malphas_dark_palette
                and sh.face_leader_char == "Malphas"
                and sh.face_leader_score >= 0.72
                and ward_d.mean_brightness > 165.0
                and full_d.mean_brightness > 170.0
            ):
                issues.append(
                    ReviewIssue.create(
                        time_sec=sh.start_time,
                        category="Continuity",
                        severity="critical",
                        description=(
                            "Malphas appears in a bright high-key outfit/lighting instead of his non-negotiable "
                            "pristine jet-black suit and deep black/ember palette"
                        ),
                    )
                )

            # 5. Forbidden generic all-black tactical wardrobe lane (The Haunted Crew)
            if (
                forbid_black_tactical
                and sh.face_leader_char in {"Elias Vale", "Mara Chen", "Naomi Brooks", "Owen Reyes"}
                and sh.face_leader_score >= 0.72
                and ward_d.mean_brightness < 24.0
                and ward_d.mean_saturation < 22.0
                and full_d.mean_brightness > 45.0
            ):
                issues.append(
                    ReviewIssue.create(
                        time_sec=sh.start_time,
                        category="Character consistency",
                        severity="critical",
                        description=(
                            f"{sh.face_leader_char} wears generic all-black gear, violating series bible "
                            f"assigned color wardrobe lane"
                        ),
                    )
                )

        return issues

    # ------------------------------------------------------------------
    # Grounding & Non-Negotiable Cross-Check of VLM / Base-Review Notes
    # ------------------------------------------------------------------

    def _ground_external_observations(
        self,
        raw_items: Sequence[dict[str, Any]],
        srec: SeriesMemoryRecord,
        episode_number: Optional[int],
        is_base_review: bool,
    ) -> list[ReviewIssue]:
        issues: list[ReviewIssue] = []
        bible = srec.bible
        female_lead, male_lead = _infer_gender_leads(bible)

        # Locate any retired-VO episode constraint in bible non_negotiables
        vo_rule: Optional[NonNegotiableRule] = None
        for r in bible.non_negotiables:
            if isinstance(r.episode_constraint, dict) and r.episode_constraint.get("type") == "vo_only_episodes":
                vo_rule = r
                break

        for item in raw_items:
            if not isinstance(item, dict):
                continue

            if "time" in item and isinstance(item["time"], (int, float)):
                t_sec = float(item["time"])
            elif "timecode" in item:
                t_sec = parse_timecode(str(item["timecode"]))
            else:
                t_sec = 0.0

            raw_desc = str(
                item.get("description") or item.get("observation") or item.get("text") or ""
            ).strip()
            if not raw_desc:
                continue

            raw_cat = str(item.get("category") or item.get("violation_type") or "Continuity")
            raw_sev = str(item.get("severity") or ("minor" if is_base_review else "critical"))
            extra = (
                {
                    k: v
                    for k, v in item.items()
                    if k not in {"time", "timecode", "category", "severity", "description"}
                }
                if is_base_review
                else {}
            )

            low = raw_desc.lower()
            explicit_char = str(item.get("character") or "").strip()
            matched_chars: list[str] = []
            if explicit_char:
                rec = srec.cast_catalog.resolve(explicit_char)
                if rec is not None:
                    matched_chars.append(rec.canonical_name)
            if not matched_chars:
                matched_chars = _resolve_note_characters(
                    raw_desc, srec.cast_catalog, female_lead, male_lead
                )

            # A. Check retired V.O. bible non-negotiable (e.g. Seraphina V.O. only in Ep 1-5, flagged in Ep 6!)
            mentions_vo = bool(
                re.search(r"\bv\.?o\.?\b|\bvoice\s*over\b", low) or item.get("has_voiceover")
            )
            if (
                vo_rule is not None
                and mentions_vo
                and episode_number is not None
                and episode_number > int(vo_rule.episode_constraint["max_episode"])  # type: ignore[index]
            ):
                vo_char = str(vo_rule.episode_constraint.get("character") or "Protagonist")  # type: ignore[union-attr]
                if not matched_chars or vo_char in matched_chars:
                    max_ep = int(vo_rule.episode_constraint["max_episode"])  # type: ignore[index]
                    issues.append(
                        ReviewIssue.create(
                            time_sec=t_sec,
                            category="Audio",
                            severity="critical",
                            description=(
                                f"{vo_char} V.O. in Episode {episode_number:02d} violates series bible "
                                f"non-negotiable [{vo_rule.rule_id}] retiring her voiceover after Episode {max_ep}"
                            ),
                        )
                    )

            # B. Check forbidden bible terms or signature prop non-negotiables
            matched_nn_rule: Optional[NonNegotiableRule] = None
            for rule in bible.non_negotiables:
                for ft in rule.forbidden_terms:
                    ft_low = ft.lower().strip()
                    if len(ft_low) >= 5 and ft_low in low:
                        matched_nn_rule = rule
                        break
                if matched_nn_rule is not None:
                    break

            if matched_nn_rule is None:
                for rule in bible.non_negotiables:
                    r_low = rule.text.lower()
                    if ("ring" in low and ("pulse" in low or "glow" in low) and "ring" in r_low and "glow" in r_low) or (
                        "ear defenders" in low and "ear defenders" in r_low
                    ) or (
                        "throat mark" in low and "throat mark" in r_low
                    ):
                        matched_nn_rule = rule
                        break

            # C. Enrich description & severity with canonical character & cross-episode SeriesMemoryBank context
            enriched_desc = raw_desc
            enriched_cat = raw_cat
            enriched_sev = raw_sev

            if matched_nn_rule is not None:
                enriched_sev = "critical"
                if matched_nn_rule.rule_type == "visual":
                    enriched_cat = "Visual defects"
                elif matched_nn_rule.rule_type == "audio":
                    enriched_cat = "Audio"
                elif matched_nn_rule.rule_type == "character":
                    enriched_cat = "Character consistency"
                if matched_nn_rule.rule_id not in enriched_desc:
                    enriched_desc = (
                        f"{raw_desc.rstrip('.')} (violates series bible non-negotiable {matched_nn_rule.rule_id})"
                    )

            elif matched_chars:
                primary_char = matched_chars[0]
                cmem: Optional[CharacterMemoryRecord] = srec.character_memories.get(primary_char)
                # Ensure canonical name is clear if note used informal nickname ('Sara'/'Sera'/'Malafis')
                if primary_char.lower() not in low:
                    enriched_desc = f"[{primary_char}] {raw_desc}"

                if any(
                    k in low
                    for k in ("different character", "looks different", "face", "wardrobe", "outfit", "smirk", "gaze")
                ):
                    enriched_cat = "Character consistency"
                    enriched_sev = "critical"
                    if cmem and cmem.episodes_seen:
                        ep_ref = cmem.episodes_seen[0]
                        if ep_ref.lower() not in enriched_desc.lower():
                            enriched_desc = (
                                f"{enriched_desc.rstrip('.')} (conflicts with {primary_char} cast reference & {ep_ref} memory)"
                            )
                elif any(k in low for k in ("ring", "mark", "pulse", "glow", "lipstick", "phone", "ear defenders", "flag")):
                    enriched_cat = "Continuity"
                    enriched_sev = "critical"
                elif any(
                    k in low
                    for k in ("manner of speaking", "regular person", "exclamation", "tone", "voice", "intonation")
                ):
                    enriched_cat = "Audio"
                    if cmem and cmem.speaking_tone_rules:
                        enriched_sev = "critical"

            issues.append(
                ReviewIssue.create(
                    time_sec=t_sec,
                    category=enriched_cat,
                    severity=enriched_sev,
                    description=enriched_desc,
                    extra_fields=extra,
                )
            )

        return issues


def _deduplicate_and_sort_issues(issues: Sequence[ReviewIssue]) -> list[ReviewIssue]:
    """Sort issues chronologically and deduplicate near-identical overlapping detections."""
    sorted_list = sorted(
        issues,
        key=lambda i: (i.time, 0 if i.severity == "critical" else 1, i.category, i.description),
    )
    deduped: list[ReviewIssue] = []
    for cand in sorted_list:
        is_dup = False
        for prev in deduped:
            if (
                abs(cand.time - prev.time) <= 1.2
                and cand.category == prev.category
                and _descriptions_overlap(cand.description, prev.description)
            ):
                is_dup = True
                break
        if not is_dup:
            deduped.append(cand)
    return deduped


def _descriptions_overlap(desc_a: str, desc_b: str) -> bool:
    if desc_a.lower() == desc_b.lower():
        return True
    toks_a = {w for w in re.findall(r"[a-z0-9]+", desc_a.lower()) if len(w) >= 4}
    toks_b = {w for w in re.findall(r"[a-z0-9]+", desc_b.lower()) if len(w) >= 4}
    if not toks_a or not toks_b:
        return False
    inter = len(toks_a & toks_b)
    union = len(toks_a | toks_b)
    return (inter / union) >= 0.60
