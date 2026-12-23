"""Audio track extraction, DSP loudness/cadence/cut analysis, and timestamped ASR transcription."""

from __future__ import annotations

import array
import base64
import json
import logging
import math
import os
import re
import subprocess
import time
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from reviewer.decompose import find_ffmpeg, find_gstreamer
from reviewer.schema import (
    AudioAnalysisResult,
    AudioAnomaly,
    ShotInfo,
    TranscriptSegment,
    TranscriptWord,
)

logger = logging.getLogger(__name__)

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    np = None  # type: ignore

try:
    import requests  # type: ignore
except ImportError:  # pragma: no cover
    requests = None  # type: ignore


def extract_audio_wav(video_path: str, out_wav_path: str, sample_rate: int = 16000) -> str | None:
    """Extract mono 16-bit PCM WAV track via FFmpeg or GStreamer fallback. Returns None if silent/missing."""
    out = Path(out_wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-sample_fmt",
            "s16",
            str(out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out.exists() and out.stat().st_size > 44:
            return str(out)
        # Video might have no audio stream
        if "does not contain any stream" in proc.stderr.lower() or "output file does not contain any stream" in proc.stderr.lower():
            return None

    gst = find_gstreamer()
    if gst:
        # Demux only audio_0 for MP4/MOV containers so an unlinked high-bitrate video
        # pad never stalls decodebin's internal multiqueue on large 1080p episodes.
        qtdemux_cmd = [
            gst,
            "-q",
            "filesrc",
            f"location={Path(video_path).resolve()}",
            "!",
            "qtdemux",
            "name=demux",
            "demux.audio_0",
            "!",
            "queue",
            "!",
            "decodebin",
            "!",
            "audioconvert",
            "!",
            "audioresample",
            "!",
            f"audio/x-raw,channels=1,rate={sample_rate},format=S16LE",
            "!",
            "wavenc",
            "!",
            "filesink",
            f"location={out.resolve()}",
        ]
        try:
            proc = subprocess.run(
                qtdemux_cmd,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if proc.returncode == 0 and out.exists() and out.stat().st_size > 44:
                return str(out)
        except subprocess.TimeoutExpired:
            logger.warning("GStreamer qtdemux audio extraction timed out on %s", video_path)
            return None

    return None


def parse_ffmpeg_ebur128_output(stderr_text: str) -> tuple[float | None, list[dict[str, float]]]:
    """Parse FFmpeg ebur128 filter output into integrated LUFS and momentary LUFS timeline."""
    timeline: list[dict[str, float]] = []
    # Line pattern: [Parsed_ebur128_0 @ ...] t: 0.4    TARGET:-23 LUFS    M: -24.1 S: -24.1 ...
    line_re = re.compile(r"t:\s*([0-9]+(?:\.[0-9]+)?)\s+.*?M:\s*(-?[0-9]+(?:\.[0-9]+)?)")
    for m in line_re.finditer(stderr_text):
        timeline.append({"time": round(float(m.group(1)), 3), "lufs": round(float(m.group(2)), 2)})

    integrated: float | None = None
    int_match = re.search(r"Integrated loudness:.*?I:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*LUFS", stderr_text, re.S)
    if int_match:
        integrated = float(int_match.group(1))
    return integrated, timeline


def read_wav_mono_float(wav_path: str) -> tuple[list[float], int]:
    """Read PCM WAV file into normalized float samples in [-1.0, 1.0] and sample rate."""
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (expected 16-bit PCM)")

    pcm = array.array("h")
    pcm.frombytes(raw)
    if channels == 1:
        samples = [s / 32768.0 for s in pcm]
    else:
        samples = [
            sum(pcm[i + c] for c in range(channels)) / (channels * 32768.0)
            for i in range(0, len(pcm), channels)
        ]
    return samples, sample_rate


def _rms_to_lufs(mean_sq: float) -> float:
    """Convert mean-square amplitude to BS.1770-calibrated LUFS (floor -70.0)."""
    if mean_sq <= 1e-10:
        return -70.0
    val = -0.691 + 10.0 * math.log10(mean_sq)
    return max(-70.0, min(0.0, val))


def _highpass_k_weight(samples: list[float], sample_rate: int) -> list[float]:
    """Lightweight first-order high-pass filter (~60 Hz) removing sub-bass DC rumble for LUFS approximation."""
    if not samples:
        return []
    rc = 1.0 / (2.0 * math.pi * 60.0)
    dt = 1.0 / max(1, sample_rate)
    alpha = rc / (rc + dt)
    out = [0.0] * len(samples)
    prev_y = 0.0
    prev_x = samples[0]
    for i in range(1, len(samples)):
        x = samples[i]
        y = alpha * (prev_y + x - prev_x)
        out[i] = y
        prev_y = y
        prev_x = x
    return out


def _nearest_shot_id(ts: float, shots: list[ShotInfo] | None) -> int | None:
    if not shots:
        return None
    for s in shots:
        if s.start_time <= ts <= s.end_time:
            return s.shot_id
    return min(shots, key=lambda s: abs(s.mid_time - ts)).shot_id


def analyze_wav_metrics(
    wav_path: str,
    shots: list[ShotInfo] | None = None,
    window_sec: float = 0.4,
    hop_sec: float = 0.1,
    loudness_jump_lu: float = 9.0,
    long_silence_sec: float = 2.5,
    rushed_speech_sec: float = 8.0,
) -> AudioAnalysisResult:
    """Compute LUFS timeline, loudness jumps, silence/pause cadence, clipping, and cut discontinuities."""
    samples, sr = read_wav_mono_float(wav_path)
    duration = len(samples) / float(max(1, sr))
    if not samples or duration <= 0.0:
        return AudioAnalysisResult(
            has_audio=False,
            duration=0.0,
            sample_rate=sr,
            wav_path=wav_path,
        )

    weighted = _highpass_k_weight(samples, sr)
    win_n = max(1, int(round(window_sec * sr)))
    hop_n = max(1, int(round(hop_sec * sr)))

    # Prefix sum of squares for O(N) sliding-window RMS/LUFS computation
    sq_prefix = [0.0] * (len(weighted) + 1)
    acc = 0.0
    for i, v in enumerate(weighted):
        acc += v * v
        sq_prefix[i + 1] = acc

    lufs_timeline: list[dict[str, float]] = []
    block_energies: list[float] = []
    pos = 0
    while pos < len(weighted):
        end = min(len(weighted), pos + win_n)
        count = max(1, end - pos)
        msq = (sq_prefix[end] - sq_prefix[pos]) / count
        lufs = _rms_to_lufs(msq)
        center_t = (pos + count * 0.5) / float(sr)
        lufs_timeline.append({"time": round(center_t, 3), "lufs": round(lufs, 2)})
        if lufs > -70.0:
            block_energies.append(msq)
        pos += hop_n

    # ITU-R BS.1770 two-stage gated integrated loudness
    integrated_lufs: float | None = None
    if block_energies:
        mean_e = sum(block_energies) / len(block_energies)
        ungated_lufs = _rms_to_lufs(mean_e)
        rel_gate = ungated_lufs - 10.0
        gated = [e for e in block_energies if _rms_to_lufs(e) >= rel_gate]
        if gated:
            integrated_lufs = round(_rms_to_lufs(sum(gated) / len(gated)), 2)
        else:
            integrated_lufs = round(ungated_lufs, 2)

    anomalies: list[AudioAnomaly] = []

    # 1. Detect LUFS jumps between non-overlapping active windows (~0.4s apart)
    step_idx = max(1, int(round(window_sec / max(0.01, hop_sec))))
    last_jump_t = -999.0
    for i in range(step_idx, len(lufs_timeline)):
        prev_pt = lufs_timeline[i - step_idx]
        curr_pt = lufs_timeline[i]
        if prev_pt["lufs"] > -42.0 and curr_pt["lufs"] > -42.0:
            delta = curr_pt["lufs"] - prev_pt["lufs"]
            if abs(delta) >= loudness_jump_lu and (curr_pt["time"] - last_jump_t) >= 1.2:
                direction = "spike" if delta > 0 else "drop"
                t_event = round((prev_pt["time"] + curr_pt["time"]) * 0.5, 2)
                sev_score = min(1.0, 0.55 + (abs(delta) - loudness_jump_lu) / 15.0)
                anomalies.append(
                    AudioAnomaly(
                        time=t_event,
                        end_time=round(curr_pt["time"], 2),
                        kind="loudness_jump",
                        severity_score=round(sev_score, 3),
                        metric_value=round(delta, 2),
                        description=(
                            f"Abrupt audio volume {direction} of {delta:+.1f} LU "
                            f"(from {prev_pt['lufs']:.1f} to {curr_pt['lufs']:.1f} LUFS)."
                        ),
                        shot_id=_nearest_shot_id(t_event, shots),
                    )
                )
                last_jump_t = curr_pt["time"]

    # 2. Silence / speech segmentation & pause cadence
    active_vals = sorted(pt["lufs"] for pt in lufs_timeline if pt["lufs"] > -55.0)
    median_active = active_vals[len(active_vals) // 2] if active_vals else -24.0
    vad_threshold = max(-48.0, min(-32.0, median_active - 18.0))

    silence_spans: list[dict[str, float]] = []
    speech_spans: list[dict[str, float]] = []
    if lufs_timeline:
        curr_is_speech = lufs_timeline[0]["lufs"] >= vad_threshold
        seg_start = 0.0
        for pt in lufs_timeline[1:]:
            is_speech = pt["lufs"] >= vad_threshold
            if is_speech != curr_is_speech:
                seg_end = pt["time"]
                if curr_is_speech:
                    if seg_end - seg_start >= 0.2:
                        speech_spans.append({"start": round(seg_start, 3), "end": round(seg_end, 3)})
                else:
                    if seg_end - seg_start >= 0.15:
                        silence_spans.append({"start": round(seg_start, 3), "end": round(seg_end, 3)})
                seg_start = seg_end
                curr_is_speech = is_speech
        # Final span
        seg_end = round(duration, 3)
        if curr_is_speech and seg_end - seg_start >= 0.2:
            speech_spans.append({"start": round(seg_start, 3), "end": seg_end})
        elif (not curr_is_speech) and seg_end - seg_start >= 0.15:
            silence_spans.append({"start": round(seg_start, 3), "end": seg_end})

    total_speech = sum(sp["end"] - sp["start"] for sp in speech_spans)
    speech_ratio = min(1.0, total_speech / max(0.01, duration))

    # Interior pauses (strictly between speech segments)
    interior_pauses = [
        sp for sp in silence_spans if sp["start"] > 0.3 and sp["end"] < duration - 0.3
    ]
    mean_pause = (
        sum(sp["end"] - sp["start"] for sp in interior_pauses) / len(interior_pauses)
        if interior_pauses
        else 0.0
    )

    for sp in interior_pauses:
        p_dur = sp["end"] - sp["start"]
        if p_dur >= long_silence_sec:
            anomalies.append(
                AudioAnomaly(
                    time=round(sp["start"], 2),
                    end_time=round(sp["end"], 2),
                    kind="long_silence",
                    severity_score=round(min(0.95, 0.55 + (p_dur - long_silence_sec) / 4.0), 3),
                    metric_value=round(p_dur, 2),
                    description=f"Extended dead-air silence lasting {p_dur:.1f}s slows episode pacing.",
                    shot_id=_nearest_shot_id(sp["start"], shots),
                )
            )

    for sp in speech_spans:
        s_dur = sp["end"] - sp["start"]
        if s_dur >= rushed_speech_sec:
            anomalies.append(
                AudioAnomaly(
                    time=round(sp["start"], 2),
                    end_time=round(sp["end"], 2),
                    kind="rushed_cadence",
                    severity_score=round(min(0.9, 0.55 + (s_dur - rushed_speech_sec) / 10.0), 3),
                    metric_value=round(s_dur, 2),
                    description=(
                        f"Continuous audio/speech for {s_dur:.1f}s with no natural pauses; "
                        "delivery may feel robotic or rushed."
                    ),
                    shot_id=_nearest_shot_id(sp["start"], shots),
                )
            )

    # 3. Abrupt cut discontinuities around shot boundaries
    if shots and len(shots) > 1:
        win_60 = max(1, int(round(0.060 * sr)))
        win_10 = max(1, int(round(0.010 * sr)))
        for shot in shots[1:]:
            cut_idx = int(round(shot.start_time * sr))
            if cut_idx < win_60 + 2 or cut_idx + win_60 + 2 >= len(samples):
                continue
            pre = samples[cut_idx - win_60 : cut_idx - win_10]
            post = samples[cut_idx + win_10 : cut_idx + win_60]
            pre_db = _rms_to_lufs(sum(v * v for v in pre) / max(1, len(pre)))
            post_db = _rms_to_lufs(sum(v * v for v in post) / max(1, len(post)))

            # Check hard-cut truncation (loud speech/music chopped instantly to digital silence)
            hard_drop = (pre_db > -28.0 and post_db < -48.0 and (pre_db - post_db) >= 20.0)
            hard_slam = (pre_db < -48.0 and post_db > -22.0 and (post_db - pre_db) >= 24.0)

            # Check boundary waveform click / discontinuity
            boundary_slice = samples[cut_idx - win_10 : cut_idx + win_10]
            max_step = 0.0
            for k in range(1, len(boundary_slice)):
                d = abs(boundary_slice[k] - boundary_slice[k - 1])
                if d > max_step:
                    max_step = d
            local_steps = [
                abs(pre[k] - pre[k - 1]) for k in range(1, len(pre))
            ]
            local_med_step = sorted(local_steps)[len(local_steps) // 2] if local_steps else 0.0
            has_click = max_step >= 0.45 and max_step >= max(0.25, local_med_step * 6.0)

            if hard_drop or has_click or hard_slam:
                reason = (
                    f"audio cuts abruptly from {pre_db:.1f} to {post_db:.1f} LUFS"
                    if (hard_drop or hard_slam)
                    else f"waveform click discontinuity (step {max_step:.2f})"
                )
                anomalies.append(
                    AudioAnomaly(
                        time=round(shot.start_time, 2),
                        end_time=round(shot.start_time + 0.1, 2),
                        kind="abrupt_cut",
                        severity_score=0.78 if (hard_drop or has_click) else 0.65,
                        metric_value=round(abs(pre_db - post_db) if not has_click else max_step, 3),
                        description=f"Abrupt audio transition at shot {shot.shot_id} cut ({reason}).",
                        shot_id=shot.shot_id,
                    )
                )

    # 4. Clipping detection (0.5s windows)
    clip_win = max(1, int(round(0.5 * sr)))
    last_clip_t = -999.0
    for start_i in range(0, len(samples), clip_win):
        chunk = samples[start_i : start_i + clip_win]
        if not chunk:
            continue
        clipped = sum(1 for v in chunk if abs(v) >= 0.99)
        ratio = clipped / len(chunk)
        t_clip = start_i / float(sr)
        if ratio >= 0.008 and (t_clip - last_clip_t) >= 2.0:
            anomalies.append(
                AudioAnomaly(
                    time=round(t_clip, 2),
                    end_time=round(t_clip + 0.5, 2),
                    kind="clipping",
                    severity_score=0.75,
                    metric_value=round(ratio * 100.0, 2),
                    description=f"Audio distortion/clipping detected ({ratio * 100:.1f}% peak samples clipped).",
                    shot_id=_nearest_shot_id(t_clip, shots),
                )
            )
            last_clip_t = t_clip

    return AudioAnalysisResult(
        has_audio=True,
        duration=round(duration, 3),
        sample_rate=sr,
        wav_path=wav_path,
        integrated_lufs=integrated_lufs,
        lufs_timeline=lufs_timeline,
        silence_spans=silence_spans,
        speech_spans=speech_spans,
        mean_pause_duration=round(mean_pause, 3),
        speech_ratio=round(speech_ratio, 3),
        anomalies=anomalies,
    )


# --- Timestamped ASR Transcribers ---


class Transcriber(ABC):
    """Abstract interface for timestamped speech-to-text transcription."""

    name: str = "base"

    @abstractmethod
    def transcribe(self, wav_path: str, duration_sec: float = 0.0) -> tuple[list[TranscriptSegment], float]:
        """Return (transcript_segments, cost_usd)."""


class NoOpTranscriber(Transcriber):
    """Offline / no-ASR fallback transcriber."""

    name = "none"

    def transcribe(self, wav_path: str, duration_sec: float = 0.0) -> tuple[list[TranscriptSegment], float]:
        return [], 0.0


class FasterWhisperTranscriber(Transcriber):
    """Local faster-whisper ASR transcriber (zero API cost)."""

    name = "faster-whisper"

    def __init__(self, model_size: str = "base", device: str = "auto", compute_type: str = "int8") -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type

    def transcribe(self, wav_path: str, duration_sec: float = 0.0) -> tuple[list[TranscriptSegment], float]:
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        raw_segments, _info = model.transcribe(wav_path, word_timestamps=True, vad_filter=True)
        segments: list[TranscriptSegment] = []
        for seg in raw_segments:
            words = [
                TranscriptWord(
                    start=round(float(w.start), 3),
                    end=round(float(w.end), 3),
                    word=str(w.word).strip(),
                    probability=float(w.probability) if getattr(w, "probability", None) is not None else None,
                )
                for w in (getattr(seg, "words", None) or [])
                if str(w.word).strip()
            ]
            text = str(seg.text).strip()
            if text:
                segments.append(
                    TranscriptSegment(
                        start=round(float(seg.start), 3),
                        end=round(float(seg.end), 3),
                        text=text,
                        words=words,
                    )
                )
        return segments, 0.0


class OpenAIWhisperTranscriber(Transcriber):
    """OpenAI Whisper API transcriber with word + segment timestamps ($0.006/min)."""

    name = "openai-whisper"

    def __init__(self, api_key: str | None = None, model: str = "whisper-1") -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model

    def transcribe(self, wav_path: str, duration_sec: float = 0.0) -> tuple[list[TranscriptSegment], float]:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIWhisperTranscriber")
        if requests is None:
            raise RuntimeError("requests package is required for OpenAIWhisperTranscriber")

        with open(wav_path, "rb") as fh:
            resp = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files={"file": (Path(wav_path).name, fh, "audio/wav")},
                data={
                    "model": self.model,
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": ["segment", "word"],
                },
                timeout=120,
            )
        resp.raise_for_status()
        payload = resp.json()

        all_words = [
            TranscriptWord(
                start=round(float(w.get("start", 0.0)), 3),
                end=round(float(w.get("end", 0.0)), 3),
                word=str(w.get("word", "")).strip(),
            )
            for w in payload.get("words", [])
            if str(w.get("word", "")).strip()
        ]
        segments: list[TranscriptSegment] = []
        for seg in payload.get("segments", []):
            s_t = round(float(seg.get("start", 0.0)), 3)
            e_t = round(float(seg.get("end", s_t)), 3)
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            seg_words = [w for w in all_words if w.start >= s_t - 0.05 and w.end <= e_t + 0.05]
            segments.append(TranscriptSegment(start=s_t, end=e_t, text=text, words=seg_words))

        dur_min = max(duration_sec, float(payload.get("duration") or 0.0)) / 60.0
        cost = round(dur_min * 0.006, 6)
        return segments, cost


class GeminiAudioTranscriber(Transcriber):
    """Gemini native audio transcription returning timestamped JSON segments."""

    name = "gemini-audio"

    def __init__(self, api_key: str | None = None, model: str = "gemini-3.5-flash-lite") -> None:
        from reviewer.env import load_dotenv_if_present

        load_dotenv_if_present()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        self.model = model

    def transcribe(self, wav_path: str, duration_sec: float = 0.0) -> tuple[list[TranscriptSegment], float]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is required for GeminiAudioTranscriber")
        if requests is None:
            raise RuntimeError("requests package is required for GeminiAudioTranscriber")

        audio_b64 = base64.b64encode(Path(wav_path).read_bytes()).decode("ascii")
        prompt = (
            "Transcribe all spoken dialogue and voice-over in this audio with accurate timestamps formatted as M:SS.s "
            "(for example '0:08.4', '1:16.5', '2:04.2' — never write 116.5 for 1:16.5). "
            "Preserve exact spoken words verbatim (including dropped words or mispronunciations if audible). "
            "Return ONLY a JSON object: "
            '{"segments": [{"start": "0:01.2", "end": "0:03.5", "text": "..."}]}. '
            "If there is no speech, return {\"segments\": []}."
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.0,
                "maxOutputTokens": 4096,
            },
        }
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            json=body,
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        # Gemini 3.5 Flash-Lite approximate pricing (~$0.10/1M in, $0.40/1M out)
        cost = round((in_tok * 0.10 + out_tok * 0.40) / 1_000_000.0, 6)

        text_out = ""
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if part.get("thought"):
                    continue
                if "text" in part:
                    text_out += part["text"]
        parsed: dict[str, Any] = {"segments": []}
        if text_out.strip():
            try:
                parsed = json.loads(text_out)
            except json.JSONDecodeError:
                m = re.search(r"\{[\s\S]*\}", text_out)
                if m:
                    parsed = json.loads(m.group(0))

        from reviewer.schema import parse_timecode

        def _parse_ts(val: Any) -> float:
            if isinstance(val, (int, float)):
                return max(0.0, float(val))
            s = str(val or "0").strip()
            try:
                return max(0.0, parse_timecode(s))
            except ValueError:
                return 0.0

        segments: list[TranscriptSegment] = []
        for item in parsed.get("segments", []):
            txt = str(item.get("text", "")).strip()
            if not txt:
                continue
            s_t = round(_parse_ts(item.get("start", 0.0)), 3)
            e_t = round(max(s_t, _parse_ts(item.get("end", s_t))), 3)
            if duration_sec > 0.0 and s_t > duration_sec + 1.0:
                continue
            segments.append(TranscriptSegment(start=s_t, end=min(e_t, duration_sec) if duration_sec > 0 else e_t, text=txt))
        return segments, cost


def create_transcriber(provider: str = "auto") -> Transcriber:
    """Create the best available ASR transcriber according to requested provider."""
    prov = provider.strip().lower()
    if prov in {"none", "off", "offline"}:
        return NoOpTranscriber()
    if prov == "openai":
        return OpenAIWhisperTranscriber()
    if prov == "faster-whisper":
        return FasterWhisperTranscriber()
    if prov == "gemini":
        return GeminiAudioTranscriber()

    # Auto selection priority: local faster-whisper -> OpenAI Whisper -> Gemini Audio -> none
    try:
        __import__("faster_whisper")
        return FasterWhisperTranscriber()
    except ImportError:
        pass
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAIWhisperTranscriber()
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return GeminiAudioTranscriber()
    return NoOpTranscriber()


def align_transcript_to_shots_and_loudness(
    audio_result: AudioAnalysisResult,
    shots: list[ShotInfo] | None = None,
    quiet_delta_lu: float = 7.5,
    fast_wps_threshold: float = 4.4,
) -> None:
    """Align transcript segments to shots/LUFS and detect quiet-voice or rushed-delivery anomalies."""
    if not audio_result.transcript:
        return

    seg_loudnesses: list[float] = []
    for seg in audio_result.transcript:
        if shots:
            seg.shot_ids = [
                s.shot_id for s in shots if s.end_time > seg.start and s.start_time < seg.end
            ]
        # Compute mean LUFS over segment span
        pts = [
            pt["lufs"]
            for pt in audio_result.lufs_timeline
            if seg.start <= pt["time"] <= seg.end and pt["lufs"] > -60.0
        ]
        if pts:
            seg.loudness_lufs = round(sum(pts) / len(pts), 2)
            seg_loudnesses.append(seg.loudness_lufs)

        dur = max(0.05, seg.end - seg.start)
        word_count = len(seg.words) if seg.words else len(seg.text.split())
        seg.speech_rate_wps = round(word_count / dur, 2)

        # Rushed / unintelligible AI speech rate detection
        if word_count >= 8 and dur >= 1.5 and seg.speech_rate_wps >= fast_wps_threshold:
            audio_result.anomalies.append(
                AudioAnomaly(
                    time=round(seg.start, 2),
                    end_time=round(seg.end, 2),
                    kind="rushed_cadence",
                    severity_score=round(min(0.92, 0.65 + (seg.speech_rate_wps - fast_wps_threshold) * 0.15), 3),
                    metric_value=seg.speech_rate_wps,
                    description=(
                        f"Dialogue delivery is unusually fast ({seg.speech_rate_wps:.1f} words/sec) "
                        "without breathing pauses, reducing clarity."
                    ),
                    shot_id=seg.shot_ids[0] if seg.shot_ids else _nearest_shot_id(seg.start, shots),
                )
            )

    if len(seg_loudnesses) >= 2:
        sorted_l = sorted(seg_loudnesses)
        median_speech_lufs = sorted_l[len(sorted_l) // 2]
        for seg in audio_result.transcript:
            dur = seg.end - seg.start
            word_count = len(seg.text.split())
            if seg.loudness_lufs is not None and dur >= 0.6 and word_count >= 2:
                diff = median_speech_lufs - seg.loudness_lufs
                if diff >= quiet_delta_lu:
                    audio_result.anomalies.append(
                        AudioAnomaly(
                            time=round(seg.start, 2),
                            end_time=round(seg.end, 2),
                            kind="quiet_voice",
                            severity_score=round(min(0.95, 0.65 + (diff - quiet_delta_lu) / 10.0), 3),
                            metric_value=round(-diff, 2),
                            description=(
                                f"Dialogue/VO '{seg.text[:45]}' is {diff:.1f} LU quieter than the "
                                "episode average and hard to hear clearly."
                            ),
                            shot_id=seg.shot_ids[0] if seg.shot_ids else _nearest_shot_id(seg.start, shots),
                        )
                    )


def analyze_audio(
    video_path: str,
    work_dir: str,
    shots: list[ShotInfo] | None = None,
    asr_provider: str = "auto",
    transcriber: Transcriber | None = None,
    duration_fallback: float = 0.0,
) -> AudioAnalysisResult:
    """Extract audio from MP4, compute DSP metrics, run ASR, and align transcript to shots."""
    wav_path = str(Path(work_dir) / "audio_16k_mono.wav")
    extracted = extract_audio_wav(video_path, wav_path, sample_rate=16000)
    if not extracted:
        return AudioAnalysisResult(
            has_audio=False,
            duration=round(duration_fallback, 3),
            wav_path=None,
            anomalies=[
                AudioAnomaly(
                    time=0.0,
                    end_time=round(duration_fallback, 2),
                    kind="missing_audio",
                    severity_score=0.95,
                    metric_value=0.0,
                    description="Episode video has no audible audio track.",
                    shot_id=shots[0].shot_id if shots else None,
                )
            ],
            asr_backend="none",
        )

    result = analyze_wav_metrics(extracted, shots=shots)

    asr = transcriber if transcriber is not None else create_transcriber(asr_provider)
    t0 = time.monotonic()
    try:
        segments, cost = asr.transcribe(extracted, duration_sec=result.duration)
        result.transcript = segments
        result.asr_cost_usd = cost
        result.asr_backend = asr.name
    except Exception as exc:
        logger.warning("ASR transcription failed (%s): %s", asr.name, exc)
        result.asr_backend = f"{asr.name}:failed"
    result.asr_elapsed_seconds = round(time.monotonic() - t0, 3)

    align_transcript_to_shots_and_loudness(result, shots=shots)
    return result
