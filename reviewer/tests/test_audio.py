"""Unit tests for audio DSP metrics (LUFS jumps, silence, abrupt cuts) and mocked ASR."""

from __future__ import annotations

import array
import math
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from reviewer.audio import (
    OpenAIWhisperTranscriber,
    align_transcript_to_shots_and_loudness,
    analyze_wav_metrics,
    parse_ffmpeg_ebur128_output,
)
from reviewer.schema import ShotInfo, TranscriptSegment


def _write_wav(path: Path, samples: list[float], sample_rate: int = 16000) -> None:
    pcm = array.array("h", [max(-32767, min(32767, int(round(s * 32767.0)))) for s in samples])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _sine(duration_sec: float, freq_hz: float, amp: float, sr: int = 16000) -> list[float]:
    n = int(round(duration_sec * sr))
    return [amp * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]


class TestAudioAnalysis(unittest.TestCase):
    def test_parse_ffmpeg_ebur128_output(self) -> None:
        sample = (
            "[Parsed_ebur128_0 @ 0x1] t: 0.4    TARGET:-23 LUFS    M: -22.5 S: -22.5\n"
            "[Parsed_ebur128_0 @ 0x1] t: 0.8    TARGET:-23 LUFS    M: -11.2 S: -16.0\n"
            "  Integrated loudness:\n"
            "    I:         -18.4 LUFS\n"
        )
        integrated, timeline = parse_ffmpeg_ebur128_output(sample)
        self.assertAlmostEqual(integrated or 0.0, -18.4, places=2)
        self.assertEqual(len(timeline), 2)
        self.assertAlmostEqual(timeline[1]["lufs"], -11.2, places=2)

    def test_detects_loudness_jump_long_silence_and_abrupt_cut(self) -> None:
        sr = 16000
        # 0.0-2.0s: moderate tone (-22 LUFS)
        # 2.0-4.0s: sudden loud spike (+16 dB louder -> loudness_jump!)
        # 4.0-7.0s: hard drop straight to digital silence at shot 3 cut (abrupt_cut + 3.0s long_silence!)
        # 7.0-9.0s: moderate tone returns
        samples = (
            _sine(2.0, 440.0, 0.08, sr)
            + _sine(2.0, 440.0, 0.55, sr)
            + [0.0] * (3 * sr)
            + _sine(2.0, 440.0, 0.12, sr)
        )
        shots = [
            ShotInfo(shot_id=1, start_time=0.0, end_time=2.0, duration=2.0, mid_time=1.0, start_frame=0, end_frame=60),
            ShotInfo(shot_id=2, start_time=2.0, end_time=4.0, duration=2.0, mid_time=3.0, start_frame=60, end_frame=120),
            ShotInfo(shot_id=3, start_time=4.0, end_time=7.0, duration=3.0, mid_time=5.5, start_frame=120, end_frame=210),
            ShotInfo(shot_id=4, start_time=7.0, end_time=9.0, duration=2.0, mid_time=8.0, start_frame=210, end_frame=270),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "test.wav"
            _write_wav(wav_path, samples, sr)
            res = analyze_wav_metrics(str(wav_path), shots=shots)

        self.assertTrue(res.has_audio)
        self.assertAlmostEqual(res.duration, 9.0, places=1)
        self.assertIsNotNone(res.integrated_lufs)
        kinds = {a.kind for a in res.anomalies}
        self.assertIn("loudness_jump", kinds)
        self.assertIn("abrupt_cut", kinds)
        self.assertIn("long_silence", kinds)

        # Verify abrupt cut timestamp aligns to shot 3 boundary (4.0s)
        abrupt_times = [a.time for a in res.anomalies if a.kind == "abrupt_cut"]
        self.assertTrue(any(abs(t - 4.0) <= 0.05 for t in abrupt_times))

    def test_align_transcript_flags_quiet_voice_and_rushed_cadence(self) -> None:
        sr = 16000
        # 0-2s normal (-14 dB), 2-4s very quiet (-28 dB), 4-6s normal (-14 dB)
        samples = (
            _sine(2.0, 300.0, 0.30, sr)
            + _sine(2.0, 300.0, 0.04, sr)
            + _sine(2.0, 300.0, 0.30, sr)
        )
        shots = [
            ShotInfo(shot_id=1, start_time=0.0, end_time=2.0, duration=2.0, mid_time=1.0, start_frame=0, end_frame=60),
            ShotInfo(shot_id=2, start_time=2.0, end_time=4.0, duration=2.0, mid_time=3.0, start_frame=60, end_frame=120),
            ShotInfo(shot_id=3, start_time=4.0, end_time=6.0, duration=2.0, mid_time=5.0, start_frame=120, end_frame=180),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "voice.wav"
            _write_wav(wav_path, samples, sr)
            res = analyze_wav_metrics(str(wav_path), shots=shots)

        res.transcript = [
            TranscriptSegment(start=0.2, end=1.8, text="Wait right here."),
            TranscriptSegment(start=2.2, end=3.8, text="Mother whispered something faint."),
            TranscriptSegment(
                start=4.1,
                end=5.9,
                text="You must leave right now before he finds out what happened inside that room tonight.",
            ),
        ]
        align_transcript_to_shots_and_loudness(res, shots=shots)
        self.assertEqual(res.transcript[0].shot_ids, [1])
        self.assertEqual(res.transcript[1].shot_ids, [2])
        kinds = {a.kind for a in res.anomalies}
        self.assertIn("quiet_voice", kinds)
        self.assertIn("rushed_cadence", kinds)

    def test_mocked_openai_whisper_transcriber_cost_and_segments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "clip.wav"
            _write_wav(wav_path, _sine(1.0, 440.0, 0.2), 16000)

            fake_resp = mock.Mock()
            fake_resp.raise_for_status = mock.Mock()
            fake_resp.json.return_value = {
                "duration": 60.0,
                "segments": [{"start": 0.5, "end": 2.1, "text": "Who is there?"}],
                "words": [
                    {"start": 0.5, "end": 0.9, "word": "Who"},
                    {"start": 1.0, "end": 1.3, "word": "is"},
                    {"start": 1.4, "end": 2.1, "word": "there?"},
                ],
            }
            with mock.patch("reviewer.audio.requests.post", return_value=fake_resp):
                transcriber = OpenAIWhisperTranscriber(api_key="test-key")
                segs, cost = transcriber.transcribe(str(wav_path), duration_sec=60.0)

        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].text, "Who is there?")
        self.assertEqual(len(segs[0].words), 3)
        self.assertAlmostEqual(cost, 0.006, places=6)


if __name__ == "__main__":
    unittest.main()
