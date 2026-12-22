"""End-to-end tests for multi-pass analyzers, critic/dedup snapping, telemetry, and CLI."""

from __future__ import annotations

import array
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import jsonschema
from PIL import Image

from reviewer.analyzers import ModelResponse, VisionLanguageClient
from reviewer.audio import Transcriber
from reviewer.cli import main as cli_main
from reviewer.pipeline import EpisodeReviewPipeline, PipelineConfig
from reviewer.schema import (
    REVIEW_JSON_SCHEMA,
    CharacterCluster,
    DecompositionResult,
    ShotInfo,
    ShotPairGrid,
    TranscriptSegment,
    VideoMetadata,
    validate_review_payload,
)


class MockVLMClient(VisionLanguageClient):
    """Deterministic in-memory mock VLM emitting multi-pass candidates + duplicates + false positives."""

    provider_name = "mock-vlm"
    model_name = "mock-multimodal-1"
    supports_audio = True
    is_offline = False

    def __init__(self) -> None:
        self.calls: list[str] = []

    def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[str] | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse:
        sp = system_prompt.upper()
        self.calls.append(sp[:60])

        if "CHARACTER CONSISTENCY" in sp:
            payload = {
                "issues": [
                    {
                        "time": 6.8,
                        "shot_id": 3,
                        "category": "character_consistency",
                        "severity": "critical",
                        "confidence": 0.91,
                        "snap_mode": "shot",
                        "description": "Lead actress's hairstyle and jacket color change abruptly in shot 3.",
                    },
                    {
                        "time": 7.0,
                        "shot_id": 3,
                        "category": "character_consistency",
                        "severity": "minor",
                        "confidence": 0.30,  # Low-confidence false positive -> should be dropped by critic
                        "snap_mode": "shot",
                        "description": "Maybe lighting slightly changes her cheek shading.",
                    },
                ]
            }
        elif "CROSS-SHOT CONTINUITY" in sp:
            payload = {
                "issues": [
                    {
                        "time": 3.25,  # Slightly off from exact shot 2 boundary at 3.5s -> should snap to 3.5!
                        "shot_id": 2,
                        "category": "continuity",
                        "severity": "critical",
                        "confidence": 0.88,
                        "snap_mode": "boundary",
                        "description": "Wet face from shot 1 abruptly becomes completely dry after the cut to shot 2.",
                    },
                    {
                        "time": 3.6,  # Duplicate of the above continuity issue within 2s window -> should dedup!
                        "shot_id": 2,
                        "category": "continuity",
                        "severity": "minor",
                        "confidence": 0.72,
                        "snap_mode": "boundary",
                        "description": "Wet face disappears across the cut into shot 2.",
                    },
                ]
            }
        elif "VISUAL DEFECTS" in sp:
            payload = {
                "issues": [
                    {
                        "time": 9.8,
                        "shot_id": 4,
                        "category": "visual_defects",
                        "severity": "critical",
                        "confidence": 0.87,
                        "snap_mode": "shot",
                        "description": "On-screen text on the letter is garbled and misspelled as 'uninvitid'.",
                    }
                ]
            }
        elif "VOICE DELIVERY" in sp:
            payload = {
                "issues": [
                    {
                        "time": 11.2,
                        "shot_id": 4,
                        "category": "audio",
                        "severity": "minor",
                        "confidence": 0.80,
                        "snap_mode": "exact",
                        "description": "Voice delivery sounds flat and robotic with no pause between lines.",
                    }
                ]
            }
        elif "PACING" in sp:
            payload = {
                "issues": [
                    {
                        "time": 0.4,
                        "shot_id": 1,
                        "category": "story",
                        "severity": "critical",
                        "confidence": 0.85,
                        "snap_mode": "shot",
                        "description": "Opening 3 seconds hold on a static wide shot with no immediate hook.",
                    }
                ]
            }
        elif "CRITIC" in sp:
            # Pass candidates back after confirming high-signal findings (deterministic critic still snaps/dedups)
            payload = {
                "issues": [
                    {
                        "time": 0.4,
                        "shot_id": 1,
                        "category": "story",
                        "severity": "critical",
                        "confidence": 0.85,
                        "snap_mode": "shot",
                        "description": "Opening 3 seconds hold on a static wide shot with no immediate hook.",
                    },
                    {
                        "time": 3.25,
                        "shot_id": 2,
                        "category": "continuity",
                        "severity": "critical",
                        "confidence": 0.88,
                        "snap_mode": "boundary",
                        "description": "Wet face from shot 1 abruptly becomes completely dry after the cut to shot 2.",
                    },
                    {
                        "time": 3.6,
                        "shot_id": 2,
                        "category": "continuity",
                        "severity": "minor",
                        "confidence": 0.72,
                        "snap_mode": "boundary",
                        "description": "Wet face disappears across the cut into shot 2.",
                    },
                    {
                        "time": 6.8,
                        "shot_id": 3,
                        "category": "character_consistency",
                        "severity": "critical",
                        "confidence": 0.91,
                        "snap_mode": "shot",
                        "description": "Lead actress's hairstyle and jacket color change abruptly in shot 3.",
                    },
                    {
                        "time": 7.0,
                        "shot_id": 3,
                        "category": "character_consistency",
                        "severity": "minor",
                        "confidence": 0.30,
                        "snap_mode": "shot",
                        "description": "Maybe lighting slightly changes her cheek shading.",
                    },
                    {
                        "time": 9.8,
                        "shot_id": 4,
                        "category": "visual_defects",
                        "severity": "critical",
                        "confidence": 0.87,
                        "snap_mode": "shot",
                        "description": "On-screen text on the letter is garbled and misspelled as 'uninvitid'.",
                    },
                    {
                        "time": 11.2,
                        "shot_id": 4,
                        "category": "audio",
                        "severity": "minor",
                        "confidence": 0.80,
                        "snap_mode": "exact",
                        "description": "Voice delivery sounds flat and robotic with no pause between lines.",
                    },
                ]
            }
        else:
            payload = {"issues": []}

        return ModelResponse(
            text=json.dumps(payload),
            parsed_json=payload,
            input_tokens=1200,
            output_tokens=200,
            cost_usd=0.0025,
            elapsed_seconds=0.01,
            model=self.model_name,
        )


class MockTranscriber(Transcriber):
    name = "mock-asr"

    def transcribe(self, wav_path: str, duration_sec: float = 0.0) -> tuple[list[TranscriptSegment], float]:
        return (
            [
                TranscriptSegment(start=3.6, end=6.0, text="Why are you still standing here?"),
                TranscriptSegment(start=9.2, end=12.0, text="Read the invitation letter carefully."),
            ],
            0.0012,
        )


class StubDecomposer:
    """Builds a synthetic DecompositionResult on disk without requiring external binaries."""

    def decompose(self, video_path: str, work_dir: str) -> DecompositionResult:
        wdir = Path(work_dir)
        kf = wdir / "kf.jpg"
        Image.new("RGB", (180, 320), (40, 50, 70)).save(kf)
        pair_img = wdir / "pair.jpg"
        Image.new("RGB", (360, 320), (60, 60, 60)).save(pair_img)

        shots = [
            ShotInfo(
                shot_id=1,
                start_time=0.0,
                end_time=3.5,
                duration=3.5,
                mid_time=1.75,
                start_frame=0,
                end_frame=105,
                is_static=True,
                shot_scale="wide",
                keyframes=[{"role": "mid", "time": 1.75, "path": str(kf)}],
            ),
            ShotInfo(
                shot_id=2,
                start_time=3.5,
                end_time=6.5,
                duration=3.0,
                mid_time=5.0,
                start_frame=105,
                end_frame=195,
                is_static=False,
                shot_scale="wide",
                keyframes=[{"role": "mid", "time": 5.0, "path": str(kf)}],
            ),
            ShotInfo(
                shot_id=3,
                start_time=6.5,
                end_time=9.0,
                duration=2.5,
                mid_time=7.75,
                start_frame=195,
                end_frame=270,
                is_static=False,
                shot_scale="close_up",
                keyframes=[{"role": "mid", "time": 7.75, "path": str(kf)}],
            ),
            ShotInfo(
                shot_id=4,
                start_time=9.0,
                end_time=12.5,
                duration=3.5,
                mid_time=10.75,
                start_frame=270,
                end_frame=375,
                is_static=False,
                shot_scale="medium",
                keyframes=[{"role": "mid", "time": 10.75, "path": str(kf)}],
            ),
        ]
        return DecompositionResult(
            metadata=VideoMetadata(
                path=video_path,
                duration=12.5,
                fps=30.0,
                width=720,
                height=1280,
                frame_count=375,
                has_audio=True,
                is_vertical=True,
            ),
            shots=shots,
            shot_pair_grids=[
                ShotPairGrid(
                    pair_index=1,
                    shot_a_id=1,
                    shot_b_id=2,
                    boundary_time=3.5,
                    image_path=str(pair_img),
                )
            ],
            grouped_pair_sheet_paths=[str(pair_img)],
            contact_sheet_paths=[str(kf)],
            character_clusters=[
                CharacterCluster(
                    cluster_id="C1",
                    shot_ids=[2, 3],
                    timestamps=[5.0, 7.75],
                    crop_paths=[str(kf), str(kf)],
                    strip_image_path=str(pair_img),
                    appearance_variance=0.12,
                )
            ],
            work_dir=work_dir,
            backend="stub",
        )


class TestPipelineAndCLI(unittest.TestCase):
    def test_full_mocked_pipeline_critic_snapping_dedup_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_mp4 = tmp_path / "ep01.mp4"
            fake_mp4.write_bytes(b"mock mp4")

            # Create a real clean WAV so audio DSP runs without needing ffmpeg
            wav_path = tmp_path / "audio_16k_mono.wav"
            sr = 16000
            samples = [0.15 * math.sin(2.0 * math.pi * 350.0 * i / sr) for i in range(int(12.5 * sr))]
            pcm = array.array("h", [int(s * 32767) for s in samples])
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            from reviewer.audio import align_transcript_to_shots_and_loudness, analyze_wav_metrics

            def fake_audio_analyzer(video_path, work_dir, shots, asr_provider, transcriber, duration_fallback):
                res = analyze_wav_metrics(str(wav_path), shots=shots)
                segs, cost = transcriber.transcribe(str(wav_path), res.duration)
                res.transcript = segs
                res.asr_cost_usd = cost
                res.asr_backend = transcriber.name
                align_transcript_to_shots_and_loudness(res, shots=shots)
                return res

            mock_vlm = MockVLMClient()
            pipeline = EpisodeReviewPipeline(
                config=PipelineConfig(provider="auto", parallel_passes=True, min_confidence=0.55),
                decomposer=StubDecomposer(),  # type: ignore[arg-type]
                vlm_client=mock_vlm,
                transcriber=MockTranscriber(),
                audio_analyzer_fn=fake_audio_analyzer,
            )
            output = pipeline.run(str(fake_mp4))

        # All 5 specialized passes + 1 critic pass = 6 VLM calls
        self.assertEqual(len(mock_vlm.calls), 6)

        # Strict schema compliance
        payload = output.result.to_dict()
        self.assertEqual(validate_review_payload(payload), [])
        jsonschema.validate(instance=payload, schema=REVIEW_JSON_SCHEMA)

        # Telemetry: 6 * $0.0025 VLM + $0.0012 ASR = $0.0162
        self.assertAlmostEqual(output.result.cost_usd, 0.0162, places=6)
        self.assertGreaterEqual(output.result.elapsed_seconds, 0.0)
        self.assertEqual(len(output.telemetry.passes), 6)

        # Check critic filtering, deduplication, and exact shot-boundary timestamp snapping:
        # 1. Low-confidence "Maybe lighting..." should be dropped
        self.assertFalse(any("Maybe lighting" in i.description for i in output.result.issues))
        # 2. Duplicate continuity issues at 3.25s and 3.6s should merge into ONE snapped cleanly to shot 2 boundary (3.5s)
        cont_issues = [i for i in output.result.issues if i.category == "continuity"]
        self.assertEqual(len(cont_issues), 1)
        self.assertAlmostEqual(cont_issues[0].time, 3.5, places=2)
        self.assertEqual(cont_issues[0].timecode, "0:03.5")
        self.assertEqual(cont_issues[0].severity, "critical")

        # 3. All 5 categories represented and sorted chronologically
        cats = {i.category for i in output.result.issues}
        self.assertEqual(cats, {"character_consistency", "continuity", "visual_defects", "audio", "story"})
        times = [i.time for i in output.result.issues]
        self.assertEqual(times, sorted(times))

    def test_cli_end_to_end_on_real_synthesized_mp4(self) -> None:
        gst = shutil.which("gst-launch-1.0")
        if not gst:
            self.skipTest("gst-launch-1.0 not installed to synthesize real MP4")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mp4_path = tmp_path / "synthetic_episode.mp4"
            out_json = tmp_path / "review.json"
            diag_json = tmp_path / "diagnostics.json"

            # Synthesize a real 4-second vertical MP4 with video + audio via GStreamer
            cmd = [
                gst,
                "-q",
                "videotestsrc",
                "num-buffers=120",
                "pattern=smpte",
                "!",
                "video/x-raw,width=180,height=320,framerate=30/1",
                "!",
                "avenc_mpeg4",
                "!",
                "mux.",
                "audiotestsrc",
                "num-buffers=172",
                "freq=440",
                "volume=0.25",
                "!",
                "audio/x-raw,rate=16000,channels=1",
                "!",
                "avenc_aac",
                "!",
                "mux.",
                "mp4mux",
                "name=mux",
                "!",
                "filesink",
                f"location={mp4_path}",
            ]
            gen = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if gen.returncode != 0 or not mp4_path.exists():
                self.skipTest(f"Could not synthesize MP4: {gen.stderr}")

            # Run CLI as `python -m reviewer.cli <video.mp4> -o <out.json>`
            cli_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "reviewer.cli",
                    str(mp4_path),
                    "-o",
                    str(out_json),
                    "--provider",
                    "offline",
                    "--diagnostics",
                    str(diag_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cli_proc.returncode, 0, msg=cli_proc.stderr)
            self.assertTrue(out_json.exists())
            self.assertTrue(diag_json.exists())

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(validate_review_payload(payload), [])
            jsonschema.validate(instance=payload, schema=REVIEW_JSON_SCHEMA)
            self.assertGreater(payload["duration"], 3.0)
            self.assertEqual(payload["cost_usd"], 0.0)
            self.assertGreater(payload["elapsed_seconds"], 0.0)

            diag = json.loads(diag_json.read_text(encoding="utf-8"))
            self.assertGreaterEqual(diag["decomposition"]["shot_count"], 1)
            self.assertTrue(diag["audio"]["has_audio"])

    def test_cli_missing_file_returns_nonzero(self) -> None:
        code = cli_main(["/nonexistent/missing_episode.mp4", "--provider", "offline"])
        self.assertEqual(code, 2)

    def test_story_pacing_deterministic_detectors(self) -> None:
        from reviewer.analyzers import OfflineHeuristicClient, StoryPacingAnalyzer
        from reviewer.schema import AudioAnalysisResult

        shots = [
            # Shot 1: 3.4s static wide opening with no speech -> opening 3s hook issue
            ShotInfo(shot_id=1, start_time=0.0, end_time=3.4, duration=3.4, mid_time=1.7, start_frame=0, end_frame=102, is_static=True, shot_scale="wide"),
            # Shot 2: wide shot consecutive with Shot 1 -> consecutive wide shots
            ShotInfo(shot_id=2, start_time=3.4, end_time=5.4, duration=2.0, mid_time=4.4, start_frame=102, end_frame=162, is_static=False, shot_scale="wide"),
            # Shot 3: ultra-short flash frame (0.25s) between normal shots
            ShotInfo(shot_id=3, start_time=5.4, end_time=5.65, duration=0.25, mid_time=5.52, start_frame=162, end_frame=170, is_static=False, shot_scale="close_up"),
            # Shot 4: 4.0s static dead filler shot without dialogue
            ShotInfo(shot_id=4, start_time=5.65, end_time=9.65, duration=4.0, mid_time=7.65, start_frame=170, end_frame=290, is_static=True, shot_scale="medium"),
            # Shot 5: 3.0s static wide ending with no closing speech -> weak ending payoff
            ShotInfo(shot_id=5, start_time=9.65, end_time=12.65, duration=3.0, mid_time=11.15, start_frame=290, end_frame=380, is_static=True, shot_scale="wide"),
        ]
        decomp = DecompositionResult(
            metadata=VideoMetadata(path="ep.mp4", duration=12.65, fps=30.0, width=720, height=1280, frame_count=380),
            shots=shots,
            shot_pair_grids=[],
            grouped_pair_sheet_paths=[],
            contact_sheet_paths=[],
            character_clusters=[],
            work_dir="/tmp",
            backend="stub",
        )
        audio = AudioAnalysisResult(
            has_audio=True,
            duration=12.65,
            speech_spans=[{"start": 3.5, "end": 5.2}],
        )
        cands, _tel = StoryPacingAnalyzer().run(decomp, audio, OfflineHeuristicClient())
        evidences = {c.evidence for c in cands}
        self.assertIn("opening_3s_static_no_speech", evidences)
        self.assertTrue(any(e.startswith("consecutive_wide=") for e in evidences))
        self.assertTrue(any(e.startswith("flash_shot_dur=") for e in evidences))
        self.assertTrue(any(e.startswith("dead_filler_dur=") for e in evidences))
        self.assertIn("weak_static_wide_ending", evidences)

    def test_gemini_and_openai_clients_mocked_http_telemetry(self) -> None:
        from unittest import mock

        from reviewer.analyzers import GeminiClient, OpenAIClient

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "frame.jpg"
            Image.new("RGB", (64, 64), (100, 120, 140)).save(img_path)

            gemini_resp = mock.Mock()
            gemini_resp.raise_for_status = mock.Mock()
            gemini_resp.json.return_value = {
                "usageMetadata": {"promptTokenCount": 2000, "candidatesTokenCount": 300},
                "candidates": [
                    {"content": {"parts": [{"text": '{"issues": [{"time": 1.2, "category": "continuity", "severity": "minor", "description": "Prop moved."}]}'}]}}
                ],
            }
            with mock.patch("reviewer.analyzers.requests.post", return_value=gemini_resp):
                g_out = GeminiClient(api_key="fake-gemini").analyze("sys", "user", images=[str(img_path)])
            self.assertEqual(g_out.input_tokens, 2000)
            self.assertEqual(g_out.output_tokens, 300)
            self.assertGreater(g_out.cost_usd, 0.0)
            self.assertEqual(len(g_out.parsed_json["issues"]), 1)

            openai_resp = mock.Mock()
            openai_resp.raise_for_status = mock.Mock()
            openai_resp.json.return_value = {
                "usage": {"prompt_tokens": 1500, "completion_tokens": 250},
                "choices": [
                    {"message": {"content": '{"issues": [{"time": 2.4, "category": "visual_defects", "severity": "critical", "description": "Distorted hand."}]}'}}
                ],
            }
            with mock.patch("reviewer.analyzers.requests.post", return_value=openai_resp):
                o_out = OpenAIClient(api_key="fake-openai").analyze("sys", "user", images=[str(img_path)])
            self.assertEqual(o_out.input_tokens, 1500)
            self.assertEqual(o_out.output_tokens, 250)
            self.assertGreater(o_out.cost_usd, 0.0)
            self.assertEqual(len(o_out.parsed_json["issues"]), 1)

    def test_max_cost_budget_cap_stops_additional_vlm_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_mp4 = Path(tmp) / "ep02.mp4"
            fake_mp4.write_bytes(b"mock")
            from reviewer.schema import AudioAnalysisResult

            mock_vlm = MockVLMClient()
            pipeline = EpisodeReviewPipeline(
                config=PipelineConfig(provider="auto", max_cost_usd=0.004, parallel_passes=False),
                decomposer=StubDecomposer(),  # type: ignore[arg-type]
                vlm_client=mock_vlm,
                audio_analyzer_fn=lambda **kw: AudioAnalysisResult(has_audio=True, duration=12.5),
            )
            output = pipeline.run(str(fake_mp4))
            # Each mock VLM call costs $0.0025; cap $0.004 allows 2 paid calls then switches remaining passes offline
            self.assertLessEqual(len(mock_vlm.calls), 2)
            self.assertEqual(validate_review_payload(output.result.to_dict()), [])


if __name__ == "__main__":
    unittest.main()
