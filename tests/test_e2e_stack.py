"""Cross-package end-to-end tests exercising reviewer, web, and eval on real MP4 media."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import Any

from fastapi.testclient import TestClient
import jsonschema
from PIL import Image, ImageDraw
import pytest

from eval.report import generate_markdown_scorecard
from eval.runner import discover_reviewer_cli, resolve_callable, run_benchmark
from reviewer.analyzers import VisionLanguageClient, ModelResponse
from reviewer.decompose import find_ffmpeg, find_gstreamer
from reviewer.pipeline import EpisodeReviewPipeline, PipelineConfig, review_episode
from reviewer.schema import REVIEW_JSON_SCHEMA, validate_review_payload
from web.adapter import ReviewEngineAdapter
from web.server import ReviewJobResponse, create_app


def synthesize_real_vertical_mp4(dest_path: Path) -> str:
    """Synthesize a real decodable 9:16 vertical MP4 (video + AAC audio) via FFmpeg or GStreamer.

    Creates a ~6-second vertical (180x320 @ 30fps) episode with multiple visual segments
    and an audio track so real shot decomposition, keyframe extraction, and audio DSP run end-to-end.
    Returns the media tool used ('ffmpeg' or 'gstreamer').
    """
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        # 2s dark blue static wide -> 2s bright red moving testsrc -> 2s dark green static
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x141e30:s=180x320:r=30:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=180x320:r=30:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1e3c28:s=180x320:r=30:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=6.0",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[outv];"
            "[3:a]volume='if(between(t,2.0,4.0),0.6,0.01)':eval=frame[outa]",
            "-map",
            "[outv]",
            "-map",
            "[outa]",
            "-c:v",
            "mpeg4",
            "-q:v",
            "5",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(dest_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and dest_path.is_file() and dest_path.stat().st_size > 0:
            return "ffmpeg"

    gst = find_gstreamer()
    if gst:
        # Render 150 real 9:16 vertical JPEG frames (5.0s @ 30fps) with 3 distinct shots
        # (S1: 0-2.0s dark static wide; S2: 2.0-3.5s warm character portrait; S3: 3.5-5.0s teal reverse shot)
        # and mux with a real 16kHz AAC audio stream into a standard ISO-BMFF MP4 container.
        frames_dir = dest_path.parent / "_synth_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(150):
            if idx < 60:
                img = Image.new("RGB", (180, 320), (18, 26, 44))
                draw = ImageDraw.Draw(img)
                draw.rectangle([20, 220, 160, 290], fill=(35, 50, 75))
            elif idx < 105:
                img = Image.new("RGB", (180, 320), (130, 75, 45))
                draw = ImageDraw.Draw(img)
                # Moving portrait silhouette + skin-tone face oval
                offset = (idx - 60) % 12
                draw.ellipse([55 + offset, 55, 125 + offset, 135], fill=(220, 168, 132))
                draw.rectangle([42 + offset, 136, 138 + offset, 265], fill=(40, 80, 170))
            else:
                img = Image.new("RGB", (180, 320), (22, 90, 78))
                draw = ImageDraw.Draw(img)
                draw.ellipse([50, 60, 120, 140], fill=(215, 162, 126))
                draw.rectangle([38, 142, 134, 265], fill=(175, 45, 55))
            img.save(frames_dir / f"f_{idx:04d}.jpg", quality=92)

        cmd = [
            gst,
            "-q",
            "multifilesrc",
            f"location={frames_dir}/f_%04d.jpg",
            "index=0",
            "caps=image/jpeg,framerate=30/1",
            "!",
            "jpegdec",
            "!",
            "videoconvert",
            "!",
            "video/x-raw,width=180,height=320,framerate=30/1",
            "!",
            "avenc_mpeg4",
            "!",
            "mux.",
            "audiotestsrc",
            "num-buffers=235",
            "freq=440",
            "volume=0.3",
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
            f"location={dest_path}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and dest_path.is_file() and dest_path.stat().st_size > 0:
            return "gstreamer"

        # Minimal single-source GStreamer fallback
        fallback_cmd = [
            gst,
            "-q",
            "videotestsrc",
            "num-buffers=150",
            "pattern=smpte",
            "!",
            "video/x-raw,width=180,height=320,framerate=30/1",
            "!",
            "avenc_mpeg4",
            "!",
            "mux.",
            "audiotestsrc",
            "num-buffers=215",
            "freq=440",
            "volume=0.35",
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
            f"location={dest_path}",
        ]
        proc2 = subprocess.run(fallback_cmd, capture_output=True, text=True, check=False)
        if proc2.returncode == 0 and dest_path.is_file() and dest_path.stat().st_size > 0:
            return "gstreamer"

    pytest.skip("Neither FFmpeg nor GStreamer (gst-launch-1.0) could encode a test MP4")
    return "skipped"


@pytest.fixture(scope="module")
def real_episode_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    media_dir = tmp_path_factory.mktemp("e2e_media")
    mp4_path = media_dir / "vertical_episode_v1.mp4"
    synthesize_real_vertical_mp4(mp4_path)
    return mp4_path


def test_real_mp4_pipeline_decomposition_and_schema(
    real_episode_mp4: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify EpisodeReviewPipeline & review_episode decode a real MP4 and validate against schema."""
    monkeypatch.setenv("REVIEW_PROVIDER", "offline")

    pipeline = EpisodeReviewPipeline()
    assert pipeline.config.provider == "offline"

    output = pipeline.run(str(real_episode_mp4))
    assert any(b in output.decomposition.backend for b in ("ffmpeg", "gstreamer", "opencv"))
    assert output.decomposition.metadata.duration >= 4.0
    assert output.decomposition.metadata.is_vertical is True
    assert len(output.decomposition.shots) >= 2
    assert len(output.decomposition.shot_pair_grids) >= 1
    assert output.audio.has_audio is True

    payload = output.result.to_dict()
    assert validate_review_payload(payload) == []
    jsonschema.validate(instance=payload, schema=REVIEW_JSON_SCHEMA)
    assert payload["cost_usd"] == 0.0
    assert payload["elapsed_seconds"] >= 0.0

    convenience = review_episode(str(real_episode_mp4), config=PipelineConfig(provider="offline"))
    assert validate_review_payload(convenience.to_dict()) == []
    assert convenience.duration == pytest.approx(output.result.duration, abs=0.2)


def test_web_adapter_resolves_pipeline_and_cli_with_telemetry_passthrough(
    real_episode_mp4: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify web/adapter.py resolves EpisodeReviewPipeline, review_episode, and CLI with telemetry."""
    monkeypatch.setenv("REVIEW_PROVIDER", "offline")

    # 1. Default mode='auto' resolves reviewer.pipeline (EpisodeReviewPipeline)
    auto_adapter = ReviewEngineAdapter(mode="auto")
    engine_name, _ = auto_adapter.resolve_backend()
    assert engine_name == "reviewer.pipeline"

    auto_res = asyncio.run(auto_adapter.analyze(real_episode_mp4))
    assert auto_res.engine == "reviewer.pipeline"
    assert auto_res.duration_sec >= 4.0
    assert auto_res.cost_usd == 0.0
    assert auto_res.elapsed_seconds is not None and auto_res.elapsed_seconds >= 0.0
    assert auto_res.telemetry is not None
    assert auto_res.telemetry["provider"] == "offline"
    assert isinstance(auto_res.telemetry["passes"], list)
    assert len(auto_res.telemetry["passes"]) >= 5

    # 2. mode='cli' resolves reviewer.cli.review_episode in-process and preserves cost/latency
    cli_adapter = ReviewEngineAdapter(mode="cli")
    cli_res = asyncio.run(cli_adapter.analyze(real_episode_mp4))
    assert cli_res.engine == "reviewer.cli"
    assert cli_res.duration_sec >= 4.0
    assert cli_res.cost_usd == 0.0
    assert cli_res.elapsed_seconds is not None and cli_res.elapsed_seconds >= 0.0

    # 3. Verify non-zero paid VLM cost & latency telemetry passthrough via EpisodeReviewPipeline class
    class PaidMockVLM(VisionLanguageClient):
        provider_name = "mock-vlm"
        model_name = "gemini-2.5-flash"
        supports_audio = True
        is_offline = False

        def analyze(
            self,
            system_prompt: str,
            user_prompt: str,
            images: list[str] | None = None,
            audio_path: str | None = None,
        ) -> ModelResponse:
            return ModelResponse(
                text='{"issues": [{"time": 2.8, "category": "continuity", "severity": "critical", "confidence": 0.92, "description": "Lighting jumps sharply from dark interior to bright exterior across the cut."}]}',
                parsed_json={
                    "issues": [
                        {
                            "time": 2.8,
                            "category": "continuity",
                            "severity": "critical",
                            "confidence": 0.92,
                            "description": "Lighting jumps sharply from dark interior to bright exterior across the cut.",
                        }
                    ]
                },
                input_tokens=1800,
                output_tokens=120,
                cost_usd=0.00125,
                elapsed_seconds=0.15,
                model=self.model_name,
            )

    paid_mod = types.ModuleType("paid_pipeline_mod")
    paid_mod.__spec__ = types.SimpleNamespace(name="paid_pipeline_mod")  # type: ignore[attr-defined]

    class CustomEpisodeReviewPipeline:
        def run(self, video_path: str) -> Any:
            pipe = EpisodeReviewPipeline(
                config=PipelineConfig(provider="offline", parallel_passes=False),
                vlm_client=PaidMockVLM(),
            )
            return pipe.run(video_path)

    paid_mod.EpisodeReviewPipeline = CustomEpisodeReviewPipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paid_pipeline_mod", paid_mod)

    paid_adapter = ReviewEngineAdapter(mode="pipeline", pipeline_module="paid_pipeline_mod")
    paid_res = asyncio.run(paid_adapter.analyze(real_episode_mp4))
    assert paid_res.engine == "paid_pipeline_mod"
    assert paid_res.cost_usd is not None and paid_res.cost_usd > 0.0
    assert paid_res.elapsed_seconds is not None and paid_res.elapsed_seconds > 0.0
    assert paid_res.telemetry is not None
    assert paid_res.telemetry["provider"] == "mock-vlm"
    assert any("Lighting jumps sharply" in issue.description for issue in paid_res.issues)


def test_fastapi_web_upload_real_mp4_review_and_range_streaming(
    real_episode_mp4: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the full FastAPI HTTP lifecycle on a real encoded MP4 without mock backends."""
    monkeypatch.setenv("REVIEW_PROVIDER", "offline")
    monkeypatch.setenv("REVIEW_ENGINE_MODE", "auto")

    app = create_app(storage_dir=tmp_path / "web_uploads")
    mp4_bytes = real_episode_mp4.read_bytes()

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "engine": "reviewer.pipeline"}

        upload = client.post(
            "/api/reviews",
            files={"file": ("real_cut_v1.mp4", mp4_bytes, "video/mp4")},
        )
        assert upload.status_code == 202
        job_id = upload.json()["id"]

        deadline = time.monotonic() + 25.0
        final_payload: dict[str, Any] = {}
        while time.monotonic() < deadline:
            poll = client.get(f"/api/reviews/{job_id}")
            assert poll.status_code == 200
            final_payload = poll.json()
            if final_payload["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert final_payload.get("status") == "completed", f"Review job failed: {final_payload}"
        validated = ReviewJobResponse.model_validate(final_payload)
        assert validated.engine == "reviewer.pipeline"
        assert validated.duration_sec is not None and validated.duration_sec >= 4.0
        assert validated.cost_usd == 0.0
        assert validated.elapsed_seconds is not None and validated.elapsed_seconds >= 0.0
        assert validated.telemetry is not None
        assert validated.telemetry["provider"] == "offline"

        # Stream initial MP4 header via HTTP Range request
        range_resp = client.get(
            validated.video_url,
            headers={"Range": "bytes=0-63"},
        )
        assert range_resp.status_code == 206
        assert range_resp.content == mp4_bytes[:64]
        assert b"ftyp" in range_resp.content


def test_eval_runner_wires_with_reviewer_pipeline_and_web_adapter_on_real_mp4(
    real_episode_mp4: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify eval/runner.py executes reviewer.pipeline & web.adapter on real MP4 cuts."""
    monkeypatch.setenv("REVIEW_PROVIDER", "offline")

    # Build a mini 1-episode dataset pointing to our real encoded MP4 cut
    dataset_root = tmp_path / "mini_examples"
    ep_dir = dataset_root / "Synthetic Drama" / "Episode 01"
    ep_dir.mkdir(parents=True)
    (ep_dir / "v1.mp4").write_bytes(real_episode_mp4.read_bytes())
    notes_payload = {
        "series": "Synthetic Drama",
        "episode": "Episode 01",
        "versions": [
            {
                "version": 1,
                "video": "v1.mp4",
                "notes": [
                    {
                        "time": 0.5,
                        "timecode": "0:00.5",
                        "text": "Opening static shot has no dialogue hook in the first 3 seconds",
                    },
                    {
                        "time": 3.2,
                        "timecode": "0:03.2",
                        "text": "Abrupt audio loudness jump at scene transition",
                    },
                ],
            }
        ],
    }
    (ep_dir / "notes.json").write_text(json.dumps(notes_payload, indent=2), encoding="utf-8")

    # 1. Auto-discovery finds reviewer.cli.review_episode
    cli_fn, cli_cmd = discover_reviewer_cli()
    assert cli_fn is not None
    assert cli_cmd is None

    # 2. Run benchmark via dotted class path `reviewer.pipeline:EpisodeReviewPipeline`
    pipeline_fn = resolve_callable("reviewer.pipeline:EpisodeReviewPipeline")
    bench_result = run_benchmark(
        examples_dir=dataset_root,
        reviewer_callable=pipeline_fn,
    )
    assert len(bench_result.cut_results) == 1
    assert bench_result.overall_metrics.mean_cost_usd == pytest.approx(0.0)
    assert bench_result.overall_metrics.mean_duration_seconds is not None
    assert bench_result.overall_metrics.mean_duration_seconds > 0.0

    md_report = generate_markdown_scorecard(bench_result, title="E2E Real MP4 Benchmark")
    assert "# E2E Real MP4 Benchmark" in md_report
    assert "Synthetic Drama" in md_report

    # 3. Also verify `web.adapter:ReviewEngineAdapter` works as an eval callable
    adapter_fn = resolve_callable("web.adapter:ReviewEngineAdapter")
    adapter_bench = run_benchmark(
        examples_dir=dataset_root,
        reviewer_callable=adapter_fn,
    )
    assert len(adapter_bench.cut_results) == 1
    assert adapter_bench.overall_metrics.mean_cost_usd == pytest.approx(0.0)

    # 4. Verify scripts/run_benchmark_report.py CLI end-to-end on real MP4 dataset
    from scripts.run_benchmark_report import main as benchmark_report_main

    out_json = tmp_path / "bench_out.json"
    out_md = tmp_path / "bench_out.md"
    rc = benchmark_report_main(
        [
            "--examples-dir",
            str(dataset_root),
            "--provider",
            "offline",
            "--sample-fps",
            "2.0",
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()
    report_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert report_data["cuts_processed"] == 1
    assert report_data["decomposition_per_cut"][0]["shots_detected"] >= 2

