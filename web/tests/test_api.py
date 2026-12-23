"""API integration tests for upload, async job lifecycle, schema validation, and byte-range video streaming."""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
import time
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from web.adapter import ProgressCallback, ReviewEngineAdapter
from web.server import ReviewJobResponse, app as default_app, create_app
from web.tests.helpers import build_minimal_mp4_bytes


def _wait_for_terminal_job(
    client: TestClient,
    job_id: str,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last_payload: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/reviews/{job_id}")
        assert resp.status_code == 200
        last_payload = resp.json()
        if last_payload["status"] in ("completed", "failed"):
            return last_payload
        time.sleep(0.015)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_sec}s: {last_payload}")


def test_upload_validation_rejects_invalid_and_empty_files(tmp_path: Path) -> None:
    adapter = ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0)
    app = create_app(storage_dir=tmp_path / "uploads", adapter=adapter, max_upload_bytes=2048)

    with TestClient(app) as client:
        # Non-MP4 extension & MIME type
        bad_type = client.post(
            "/api/reviews",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert bad_type.status_code == 400
        assert "MP4" in bad_type.json()["detail"]

        # Empty 0-byte MP4
        empty_mp4 = client.post(
            "/api/reviews",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert empty_mp4.status_code == 400
        assert "empty" in empty_mp4.json()["detail"].lower()

        # Oversized MP4 (> 2048 bytes)
        huge_payload = build_minimal_mp4_bytes(duration_sec=30.0, mdat_size=4096)
        too_large = client.post(
            "/api/reviews",
            files={"file": ("large.mp4", huge_payload, "video/mp4")},
        )
        assert too_large.status_code == 413


def test_upload_and_completed_job_schema_validation(tmp_path: Path) -> None:
    adapter = ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0)
    app = create_app(storage_dir=tmp_path / "uploads", adapter=adapter)
    mp4_bytes = build_minimal_mp4_bytes(duration_sec=72.0, mdat_size=2048)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        upload_resp = client.post(
            "/api/reviews",
            files={"file": ("episode_01_v2.mp4", mp4_bytes, "video/mp4")},
        )
        assert upload_resp.status_code == 202
        created = ReviewJobResponse.model_validate(upload_resp.json())
        assert created.filename == "episode_01_v2.mp4"
        assert created.video_url == f"/api/reviews/{created.id}/video"

        completed_raw = _wait_for_terminal_job(client, created.id)
        completed = ReviewJobResponse.model_validate(completed_raw)
        assert completed.status == "completed"
        assert completed.progress == 100
        assert completed.completed_at is not None
        assert completed.error is None
        assert completed.duration_sec == 72.0
        assert len(completed.issues) > 0

        critical_count = 0
        minor_count = 0
        for issue in completed.issues:
            assert 0.0 <= issue.timestamp_sec <= 72.0
            assert ":" in issue.timecode
            assert issue.severity in ("critical", "minor")
            assert len(issue.category) > 0
            assert len(issue.description) > 0
            assert "\n" not in issue.description
            if issue.severity == "critical":
                critical_count += 1
            else:
                minor_count += 1

        assert completed.summary.total == len(completed.issues)
        assert completed.summary.critical == critical_count
        assert completed.summary.minor == minor_count


def test_async_job_lifecycle_observes_processing_and_failure_states(tmp_path: Path) -> None:
    started_event = threading.Event()
    release_event = threading.Event()

    class GatedBackend:
        name = "gated-mock"

        async def review(
            self,
            video_path: Path,
            *,
            duration_sec: Optional[float] = None,
            on_progress: Optional[ProgressCallback] = None,
        ) -> dict[str, Any]:
            if on_progress is not None:
                res = on_progress(42, "Inspecting shot-to-shot face consistency...")
                if asyncio.iscoroutine(res):
                    await res
            started_event.set()
            await asyncio.to_thread(release_event.wait, 5.0)
            return {
                "issues": [
                    {
                        "timestamp_sec": 11.2,
                        "category": "Character consistency",
                        "severity": "critical",
                        "description": "Heroine's hair color shifts from auburn to black on cut.",
                    }
                ]
            }

    app = create_app(
        storage_dir=tmp_path / "uploads",
        adapter=ReviewEngineAdapter(backend=GatedBackend()),
    )
    mp4_bytes = build_minimal_mp4_bytes(duration_sec=40.0)

    with TestClient(app) as client:
        resp = client.post(
            "/api/reviews",
            files={"file": ("gated.mp4", mp4_bytes, "video/mp4")},
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]

        assert started_event.wait(timeout=3.0)
        mid_resp = client.get(f"/api/reviews/{job_id}")
        assert mid_resp.status_code == 200
        mid_job = mid_resp.json()
        assert mid_job["status"] == "processing"
        assert mid_job["progress"] == 42
        assert "consistency" in mid_job["stage"].lower()
        assert mid_job["issues"] == []

        release_event.set()
        done_job = _wait_for_terminal_job(client, job_id)
        assert done_job["status"] == "completed"
        assert done_job["progress"] == 100
        assert len(done_job["issues"]) == 1
        assert done_job["issues"][0]["timecode"] == "0:11.2"

    # Also verify failure lifecycle when engine raises an exception
    class FailingBackend:
        name = "failing-mock"

        async def review(
            self,
            video_path: Path,
            *,
            duration_sec: Optional[float] = None,
            on_progress: Optional[ProgressCallback] = None,
        ) -> dict[str, Any]:
            raise RuntimeError("Synthetic VLM upstream timeout")

    fail_app = create_app(
        storage_dir=tmp_path / "fail_uploads",
        adapter=ReviewEngineAdapter(backend=FailingBackend()),
    )
    with TestClient(fail_app) as client:
        resp = client.post(
            "/api/reviews",
            files={"file": ("broken_job.mp4", mp4_bytes, "video/mp4")},
        )
        assert resp.status_code == 202
        failed_job = _wait_for_terminal_job(client, resp.json()["id"])
        assert failed_job["status"] == "failed"
        assert "Synthetic VLM upstream timeout" in (failed_job["error"] or "")
        assert failed_job["completed_at"] is not None


def test_unknown_review_and_video_return_404(tmp_path: Path) -> None:
    app = create_app(
        storage_dir=tmp_path / "uploads",
        adapter=ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0),
    )
    with TestClient(app) as client:
        missing_id = "0" * 32
        assert client.get(f"/api/reviews/{missing_id}").status_code == 404
        assert client.get(f"/api/reviews/{missing_id}/video").status_code == 404
        assert client.get("/api/reviews/not-a-valid-hex-id").status_code == 404


def test_http_byte_range_video_streaming(tmp_path: Path) -> None:
    adapter = ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0)
    app = create_app(storage_dir=tmp_path / "uploads", adapter=adapter)
    mp4_bytes = build_minimal_mp4_bytes(duration_sec=65.0, mdat_size=5000)
    total_size = len(mp4_bytes)

    with TestClient(app) as client:
        upload = client.post(
            "/api/reviews",
            files={"file": ("stream_test.mp4", mp4_bytes, "video/mp4")},
        )
        assert upload.status_code == 202
        job_id = upload.json()["id"]
        video_url = f"/api/reviews/{job_id}/video"

        # 1. Full GET without Range header -> 200 OK
        full_resp = client.get(video_url)
        assert full_resp.status_code == 200
        assert full_resp.headers["accept-ranges"] == "bytes"
        assert full_resp.headers["content-type"].startswith("video/mp4")
        assert int(full_resp.headers["content-length"]) == total_size
        assert full_resp.content == mp4_bytes

        # 2. HEAD request -> 200 OK with empty body and accurate Content-Length
        head_resp = client.head(video_url)
        assert head_resp.status_code == 200
        assert head_resp.headers["accept-ranges"] == "bytes"
        assert int(head_resp.headers["content-length"]) == total_size
        assert head_resp.content == b""

        # 3. Explicit mid-stream Range: bytes=120-899 -> 206 Partial Content
        slice_resp = client.get(video_url, headers={"Range": "bytes=120-899"})
        assert slice_resp.status_code == 206
        assert slice_resp.headers["accept-ranges"] == "bytes"
        assert slice_resp.headers["content-range"] == f"bytes 120-899/{total_size}"
        assert int(slice_resp.headers["content-length"]) == 780
        assert slice_resp.content == mp4_bytes[120:900]

        # 4. Open-ended Range: bytes=4200- -> 206 Partial Content to EOF
        open_resp = client.get(video_url, headers={"Range": "bytes=4200-"})
        assert open_resp.status_code == 206
        assert open_resp.headers["content-range"] == f"bytes 4200-{total_size - 1}/{total_size}"
        assert int(open_resp.headers["content-length"]) == total_size - 4200
        assert open_resp.content == mp4_bytes[4200:]

        # 5. Suffix Range: bytes=-300 -> last 300 bytes
        suffix_resp = client.get(video_url, headers={"Range": "bytes=-300"})
        assert suffix_resp.status_code == 206
        assert (
            suffix_resp.headers["content-range"]
            == f"bytes {total_size - 300}-{total_size - 1}/{total_size}"
        )
        assert int(suffix_resp.headers["content-length"]) == 300
        assert suffix_resp.content == mp4_bytes[-300:]

        # 6. Clamped oversized end offset per RFC 9110: bytes=500-9999999
        clamped_resp = client.get(video_url, headers={"Range": "bytes=500-9999999"})
        assert clamped_resp.status_code == 206
        assert (
            clamped_resp.headers["content-range"]
            == f"bytes 500-{total_size - 1}/{total_size}"
        )
        assert clamped_resp.content == mp4_bytes[500:]

        # 7. Unsatisfiable / malformed Range headers -> 416 Range Not Satisfiable
        for bad_range in (
            f"bytes={total_size}-{total_size + 100}",
            "bytes=900-200",
            "items=0-50",
            "bytes=-0",
            "bytes=-",
        ):
            bad_resp = client.get(video_url, headers={"Range": bad_range})
            assert bad_resp.status_code == 416, f"Expected 416 for {bad_range!r}"
            assert bad_resp.headers["content-range"] == f"bytes */{total_size}"

        _wait_for_terminal_job(client, job_id)


def test_module_level_app_supports_repeated_lifespan_cycles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Use deterministic fixture backend for header-only synthetic MP4 atom bytes
    monkeypatch.setattr(
        default_app.state.job_manager,
        "adapter",
        ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0),
    )
    mp4_bytes = build_minimal_mp4_bytes(duration_sec=45.0, mdat_size=1024)
    for idx in range(2):
        with TestClient(default_app) as client:
            resp = client.post(
                "/api/reviews",
                files={"file": (f"cycle_{idx}.mp4", mp4_bytes, "video/mp4")},
            )
            assert resp.status_code == 202
            done = _wait_for_terminal_job(client, resp.json()["id"])
            assert done["status"] == "completed"


def test_list_reviews_and_persistence_across_restart(tmp_path: Path) -> None:
    storage = tmp_path / "persisted_uploads"
    mp4_bytes = build_minimal_mp4_bytes(duration_sec=50.0, mdat_size=1024)

    app1 = create_app(
        storage_dir=storage,
        adapter=ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0),
    )
    with TestClient(app1) as client1:
        resp = client1.post(
            "/api/reviews",
            files={"file": ("saved_cut.mp4", mp4_bytes, "video/mp4")},
        )
        assert resp.status_code == 202
        job_id = resp.json()["id"]
        done = _wait_for_terminal_job(client1, job_id)
        assert done["status"] == "completed"

        listing = client1.get("/api/reviews")
        assert listing.status_code == 200
        items = listing.json()
        assert len(items) == 1
        assert items[0]["id"] == job_id
        assert items[0]["filename"] == "saved_cut.mp4"

    # Simulate a server restart against the same storage directory
    app2 = create_app(
        storage_dir=storage,
        adapter=ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0),
    )
    with TestClient(app2) as client2:
        listing2 = client2.get("/api/reviews")
        assert listing2.status_code == 200
        items2 = listing2.json()
        assert len(items2) == 1
        assert items2[0]["id"] == job_id
        assert items2[0]["status"] == "completed"
        assert len(items2[0]["issues"]) == len(done["issues"])

        fetched = client2.get(f"/api/reviews/{job_id}")
        assert fetched.status_code == 200
        assert fetched.json()["filename"] == "saved_cut.mp4"
