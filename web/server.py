"""FastAPI backend for the AI Microdrama Episode Reviewer web application.

Endpoints:
- `GET  /`                         -> Responsive 9:16 Episode Inspector UI
- `GET  /static/*`                 -> Static frontend assets (JS, CSS)
- `GET  /api/health`               -> Service & review engine health metadata
- `POST /api/reviews`              -> Upload MP4 and start async review job
- `GET  /api/reviews/{review_id}`  -> Poll review job status, progress & issues
- `GET  /api/reviews/{review_id}/video` -> Stream uploaded MP4 with HTTP Range support
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Iterator, Literal, Optional
import uuid

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from web.adapter import (
    STANDARD_CATEGORIES,
    ReviewEngineAdapter,
    ReviewIssue,
    probe_mp4_duration_sec,
)

try:
    from reviewer.env import load_dotenv_if_present as _load_dotenv_if_present

    _load_dotenv_if_present()
except Exception:
    pass

STATIC_DIR = Path(__file__).resolve().parent / "static"
CHUNK_SIZE = 64 * 1024
DEFAULT_MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MiB
_RANGE_HEADER_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_SAFE_ID_RE = re.compile(r"^[a-f0-9]{16,64}$")

JobStatus = Literal["queued", "processing", "completed", "failed"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReviewSummary(BaseModel):
    """Aggregated issue counts returned with a review job."""

    model_config = ConfigDict(extra="forbid")

    total: int = 0
    critical: int = 0
    minor: int = 0
    by_category: dict[str, int] = Field(default_factory=dict)


class ReviewJobResponse(BaseModel):
    """API response contract for `POST /api/reviews` and `GET /api/reviews/{id}`."""

    model_config = ConfigDict(extra="forbid")

    id: str
    filename: str
    status: JobStatus
    progress: int = Field(..., ge=0, le=100)
    stage: str
    engine: Optional[str] = None
    duration_sec: Optional[float] = None
    cost_usd: Optional[float] = Field(default=None, ge=0.0)
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    telemetry: Optional[dict[str, Any]] = None
    created_at: str
    completed_at: Optional[str] = None
    video_url: str
    issues: list[ReviewIssue] = Field(default_factory=list)
    summary: ReviewSummary = Field(default_factory=ReviewSummary)
    categories: list[str] = Field(default_factory=lambda: list(STANDARD_CATEGORIES))
    error: Optional[str] = None


@dataclass
class _JobRecord:
    id: str
    filename: str
    video_path: Path
    file_size: int
    status: JobStatus = "queued"
    progress: int = 0
    stage: str = "Queued for AI review"
    engine: Optional[str] = None
    duration_sec: Optional[float] = None
    cost_usd: Optional[float] = None
    elapsed_seconds: Optional[float] = None
    telemetry: Optional[dict[str, Any]] = None
    created_at: str = field(default_factory=_utc_now_iso)
    completed_at: Optional[str] = None
    issues: list[ReviewIssue] = field(default_factory=list)
    error: Optional[str] = None


def _build_summary(issues: list[ReviewIssue]) -> ReviewSummary:
    critical = sum(1 for item in issues if item.severity == "critical")
    minor = sum(1 for item in issues if item.severity == "minor")
    by_category: dict[str, int] = {}
    for item in issues:
        by_category[item.category] = by_category.get(item.category, 0) + 1
    return ReviewSummary(
        total=len(issues),
        critical=critical,
        minor=minor,
        by_category=by_category,
    )


class ReviewJobManager:
    """Thread-safe manager for uploaded episode files and background review execution."""

    def __init__(
        self,
        *,
        storage_dir: Path,
        adapter: ReviewEngineAdapter,
        max_workers: int = 4,
    ) -> None:
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.adapter = adapter
        self._max_workers = max_workers
        self._lock = threading.RLock()
        self._jobs: dict[str, _JobRecord] = {}
        self._executor: Optional[ThreadPoolExecutor] = None
        self._load_persisted_jobs()
        self._ensure_executor()

    def _job_meta_path(self, job_id: str) -> Path:
        return self.storage_dir / job_id / "review.json"

    def _persist_record(self, record: _JobRecord) -> None:
        try:
            meta_path = self._job_meta_path(record.id)
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            payload = self._to_response(record).model_dump(mode="json")
            tmp_path = meta_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(meta_path)
        except OSError:
            pass

    def _load_persisted_jobs(self) -> None:
        if not self.storage_dir.is_dir():
            return
        for entry in self.storage_dir.iterdir():
            if not entry.is_dir() or not _SAFE_ID_RE.match(entry.name):
                continue
            video_path = entry / "episode.mp4"
            meta_path = entry / "review.json"
            if not video_path.is_file() or not meta_path.is_file():
                continue
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                parsed = ReviewJobResponse.model_validate(raw)
                if parsed.id != entry.name:
                    continue
                status_val = parsed.status
                stage_val = parsed.stage
                error_val = parsed.error
                if status_val in ("queued", "processing"):
                    status_val = "failed"
                    stage_val = "Review interrupted by server restart"
                    error_val = error_val or "Server restarted before review completed."
                self._jobs[parsed.id] = _JobRecord(
                    id=parsed.id,
                    filename=parsed.filename,
                    video_path=video_path,
                    file_size=video_path.stat().st_size,
                    status=status_val,
                    progress=parsed.progress,
                    stage=stage_val,
                    engine=parsed.engine,
                    duration_sec=parsed.duration_sec,
                    cost_usd=parsed.cost_usd,
                    elapsed_seconds=parsed.elapsed_seconds,
                    telemetry=parsed.telemetry,
                    created_at=parsed.created_at,
                    completed_at=parsed.completed_at,
                    issues=list(parsed.issues),
                    error=error_val,
                )
            except Exception:  # noqa: BLE001
                continue

    def _ensure_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="episode-reviewer",
                )
            return self._executor

    def start(self) -> None:
        self._ensure_executor()

    def create_job(
        self,
        *,
        job_id: str,
        filename: str,
        video_path: Path,
        file_size: int,
        duration_sec: Optional[float],
    ) -> ReviewJobResponse:
        record = _JobRecord(
            id=job_id,
            filename=filename,
            video_path=video_path,
            file_size=file_size,
            duration_sec=duration_sec,
        )
        with self._lock:
            self._jobs[job_id] = record
            self._persist_record(record)
            snapshot = self._to_response(record)

        self._ensure_executor().submit(self._run_job_thread, job_id)
        return snapshot

    def list_jobs(self, *, limit: int = 25) -> list[ReviewJobResponse]:
        with self._lock:
            records = [
                rec
                for rec in self._jobs.values()
                if rec.video_path.is_file()
            ]
            records.sort(key=lambda r: r.created_at, reverse=True)
            return [self._to_response(rec) for rec in records[: max(1, limit)]]

    def get_job(self, job_id: str) -> Optional[ReviewJobResponse]:
        if not _SAFE_ID_RE.match(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            return self._to_response(record)

    def get_video_info(self, job_id: str) -> Optional[tuple[Path, int]]:
        if not _SAFE_ID_RE.match(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            path = record.video_path
        if not path.is_file():
            return None
        return path, path.stat().st_size

    def shutdown(self) -> None:
        with self._lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=False)

    def _run_job_thread(self, job_id: str) -> None:
        asyncio.run(self._execute_review(job_id))

    async def _execute_review(self, job_id: str) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            record.status = "processing"
            record.progress = max(record.progress, 5)
            record.stage = "Starting episode analysis..."
            video_path = record.video_path

        def _on_progress(pct: int, stage_text: str) -> None:
            clamped = max(0, min(99, int(pct)))
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec is not None and rec.status == "processing":
                    rec.progress = max(rec.progress, clamped)
                    rec.stage = stage_text

        try:
            result = await self.adapter.analyze(video_path, on_progress=_on_progress)
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec is not None:
                    rec.status = "completed"
                    rec.progress = 100
                    rec.stage = "Review complete"
                    rec.engine = result.engine
                    rec.duration_sec = result.duration_sec
                    rec.cost_usd = result.cost_usd
                    rec.elapsed_seconds = result.elapsed_seconds
                    rec.telemetry = dict(result.telemetry) if result.telemetry is not None else None
                    rec.issues = list(result.issues)
                    rec.completed_at = _utc_now_iso()
                    rec.error = None
                    self._persist_record(rec)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec is not None:
                    rec.status = "failed"
                    rec.stage = "Review failed"
                    rec.completed_at = _utc_now_iso()
                    rec.error = str(exc) or type(exc).__name__
                    self._persist_record(rec)

    @staticmethod
    def _to_response(record: _JobRecord) -> ReviewJobResponse:
        issues_copy = list(record.issues)
        seen_categories = list(STANDARD_CATEGORIES)
        for item in issues_copy:
            if item.category not in seen_categories:
                seen_categories.append(item.category)

        return ReviewJobResponse(
            id=record.id,
            filename=record.filename,
            status=record.status,
            progress=record.progress,
            stage=record.stage,
            engine=record.engine,
            duration_sec=record.duration_sec,
            cost_usd=record.cost_usd,
            elapsed_seconds=record.elapsed_seconds,
            telemetry=record.telemetry,
            created_at=record.created_at,
            completed_at=record.completed_at,
            video_url=f"/api/reviews/{record.id}/video",
            issues=issues_copy,
            summary=_build_summary(issues_copy),
            categories=seen_categories,
            error=record.error,
        )


def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse an HTTP `Range: bytes=...` header into inclusive `(start, end)` offsets.

    Raises `ValueError` if malformed or unsatisfiable per RFC 9110 Section 14.1.2.
    """
    if file_size <= 0:
        raise ValueError("Cannot satisfy byte range on empty resource")

    match = _RANGE_HEADER_RE.match(range_header.strip())
    if not match:
        raise ValueError(f"Malformed Range header: {range_header!r}")

    start_str, end_str = match.groups()
    if not start_str and not end_str:
        raise ValueError("Empty byte range specification")

    if not start_str:
        # Suffix byte-range-spec: bytes=-N (last N bytes)
        suffix_len = int(end_str)
        if suffix_len <= 0:
            raise ValueError("Suffix length must be positive")
        start = max(0, file_size - suffix_len)
        end = file_size - 1
        return start, end

    start = int(start_str)
    if start >= file_size:
        raise ValueError(f"Range start {start} exceeds resource size {file_size}")

    if not end_str:
        end = file_size - 1
    else:
        end = int(end_str)
        if end < start:
            raise ValueError(f"Range end {end} precedes start {start}")
        end = min(end, file_size - 1)

    return start, end


def _iter_file_range(path: Path, start: int, length: int) -> Iterator[bytes]:
    remaining = length
    with path.open("rb") as fp:
        fp.seek(start)
        while remaining > 0:
            chunk = fp.read(min(CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _is_valid_mp4_upload(filename: str, content_type: Optional[str]) -> bool:
    lower_name = (filename or "").strip().lower()
    lower_ct = (content_type or "").strip().lower()
    if lower_name.endswith(".mp4"):
        return True
    if lower_ct in ("video/mp4", "application/mp4"):
        return True
    return False


def create_app(
    *,
    storage_dir: Optional[Path] = None,
    adapter: Optional[ReviewEngineAdapter] = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create and configure the Episode Inspector FastAPI application."""
    resolved_storage = (
        Path(storage_dir)
        if storage_dir is not None
        else Path(
            os.environ.get(
                "EPISODE_REVIEW_STORAGE_DIR",
                Path(tempfile.gettempdir()) / "episode_inspector_uploads",
            )
        )
    )
    resolved_adapter = adapter if adapter is not None else ReviewEngineAdapter()
    manager = ReviewJobManager(storage_dir=resolved_storage, adapter=resolved_adapter)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        manager.start()
        try:
            yield
        finally:
            manager.shutdown()

    application = FastAPI(
        title="AI Microdrama Episode Reviewer",
        description="Upload, review, and inspect 9:16 vertical microdrama episodes.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.job_manager = manager

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found")
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    @application.get("/api/health")
    async def health_check() -> dict[str, str]:
        try:
            engine_name, _ = resolved_adapter.resolve_backend()
        except Exception:  # noqa: BLE001
            engine_name = "unavailable"
        return {"status": "ok", "engine": engine_name}

    @application.post(
        "/api/reviews",
        response_model=ReviewJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def upload_and_start_review(file: UploadFile = File(...)) -> ReviewJobResponse:
        original_name = Path(file.filename or "episode.mp4").name
        if not _is_valid_mp4_upload(original_name, file.content_type):
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only MP4 video files (.mp4 / video/mp4) are supported.",
            )

        job_id = uuid.uuid4().hex
        job_dir = resolved_storage / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        dest_path = job_dir / "episode.mp4"

        total_bytes = 0
        try:
            with dest_path.open("wb") as out_fp:
                while True:
                    chunk = await file.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_upload_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail=f"Uploaded file exceeds limit of {max_upload_bytes} bytes.",
                        )
                    out_fp.write(chunk)
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        finally:
            await file.close()

        if total_bytes == 0:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded MP4 file is empty.",
            )

        duration_sec = probe_mp4_duration_sec(dest_path)
        return manager.create_job(
            job_id=job_id,
            filename=original_name,
            video_path=dest_path,
            file_size=total_bytes,
            duration_sec=duration_sec,
        )

    @application.get("/api/reviews", response_model=list[ReviewJobResponse])
    async def list_reviews() -> list[ReviewJobResponse]:
        return manager.list_jobs()

    @application.get("/api/reviews/{review_id}", response_model=ReviewJobResponse)
    async def get_review_status(review_id: str) -> ReviewJobResponse:
        job = manager.get_job(review_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Review job {review_id!r} not found.",
            )
        return job

    @application.api_route(
        "/api/reviews/{review_id}/video",
        methods=["GET", "HEAD"],
    )
    async def stream_review_video(review_id: str, request: Request) -> Response:
        video_info = manager.get_video_info(review_id)
        if video_info is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Video for review job {review_id!r} not found.",
            )

        video_path, file_size = video_info
        range_header = request.headers.get("range")
        is_head = request.method.upper() == "HEAD"

        base_headers = {
            "Accept-Ranges": "bytes",
            "Content-Type": "video/mp4",
            "Cache-Control": "private, max-age=3600",
        }

        if not range_header:
            headers = {
                **base_headers,
                "Content-Length": str(file_size),
            }
            if is_head:
                return Response(status_code=status.HTTP_200_OK, headers=headers)
            return StreamingResponse(
                _iter_file_range(video_path, 0, file_size),
                status_code=status.HTTP_200_OK,
                headers=headers,
                media_type="video/mp4",
            )

        try:
            start, end = parse_byte_range(range_header, file_size)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                detail=str(exc),
                headers={"Content-Range": f"bytes */{file_size}"},
            ) from exc

        content_length = end - start + 1
        headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_length),
        }
        if is_head:
            return Response(status_code=status.HTTP_206_PARTIAL_CONTENT, headers=headers)

        return StreamingResponse(
            _iter_file_range(video_path, start, content_length),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            headers=headers,
            media_type="video/mp4",
        )

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    uvicorn.run("web.server:app", host=host, port=port, reload=False)
