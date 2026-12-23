"""End-to-end multi-pass episode review pipeline orchestrator with cost/latency telemetry."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from reviewer.analyzers import (
    AudioDeliveryAnalyzer,
    CharacterConsistencyAnalyzer,
    CharacterTimelineProAnalyzer,
    ContinuityAnalyzer,
    CriticDeduplicator,
    DedicatedAudioVoiceAnalyzer,
    GlobalEpisodeVideoAnalyzer,
    MicrodramaDirectorAnalyzer,
    NaiveWholeVideoAnalyzer,
    StoryPacingAnalyzer,
    UnifiedProStrategistChunkAnalyzer,
    VideoChunkAuditAnalyzer,
    VisionLanguageClient,
    VisualDefectsAnalyzer,
    create_vlm_client,
)
from reviewer.audio import Transcriber, analyze_audio
from reviewer.decompose import VideoDecomposer
from reviewer.env import load_dotenv_if_present
from reviewer.schema import (
    AudioAnalysisResult,
    CandidateIssue,
    DecompositionResult,
    IssueCategory,
    IssueSeverity,
    PassTelemetry,
    PipelineTelemetry,
    ReviewResult,
    validate_review_payload,
)
from reviewer.video_prep import PreparedVideoAssets, prepare_hud_video_assets

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration options for an episode review run."""

    provider: str = "auto"  # auto | gemini | openai | offline
    model: str | None = None
    visual_model: str | None = None  # optional stronger model for Pro visual/story/character/critic passes
    review_mode: str = "hybrid"  # hybrid (native video+audio + face sheets) | stills | naive
    asr_provider: str = "auto"  # auto | openai | faster-whisper | gemini | none
    work_dir: str | None = None
    keep_artifacts: bool = False
    parallel_passes: bool = True
    sample_fps: float = 2.0
    keyframe_max_height: int = 960
    chunk_duration: float = 24.0
    chunk_overlap: float = 3.0
    chunk_video_fps: float = 2.0
    global_video_fps: float = 1.0
    min_confidence: float = 0.55
    max_issues_per_shot: int = 2
    max_cost_usd: float | None = None
    enable_llm_critic: bool = True

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Build a PipelineConfig seeded from .env / environment variables when set."""
        load_dotenv_if_present()
        provider = (
            os.environ.get("REVIEW_PROVIDER")
            or os.environ.get("REVIEWER_PROVIDER")
            or "auto"
        ).strip()
        model = (
            os.environ.get("REVIEW_MODEL")
            or os.environ.get("REVIEWER_MODEL")
            or None
        )
        if model is not None:
            model = model.strip() or None
        visual_model = (os.environ.get("REVIEW_VISUAL_MODEL") or "").strip() or None
        review_mode = (
            os.environ.get("REVIEW_MODE")
            or "hybrid"
        ).strip().lower()
        if review_mode not in {"hybrid", "stills", "naive"}:
            review_mode = "hybrid"
        asr_provider = (
            os.environ.get("REVIEW_ASR_PROVIDER")
            or os.environ.get("REVIEWER_ASR_PROVIDER")
            or "auto"
        ).strip()

        min_confidence = 0.55
        raw_conf = os.environ.get("REVIEW_MIN_CONFIDENCE")
        if raw_conf:
            try:
                min_confidence = max(0.0, min(1.0, float(raw_conf)))
            except ValueError:
                pass

        max_cost_usd: float | None = None
        raw_cost = os.environ.get("REVIEW_MAX_COST_USD")
        if raw_cost:
            try:
                parsed_cost = float(raw_cost)
                if parsed_cost >= 0.0:
                    max_cost_usd = parsed_cost
            except ValueError:
                pass

        return cls(
            provider=provider,
            model=model,
            visual_model=visual_model,
            review_mode=review_mode,
            asr_provider=asr_provider,
            min_confidence=min_confidence,
            max_cost_usd=max_cost_usd,
        )


@dataclass
class PipelineOutput:
    """Full pipeline run result including schema-compliant ReviewResult and telemetry."""

    result: ReviewResult
    telemetry: PipelineTelemetry
    decomposition: DecompositionResult
    audio: AudioAnalysisResult

    def to_dict(self) -> dict:
        payload = dict(self.result.to_dict())
        payload["telemetry"] = self.telemetry.to_dict()
        return payload

    def diagnostics_dict(self) -> dict:
        return {
            "result": self.result.to_dict(),
            "telemetry": self.telemetry.to_dict(),
            "decomposition": self.decomposition.to_dict(),
            "audio": self.audio.to_dict(),
        }


class EpisodeReviewPipeline:
    """Coordinates video decomposition, audio analysis, 5 multimodal passes, and critic deduplication."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        decomposer: VideoDecomposer | None = None,
        vlm_client: VisionLanguageClient | None = None,
        transcriber: Transcriber | None = None,
        audio_analyzer_fn: Callable[..., AudioAnalysisResult] | None = None,
    ) -> None:
        self.config = config or PipelineConfig.from_env()
        self.decomposer = decomposer or VideoDecomposer(
            sample_fps=self.config.sample_fps,
            keyframe_max_height=self.config.keyframe_max_height,
        )
        self.vlm_client = vlm_client or create_vlm_client(
            provider=self.config.provider,
            model=self.config.model,
        )
        self.transcriber = transcriber
        self.audio_analyzer_fn = audio_analyzer_fn or analyze_audio

    def run(
        self,
        video_path: str,
        on_progress: Callable[[int, str], None] | None = None,
    ) -> PipelineOutput:
        """Execute full episode review on a single MP4 file."""
        video_file = Path(video_path)
        if not video_file.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        def _emit(pct: int, stage: str) -> None:
            if on_progress is None:
                return
            try:
                on_progress(max(0, min(99, int(pct))), stage)
            except Exception:  # noqa: BLE001
                pass

        t_start = time.monotonic()
        owns_work_dir = self.config.work_dir is None
        work_dir = (
            tempfile.mkdtemp(prefix="reviewer_")
            if owns_work_dir
            else str(Path(self.config.work_dir))  # type: ignore[arg-type]
        )
        Path(work_dir).mkdir(parents=True, exist_ok=True)

        try:
            # Fast path for naive single-pass whole-video baseline (for A/B benchmarking)
            if self.config.review_mode == "naive" and self.vlm_client.supports_video and not self.vlm_client.is_offline:
                from reviewer.decompose import probe_video

                _emit(15, "Inspecting video metadata...")
                meta = probe_video(str(video_file))
                _emit(30, "Preparing episode video for review...")
                prepared = prepare_hud_video_assets(
                    str(video_file),
                    work_dir,
                    shots=[],
                    duration=meta.duration,
                    has_audio=meta.has_audio,
                    target_height=720,
                    encode_fps=2.0,
                    chunk_duration=max(300.0, meta.duration + 10.0),
                )
                naive_path = prepared.full_hud_path or str(video_file)
                _emit(55, "Reviewing episode visuals, audio & story...")
                naive_issues, naive_tel = NaiveWholeVideoAnalyzer().run(
                    naive_path,
                    meta.duration,
                    self.vlm_client,
                    video_fps=1.0,
                )
                _emit(95, "Finalizing review notes...")
                total_elapsed = round(time.monotonic() - t_start, 3)
                total_cost = round(naive_tel.cost_usd, 6)
                result = ReviewResult(
                    duration=round(meta.duration, 2),
                    cost_usd=total_cost,
                    elapsed_seconds=total_elapsed,
                    issues=naive_issues,
                )
                telemetry = PipelineTelemetry(
                    total_elapsed_seconds=total_elapsed,
                    total_cost_usd=total_cost,
                    decomposition_seconds=0.0,
                    audio_seconds=0.0,
                    passes=[naive_tel],
                    candidates_before_critic=len(naive_issues),
                    issues_after_critic=len(naive_issues),
                    provider=self.vlm_client.provider_name,
                    model=self.vlm_client.model_name,
                )
                empty_decomp = DecompositionResult(
                    metadata=meta,
                    shots=[],
                    shot_pair_grids=[],
                    grouped_pair_sheet_paths=[],
                    contact_sheet_paths=[],
                    character_clusters=[],
                    work_dir=work_dir,
                    backend="probe_only",
                )
                empty_audio = AudioAnalysisResult(has_audio=meta.has_audio, duration=meta.duration)
                return PipelineOutput(
                    result=result,
                    telemetry=telemetry,
                    decomposition=empty_decomp,
                    audio=empty_audio,
                )

            # Stage 1: Video decomposition
            _emit(8, "Detecting scene cuts and shot boundaries...")
            t_dec = time.monotonic()
            logger.info("Decomposing video: %s", video_file)
            use_fast_hybrid_decomp = (
                self.config.review_mode == "hybrid"
                and self.vlm_client.supports_video
                and not self.vlm_client.is_offline
            )
            try:
                decomp = self.decomposer.decompose(
                    str(video_file),
                    work_dir,
                    build_grids=not use_fast_hybrid_decomp,
                )
            except TypeError:
                decomp = self.decomposer.decompose(str(video_file), work_dir)
            dec_elapsed = round(time.monotonic() - t_dec, 3)
            logger.info(
                "Decomposition complete (%s): %d shots, %d pair grids, %d char clusters in %.2fs",
                decomp.backend,
                len(decomp.shots),
                len(decomp.shot_pair_grids),
                len(decomp.character_clusters),
                dec_elapsed,
            )

            # Stage 2: Audio extraction, DSP metrics & ASR transcript
            _emit(18, f"Found {len(decomp.shots)} shots — analyzing audio and dialogue...")
            t_aud = time.monotonic()
            asr_provider = "none" if self.vlm_client.is_offline and self.config.asr_provider == "auto" else self.config.asr_provider
            audio_res = self.audio_analyzer_fn(
                video_path=str(video_file),
                work_dir=work_dir,
                shots=decomp.shots,
                asr_provider=asr_provider,
                transcriber=self.transcriber,
                duration_fallback=decomp.metadata.duration,
            )
            aud_elapsed = round(time.monotonic() - t_aud, 3)
            logger.info(
                "Audio analysis complete: has_audio=%s, integrated_lufs=%s, anomalies=%d, transcript_segs=%d in %.2fs",
                audio_res.has_audio,
                audio_res.integrated_lufs,
                len(audio_res.anomalies),
                len(audio_res.transcript),
                aud_elapsed,
            )

            # Optional naive single-pass whole-video baseline (for A/B benchmarking)
            if self.config.review_mode == "naive" and self.vlm_client.supports_video and not self.vlm_client.is_offline:
                prepared = prepare_hud_video_assets(
                    str(video_file),
                    work_dir,
                    shots=[],
                    duration=decomp.metadata.duration,
                    has_audio=decomp.metadata.has_audio,
                    target_height=720,
                    encode_fps=2.0,
                    chunk_duration=max(300.0, decomp.metadata.duration + 10.0),
                )
                naive_path = prepared.full_hud_path or str(video_file)
                naive_issues, naive_tel = NaiveWholeVideoAnalyzer().run(
                    naive_path,
                    decomp.metadata.duration,
                    self.vlm_client,
                    video_fps=1.0,
                )
                total_elapsed = round(time.monotonic() - t_start, 3)
                total_cost = round(naive_tel.cost_usd, 6)
                result = ReviewResult(
                    duration=round(decomp.metadata.duration, 2),
                    cost_usd=total_cost,
                    elapsed_seconds=total_elapsed,
                    issues=naive_issues,
                )
                telemetry = PipelineTelemetry(
                    total_elapsed_seconds=total_elapsed,
                    total_cost_usd=total_cost,
                    decomposition_seconds=dec_elapsed,
                    audio_seconds=aud_elapsed,
                    passes=[naive_tel],
                    candidates_before_critic=len(naive_issues),
                    issues_after_critic=len(naive_issues),
                    provider=self.vlm_client.provider_name,
                    model=self.vlm_client.model_name,
                )
                return PipelineOutput(
                    result=result,
                    telemetry=telemetry,
                    decomposition=decomp,
                    audio=audio_res,
                )

            all_candidates: list[CandidateIssue] = []
            pass_telemetries: list[PassTelemetry] = []
            running_cost = float(audio_res.asr_cost_usd)
            prepared_assets: PreparedVideoAssets | None = None

            use_native_video = (
                self.config.review_mode == "hybrid"
                and self.vlm_client.supports_video
                and not self.vlm_client.is_offline
            )
            if use_native_video:
                _emit(28, "Preparing episode clips for frame-accurate review...")
                prepared_assets = prepare_hud_video_assets(
                    str(video_file),
                    work_dir,
                    shots=decomp.shots,
                    duration=decomp.metadata.duration,
                    has_audio=decomp.metadata.has_audio,
                    target_height=854,
                    encode_fps=4.0,
                    chunk_duration=self.config.chunk_duration,
                    chunk_overlap=self.config.chunk_overlap,
                )
                if not prepared_assets.full_hud_path:
                    use_native_video = False
                else:
                    _emit(36, f"Prepared {len(prepared_assets.chunks)} clips — starting review checks...")
            else:
                _emit(36, "Clips ready — starting review checks...")

            if use_native_video and prepared_assets is not None:
                # Stage 3 (Orthogonal 4-Specialist Pro+Flash Architecture — v7):
                #   Specialist 1: Dedicated Raw-WAV Audio & Voice Director (Flash on uncompressed 16kHz WAV)
                #   Specialist 2: Chronological High-Res Character Portrait Timeline Inspector (Pro on face sheets)
                #   Specialist 3: Visual Craft, Character & Continuity HUD Chunks (Pro @ 2fps, thinkingBudget=512)
                #   Specialist 4: Microdrama Story, Framing, Pacing & Acting HUD Chunks (Pro @ 1.5fps, thinkingBudget=512)
                #   Specialist 5: Global Episode Watch (Flash @ 1fps full HUD + character strips for hook/ending/arc)
                for anom in audio_res.anomalies:
                    if anom.kind == "missing_audio":
                        all_candidates.append(
                            CandidateIssue(
                                time=anom.time,
                                category=IssueCategory.AUDIO.value,
                                severity=IssueSeverity.CRITICAL.value,
                                description=anom.description,
                                confidence=0.95,
                                source_pass="deterministic_audio",
                                shot_id=anom.shot_id,
                                snap_mode="exact",
                            )
                        )

                audio_voice_specialist = DedicatedAudioVoiceAnalyzer()
                visual_craft_specialist = VideoChunkAuditAnalyzer()
                story_director_specialist = MicrodramaDirectorAnalyzer()
                global_analyzer = GlobalEpisodeVideoAnalyzer()
                shot_by_id = {s.shot_id: s for s in decomp.shots}

                pro_client = self.vlm_client
                if (
                    self.config.visual_model
                    and self.vlm_client.provider_name == "gemini"
                    and self.config.visual_model != self.vlm_client.model_name
                ):
                    pro_client = create_vlm_client(provider="gemini", model=self.config.visual_model)

                tasks: list[tuple[str, Callable[[], tuple[list[CandidateIssue], PassTelemetry]]]] = []
                # Specialist 1: Dedicated Raw-WAV Audio & Voice Director (Flash)
                tasks.append(
                    (
                        audio_voice_specialist.name,
                        lambda: audio_voice_specialist.run(
                            decomp,
                            audio_res,
                            self.vlm_client,
                            work_dir=work_dir,
                        ),
                    )
                )
                # Specialists 2 & 3: Separate Orthogonal Pro Visual Craft & Pro Microdrama Story Director per ~24s chunk
                for ch in prepared_assets.chunks:
                    ch_shots = [shot_by_id[sid] for sid in ch.shot_ids if sid in shot_by_id] or decomp.shots
                    tasks.append(
                        (
                            f"visual_craft_chunk_{ch.chunk_index:02d}",
                            lambda ch=ch, ch_shots=ch_shots: visual_craft_specialist.run_chunk(
                                chunk_path=ch.path,
                                chunk_index=ch.chunk_index,
                                start_time=ch.start_time,
                                end_time=ch.end_time,
                                chunk_shots=ch_shots,
                                audio=audio_res,
                                decomp=decomp,
                                client=pro_client,
                                video_fps=self.config.chunk_video_fps,
                            ),
                        )
                    )
                    tasks.append(
                        (
                            f"microdrama_director_{ch.chunk_index:02d}",
                            lambda ch=ch, ch_shots=ch_shots: story_director_specialist.run_chunk(
                                chunk_path=ch.path,
                                chunk_index=ch.chunk_index,
                                start_time=ch.start_time,
                                end_time=ch.end_time,
                                chunk_shots=ch_shots,
                                audio=audio_res,
                                decomp=decomp,
                                client=pro_client,
                                video_fps=min(1.5, self.config.chunk_video_fps),
                            ),
                        )
                    )
                # Specialist 5: Global Episode Watch @ 1.0fps (Flash)
                if prepared_assets.full_hud_path:
                    full_p = prepared_assets.full_hud_path
                    tasks.append(
                        (
                            global_analyzer.name,
                            lambda full_p=full_p: global_analyzer.run(
                                full_video_path=full_p,
                                decomp=decomp,
                                audio=audio_res,
                                client=self.vlm_client,
                                video_fps=self.config.global_video_fps,
                            ),
                        )
                    )

                total_tasks = max(1, len(tasks))
                completed_tasks = 0
                _emit(39, f"Reviewing visuals, audio & story (0 of {total_tasks} checks done)...")
                run_parallel = self.config.parallel_passes and (
                    self.config.max_cost_usd is None or self.config.max_cost_usd >= 0.05
                )
                if run_parallel and len(tasks) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
                        fmap = {pool.submit(fn): name for name, fn in tasks}
                        ordered: dict[str, tuple[list[CandidateIssue], PassTelemetry]] = {}
                        for fut in as_completed(fmap):
                            tname = fmap[fut]
                            ordered[tname] = fut.result()
                            completed_tasks += 1
                            pct = 39 + int(round((completed_tasks / total_tasks) * 47))
                            _emit(
                                min(86, pct),
                                f"Reviewing visuals, audio & story ({completed_tasks} of {total_tasks} checks done)...",
                            )
                    for name, _ in tasks:
                        cands, p_tel = ordered[name]
                        all_candidates.extend(cands)
                        pass_telemetries.append(p_tel)
                        running_cost += p_tel.cost_usd
                else:
                    for name, fn in tasks:
                        if self.config.max_cost_usd is not None and running_cost >= self.config.max_cost_usd:
                            logger.warning(
                                "Cost cap ($%.4f) reached; skipping pass '%s'.",
                                self.config.max_cost_usd,
                                name,
                            )
                            completed_tasks += 1
                            continue
                        cands, p_tel = fn()
                        all_candidates.extend(cands)
                        pass_telemetries.append(p_tel)
                        running_cost += p_tel.cost_usd
                        completed_tasks += 1
                        pct = 39 + int(round((completed_tasks / total_tasks) * 47))
                        _emit(
                            min(86, pct),
                            f"Reviewing visuals, audio & story ({completed_tasks} of {total_tasks} checks done)...",
                        )
            else:
                # Stage 3 (Still-Image + Audio Fallback / Offline / Mock Mode)
                analyzers = [
                    CharacterConsistencyAnalyzer(),
                    ContinuityAnalyzer(),
                    VisualDefectsAnalyzer(),
                    AudioDeliveryAnalyzer(),
                    StoryPacingAnalyzer(),
                ]
                total_analyzers = len(analyzers)
                done_analyzers = 0
                _emit(39, f"Reviewing visuals, audio & story (0 of {total_analyzers} checks done)...")

                run_parallel = self.config.parallel_passes and (
                    self.config.max_cost_usd is None or self.config.max_cost_usd >= 0.05
                ) and not self.vlm_client.is_offline
                if run_parallel:
                    with ThreadPoolExecutor(max_workers=len(analyzers)) as pool:
                        future_map = {
                            pool.submit(analyzer.run, decomp, audio_res, self.vlm_client): analyzer.name
                            for analyzer in analyzers
                        }
                        ordered_results: dict[str, tuple[list[CandidateIssue], PassTelemetry]] = {}
                        for fut in as_completed(future_map):
                            name = future_map[fut]
                            ordered_results[name] = fut.result()
                            done_analyzers += 1
                            pct = 39 + int(round((done_analyzers / total_analyzers) * 47))
                            _emit(
                                min(86, pct),
                                f"Reviewing visuals, audio & story ({done_analyzers} of {total_analyzers} checks done)...",
                            )
                    for analyzer in analyzers:
                        cands, p_tel = ordered_results[analyzer.name]
                        all_candidates.extend(cands)
                        pass_telemetries.append(p_tel)
                        running_cost += p_tel.cost_usd
                else:
                    for analyzer in analyzers:
                        if self.config.max_cost_usd is not None and running_cost >= self.config.max_cost_usd:
                            logger.warning(
                                "Cost cap ($%.4f) reached; running pass '%s' in offline mode.",
                                self.config.max_cost_usd,
                                analyzer.name,
                            )
                            from reviewer.analyzers import OfflineHeuristicClient

                            cands, p_tel = analyzer.run(decomp, audio_res, OfflineHeuristicClient())
                        else:
                            cands, p_tel = analyzer.run(decomp, audio_res, self.vlm_client)
                        all_candidates.extend(cands)
                        pass_telemetries.append(p_tel)
                        running_cost += p_tel.cost_usd
                        done_analyzers += 1
                        pct = 39 + int(round((done_analyzers / total_analyzers) * 47))
                        _emit(
                            min(86, pct),
                            f"Reviewing visuals, audio & story ({done_analyzers} of {total_analyzers} checks done)...",
                        )

            # Stage 4: Critic, confidence calibration, deduplication & timestamp snapping
            _emit(89, "Deduplicating findings and aligning timecodes...")
            # Use balanced Flash Critic (preserves Audio & Story catches without visual-glitch bias)
            critic_client = self.vlm_client
            if self.config.max_cost_usd is not None and running_cost >= self.config.max_cost_usd:
                from reviewer.analyzers import OfflineHeuristicClient

                critic_client = OfflineHeuristicClient()

            critic = CriticDeduplicator(
                min_confidence=self.config.min_confidence,
                max_issues_per_shot=self.config.max_issues_per_shot,
                enable_llm_critic=self.config.enable_llm_critic,
            )
            # In hybrid mode, the specialists already inspected 2fps medium-res video & uncompressed WAV;
            # run the Critic on structured specialist candidates + shot timeline so it merges/deduplicates
            # and removes obvious false positives without blinding itself on low-fps re-encoded video.
            final_issues, critic_tel = critic.run(
                all_candidates,
                decomp,
                audio_res,
                critic_client,
                full_video_path=None,
            )
            pass_telemetries.append(critic_tel)
            running_cost += critic_tel.cost_usd

            total_elapsed = round(time.monotonic() - t_start, 3)
            total_cost = round(running_cost, 6)

            result = ReviewResult(
                duration=round(decomp.metadata.duration, 2),
                cost_usd=total_cost,
                elapsed_seconds=total_elapsed,
                issues=final_issues,
            )
            schema_errors = validate_review_payload(result.to_dict())
            if schema_errors:
                raise RuntimeError(f"ReviewResult failed schema validation: {schema_errors}")

            telemetry = PipelineTelemetry(
                total_elapsed_seconds=total_elapsed,
                total_cost_usd=total_cost,
                decomposition_seconds=dec_elapsed,
                audio_seconds=aud_elapsed,
                passes=pass_telemetries,
                candidates_before_critic=len(all_candidates),
                issues_after_critic=len(final_issues),
                provider=self.vlm_client.provider_name,
                model=self.vlm_client.model_name,
            )

            return PipelineOutput(
                result=result,
                telemetry=telemetry,
                decomposition=decomp,
                audio=audio_res,
            )
        finally:
            if owns_work_dir and not self.config.keep_artifacts:
                shutil.rmtree(work_dir, ignore_errors=True)


def review_episode(
    video_path: str,
    config: PipelineConfig | None = None,
    on_progress: Callable[[int, str], None] | None = None,
) -> ReviewResult:
    """Convenience helper that runs the full pipeline and returns the validated ReviewResult."""
    return EpisodeReviewPipeline(config=config).run(video_path, on_progress=on_progress).result
