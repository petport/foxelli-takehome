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
    ContinuityAnalyzer,
    CriticDeduplicator,
    StoryPacingAnalyzer,
    VisionLanguageClient,
    VisualDefectsAnalyzer,
    create_vlm_client,
)
from reviewer.audio import Transcriber, analyze_audio
from reviewer.decompose import VideoDecomposer
from reviewer.schema import (
    AudioAnalysisResult,
    CandidateIssue,
    DecompositionResult,
    PassTelemetry,
    PipelineTelemetry,
    ReviewResult,
    validate_review_payload,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration options for an episode review run."""

    provider: str = "auto"  # auto | gemini | openai | offline
    model: str | None = None
    asr_provider: str = "auto"  # auto | openai | faster-whisper | gemini | none
    work_dir: str | None = None
    keep_artifacts: bool = False
    parallel_passes: bool = True
    sample_fps: float = 4.0
    keyframe_max_height: int = 960
    min_confidence: float = 0.55
    max_issues_per_shot: int = 2
    max_cost_usd: float | None = None
    enable_llm_critic: bool = True

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Build a PipelineConfig seeded from environment variables when set."""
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

    def run(self, video_path: str) -> PipelineOutput:
        """Execute full episode review on a single MP4 file."""
        video_file = Path(video_path)
        if not video_file.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        t_start = time.monotonic()
        owns_work_dir = self.config.work_dir is None
        work_dir = (
            tempfile.mkdtemp(prefix="reviewer_")
            if owns_work_dir
            else str(Path(self.config.work_dir))  # type: ignore[arg-type]
        )
        Path(work_dir).mkdir(parents=True, exist_ok=True)

        try:
            # Stage 1: Video decomposition
            t_dec = time.monotonic()
            logger.info("Decomposing video: %s", video_file)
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

            # Stage 3: Five specialized multimodal passes
            analyzers = [
                CharacterConsistencyAnalyzer(),
                ContinuityAnalyzer(),
                VisualDefectsAnalyzer(),
                AudioDeliveryAnalyzer(),
                StoryPacingAnalyzer(),
            ]

            all_candidates: list[CandidateIssue] = []
            pass_telemetries: list[PassTelemetry] = []
            running_cost = float(audio_res.asr_cost_usd)

            run_parallel = self.config.parallel_passes and self.config.max_cost_usd is None and not self.vlm_client.is_offline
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

            # Stage 4: Critic, confidence calibration, deduplication & timestamp snapping
            critic_client = self.vlm_client
            if self.config.max_cost_usd is not None and running_cost >= self.config.max_cost_usd:
                from reviewer.analyzers import OfflineHeuristicClient

                critic_client = OfflineHeuristicClient()

            critic = CriticDeduplicator(
                min_confidence=self.config.min_confidence,
                max_issues_per_shot=self.config.max_issues_per_shot,
                enable_llm_critic=self.config.enable_llm_critic,
            )
            final_issues, critic_tel = critic.run(all_candidates, decomp, audio_res, critic_client)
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


def review_episode(video_path: str, config: PipelineConfig | None = None) -> ReviewResult:
    """Convenience helper that runs the full pipeline and returns the validated ReviewResult."""
    return EpisodeReviewPipeline(config=config).run(video_path).result
