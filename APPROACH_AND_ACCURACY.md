# Approach & Accuracy (1 page)

## Video perception architecture
A raw MP4 is never sent to a model as-is. `reviewer/` first **decomposes** each cut:
1. **Probe + decode** with FFmpeg/ffprobe (OpenCV and GStreamer `qtdemux` as fallbacks), sampled at 2-4 fps, downscaled to 960px height.
2. **Shot detection** from histogram/luma deltas plus FFmpeg `scdet`, merged into shot intervals with motion, brightness, sharpness, framing scale and face boxes.
3. **Evidence images**: shot-pair grids (end of shot N to start of N+1), storyboard contact sheets, per-character appearance strips clustered across shots.
4. **Audio**: 16 kHz WAV, windowed LUFS timeline, jump/silence/abrupt-cut/clipping anomalies, optional ASR aligned to shots.

Five passes (character, continuity, visual defects/OCR, audio delivery, story pacing) consume this evidence; a **critic** drops vague items, deduplicates, caps issues per shot and snaps timestamps to shot boundaries. Cost and latency are tracked per pass and surfaced in the CLI JSON, web API and eval harness. Without `GEMINI_API_KEY`/`OPENAI_API_KEY` VLM calls are skipped and only deterministic detectors run.

## What did not work
- **Whole-video single prompt** (the ~20% recall baseline): timestamps drift, cuts are missed. This motivated shot-aligned evidence.
- **Naive GStreamer `decodebin`** on 1440x2560 H.264: the unlinked pad stalled the pipeline. We now demux `video_0`/`audio_0` explicitly and downscale in-pipeline.
- **Uncalibrated DSP audio flags**: 317 audio predictions on the first run (99% false positives). A stricter offline severity floor cut total predictions by about half, but audio is still the largest false-positive source.

## Empirical results (`scripts/run_benchmark_report.py`, 21 real cuts, 143 notes, offline mode, no API key)
| Metric | Result |
|---|---|
| Recall | **2.1%** (3/143) vs 20% baseline |
| False positives | **98.4%** (181/184); precision 1.6% |
| Timecodes | MAE 3.39 s; all 3 hits within ±5 s, none within ±1 s |
| Cost / latency | $0.00 / ~62 s per cut (4 workers, 4 CPUs) |
| Version progression | issues fall 16.8 to 12.7 (-24%); PASS |

Scoring is our own rubric-style estimate, not an official grade. **The VLM passes were not run (no API key available), so these numbers are a floor and do not demonstrate the multimodal design.** Raw output goes to `benchmark_runs/` (git-ignored; regenerate with the script).

## Remaining failure modes
- Most strategist notes are semantic (emotion, intent, clarity, delivery); heuristics cannot see them. Character and Visual passes produced almost nothing offline.
- Pacing/audio heuristics fire on normal dramatic content, so precision is very low.
- Timestamps snap to shot boundaries (~3 s average error) but rarely to the exact moment.
- VLM/ASR cost and latency on 2-3 minute 1440x2560 cuts is unmeasured; next step is a keyed run with a cost cap and a tuned critic.
