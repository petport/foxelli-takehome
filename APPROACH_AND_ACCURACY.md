# Approach & Accuracy (1 page)

## How the system examines the video
Sending an entire MP4 to a vision model with one prompt fails for three empirical reasons: (1) **temporal dilution** (a 2-minute microdrama has 50–90 cuts, so 1 fps global viewing misses fast beats and drifts on timestamps), (2) **modality & task attention collapse** (when one prompt checks visual defects, audio, and story together, pixel glitches hijack attention while voice acting and storytelling drop to near zero), and (3) **noisy false positives** on intentional microdrama conventions (dip-to-black scene breaks, end cards, J-cut voice-overs).

Our pipeline (`reviewer/`) runs standalone from a single `.mp4` with no external metadata:
1. **Fast FFmpeg Decomposition + Burned-In Timecode HUD** (`decompose.py`, `video_prep.py`): Single-pass downscaled FFmpeg decoding + `scdet` detects shot boundaries (`S01..SN`) and extracts character strips (~16–30s vs 172s with OpenCV random seeks). We pad a 38px top header burning exact global **`M:SS.s | S##`** onto every frame, then slice shot-aligned overlapping ~24s chunks with 2s keyframe spacing (`-g 8`) for exact A/V sync. Reading timestamps straight off the HUD cuts timecode error from **4.76s → 0.89–1.98s MAE**.
2. **Four Orthogonal Multimodal Specialists** (`analyzers.py`, parallel with concurrency cap & Pro→Flash 429 fallback):
   - **Raw-WAV Audio & Voice Director** (`gemini-3.8-flash` on uncompressed 16 kHz WAV + `gemini-3.5-flash-lite` `M:SS.s` ASR with per-line LUFS & words/sec): zero video distraction, catching dropped words (*"opened box"*), quiet VO (`-35 LUFS`), robotic TTS cadence, and sudden accent drift.
   - **Visual Craft & Continuity Specialist** (`gemini-3.1-pro-preview`, `thinkingBudget=512`, `MEDIA_RESOLUTION_MEDIUM`, 2 fps on HUD chunks): targets character look drift in scene context, wet→dry & lighting flips, synthetic AI-gen look, pasted-on VFX, and illegible/garbled text.
   - **Microdrama Story, Framing & Acting Director** (`gemini-3.1-pro-preview`, `thinkingBudget=512`, 1.5 fps on HUD chunks): targets "show, don't tell" dialogue-visual mismatches, wide/distant framing, back-of-head shots, empty center framing, dead filler frames, choppy transitions, and flat acting.
   - **Global Episode Watch** (`gemini-3.8-flash`, 1 fps full HUD + character strips): catches weak opening hooks, weak endings, and cross-scene gaps.
3. **Balanced Precision Critic & Deduplicator** (`gemini-3.8-flash`): merges overlapping chunk hits, drops known microdrama FPs (dip-to-black breaks, end cards, normal J-cut/VO narration, cross-scene wardrobe/location shifts), preserves concrete Story/Audio catches with an anti-wipeout safety guard, and snaps transition timestamps to shot boundaries.

## What we tried that did not work
- **Offline DSP/CV heuristics**: 2.1% recall (3/143), 98.4% FPR — most strategist notes are semantic (clarity, emotion, VFX realism, delivery).
- **Single-prompt multi-task chunks**: merging Visual Craft and Story into one Pro prompt collapsed Story recall **3.5×** (25.9% → 7.4%) and halved overall recall (31.6% → 15.8%). Combining audio with video missed 7/8 audio notes; splitting raw WAV into its own pass jumped audio precision to 75% (3/4 hits for \$0.0027).
- **Unlabeled chronological face-crop sheets**: without cast IDs, Pro confused different characters (e.g., pink-haired Maya vs dark-haired Seraphina) into 9/9 false positives; keeping character checks inside full-context HUD chunks eliminated them.
- **1 fps video Critic & strict Pro Critic**: both pruned 70–81% of valid 2 fps/WAV catches (at one point deleting 12/12 Story candidates); switching to a balanced text+timeline Flash Critic restored precision and recall.

## Empirical accuracy (`eval/`, Hungarian bipartite ±5s / same-shot + `gemini-3.5-flash-lite` judge)
| Configuration | Scope | Recall | Precision / FPR | Timecode MAE | Cost & Speed |
|---|---|---:|---:|---:|---:|
| Offline heuristics | 12 cuts (143 notes) | 2.1% (3/143) | 1.6% / 98.4% | 3.39s | \$0.00 / 62s |
| **Naive single-pass video** (`3.8-flash`) | 12 cuts (143 notes) | **0.7% (1/143)** | 1.3% / 98.7% | 4.76s | \$0.005 / 60s |
| **Hybrid 3-Specialist** (`3.8-flash`) | 12 cuts (143 notes) | **10.5% (15/143)** | 7.1% / 92.9%* | **1.48s** | \$0.053 / 196s |
| Hybrid Orthogonal (`3.8-flash`) | *Haunted Crew v2* (38 notes) | 21.1% (8/38) | **53.3%** / 46.7% | 2.00s | \$0.032 / 126s |
| Hybrid Orthogonal (`3.1-pro` full) | *Haunted Crew v2* (38 notes) | **31.6% (12/38)** | 41.4% / 58.6% | **0.89s** | \$0.336 / 164s |
| **Production Routed (v8: Pro chunks + Flash Audio/Critic)** | *Haunted Crew v2* (38 notes) | **23.7% (9/38)** | **52.9% / 47.1%** | 1.98s | **\$0.108 / 94s** |

*\*Across the 12-cut aggregate, incremental 1-note cuts (Ep06 v4, Ep12 v4) and cross-episode/script-rewrite notes inflate automated FPR; on the comprehensive 38-note rough cut, production v8 reaches **52.9% precision**, **66.7% Visual Defects recall (75% precision)**, and **28.6% Continuity recall**, while passing cross-cut progression (`v2: 15 → v3 clean: 14`).*

## What it still misses
- **Cross-episode persona & script-rewrite notes** (*"too soft vs episode 3"*, *"change line to..."*), impossible from a standalone `.mp4` (prototyped separately in `series_memory/` and `cut_tracker/`).
- **Subtle word-level emphasis & micro-acting** (*"MY girls vs my GIRLS"*, *"face a bit too casual"*) and tiny facial continuity cues (*"dark bags under eyes"*).
