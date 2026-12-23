# Approach & Accuracy

## How the system examines the video
Single-pass VLMs over a full MP4 fail for three empirical reasons: **temporal dilution** (50–90 cuts in 1–2 min causes missed beats and timestamp drift), **task/modality attention collapse** (visual glitches drown out voice acting and storytelling in a single prompt), and **false positives** on standard microdrama conventions (dip-to-black breaks, end cards, J-cut voice-overs).

Our standalone pipeline (`reviewer/`) takes only a single `.mp4` (no external metadata):
1. **Fast Decomposition + Burned-In Timecode HUD** (`decompose.py`, `video_prep.py`): Single-pass downscaled FFmpeg + `scdet` detects shots (`S01..SN`) and character strips (~16–30s vs 172s with OpenCV seeks). A 38 px top bar burns global **`M:SS.s | S##`** onto every frame, sliced into overlapping ~24s chunks with 2s keyframes (`-g 8`) for tight A/V sync—cutting timecode error from **4.76s → 0.89–1.98s MAE**.
2. **Four Orthogonal Specialists** (`analyzers.py`, parallelized with concurrency cap & Pro→Flash 429 fallback):
   - **Raw-WAV Audio & Voice Director** (`gemini-3.8-flash` on 16 kHz WAV + `gemini-3.5-flash-lite` ASR with per-line LUFS/WPS): catches dropped words (*"opened box"*), quiet VO (`-35 LUFS`), robotic cadence, and accent drift.
   - **Visual Craft & Continuity** (`gemini-3.1-pro-preview`, `thinkingBudget=512`, 2 fps HUD chunks): catches character drift in scene context, wet→dry/lighting flips, synthetic AI look, pasted VFX, and garbled text.
   - **Microdrama Director** (`gemini-3.1-pro-preview`, `thinkingBudget=512`, 1.5 fps HUD chunks): catches dialogue-visual mismatches, distant/back-of-head framing, filler frames, choppy cuts, and flat acting.
   - **Global Episode Watch** (`gemini-3.8-flash`, 1 fps full HUD + character strips): catches weak hooks, weak endings, and cross-scene gaps.
3. **Balanced Precision Critic** (`gemini-3.8-flash`): merges overlap duplicates, filters microdrama FPs (dip-to-black breaks, end cards, normal J-cut VO, cross-scene wardrobe changes), preserves Story/Audio hits via an anti-wipeout guard, and snaps transitions to shot boundaries.

## What we tried that did not work
- **Offline CV/DSP heuristics**: 2.1% recall (3/143), 98.4% FPR — strategist notes are mostly semantic.
- **Merged multi-task prompts**: combining Visual Craft + Story into one Pro prompt cut Story recall **3.5×** (25.9% → 7.4%) and halved total recall (31.6% → 15.8%). Mixing audio with video missed 7/8 audio notes; separating raw WAV reached 75% audio precision (3/4 hits, \$0.0027).
- **Unlabeled face-crop sheets**: without cast IDs, Pro confused different actors into 9/9 FPs; scene-context HUD chunks eliminated them.
- **1 fps video Critic & strict Pro Critic**: over-pruned 70–81% of valid catches (wiping 12/12 Story items); a balanced Flash Critic restored precision and recall.

## Empirical accuracy (`eval/`, Hungarian ±5s / same-shot + `gemini-3.5-flash-lite` judge)
| Configuration | Scope | Recall | Precision / FPR | MAE | Cost / Speed |
|---|---|---:|---:|---:|---:|
| Offline heuristics | 12 cuts (143 notes) | 2.1% (3/143) | 1.6% / 98.4% | 3.39s | \$0.00 / 62s |
| **Naive single-pass** (`3.8-flash`) | 12 cuts (143 notes) | **0.7% (1/143)** | 1.3% / 98.7% | 4.76s | \$0.005 / 60s |
| **Hybrid Specialists** (`3.8-flash`) | 12 cuts (143 notes) | **10.5% (15/143)** | 7.1% / 92.9%* | **1.48s** | \$0.053 / 196s |
| Orthogonal (`3.8-flash`) | *Haunted Crew v2* (38) | 21.1% (8/38) | **53.3%** / 46.7% | 2.00s | \$0.032 / 126s |
| Orthogonal (`3.1-pro` full) | *Haunted Crew v2* (38) | **31.6% (12/38)** | 41.4% / 58.6% | **0.89s** | \$0.336 / 164s |
| **Production Routed (Pro chunks + Flash Audio/Critic)** | *Haunted Crew v2* (38) | **23.7% (9/38)** | **52.9% / 47.1%** | 1.98s | **\$0.108 / 94s** |

*\*Across 12 cuts, 1-note polish cuts and script rewrites inflate automated FPR; on the 38-note rough cut, production hits **52.9% precision**, **66.7% Visual Defects recall (75% precision)**, **28.6% Continuity recall**, and passes cross-cut progression (`v2: 15 → v3 clean: 14`).*

## What it still misses
- **Cross-episode persona & script-rewrite notes** (*"too soft vs ep 3"*, *"change line to..."*), impossible from one `.mp4` (prototyped in `series_memory/` and `cut_tracker/`).
- **Subtle word-level emphasis, micro-acting, and tiny facial cues** (*"MY girls vs my GIRLS"*, *"dark bags under eyes"*).
