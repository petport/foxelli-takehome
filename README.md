# AI Microdrama Episode Reviewer

An end-to-end multimodal video review engine, 9:16 Episode Inspector web application, and strategist-note benchmark harness built for vertical AI-generated microdramas (1–2 minute phone episodes).

Instead of sending a raw MP4 to a single vision-language prompt, this system **decomposes the episode into shot boundaries, burns an exact `M:SS.s | S##` timecode HUD onto overlapping ~24s video+audio chunks, extracts uncompressed 16 kHz WAV audio + LUFS/WPS-aligned transcripts, and runs four orthogonal multimodal specialists (Raw-WAV Audio/Voice Director, Pro Visual Craft/Continuity, Pro Microdrama Story/Framing Director, and Global Episode Watch) followed by a Balanced Precision Critic**.

---

## Repository Structure

```text
.
├── reviewer/                   # Multi-pass video decomposition, HUD encoding, audio DSP/ASR & VLM engine
│   ├── decompose.py            # Fast single-pass FFmpeg shot detection, keyframes & character strips
│   ├── video_prep.py           # Burned-in M:SS.s | S## timecode HUD & shot-aligned overlapping chunks
│   ├── audio.py                # EBU R128 loudness, silence/cut anomalies & Whisper/Gemini ASR
│   ├── analyzers.py            # 4 orthogonal multimodal specialists + Balanced Precision Critic
│   ├── pipeline.py             # EpisodeReviewPipeline orchestrator & cost/latency telemetry
│   ├── env.py                  # Zero-dependency .env file loader
│   ├── schema.py               # Canonical M:SS.s timecode formatter & JSON Schema validator
│   ├── cli.py                  # `python -m reviewer.cli` command-line interface
│   └── tests/                  # Unit & CLI synthesis tests
├── web/                        # FastAPI backend + 9:16 vertical Episode Inspector UI
│   ├── server.py               # Upload, async job manager, polling & RFC 9110 Range streaming
│   ├── adapter.py              # Pluggable adapter wiring FastAPI <-> reviewer.pipeline / CLI
│   ├── static/                 # Vanilla HTML/CSS/JS 9:16 player, timeline markers & filters
│   └── tests/                  # Adapter, API & static DOM/CSS/JS contract tests
├── eval/                       # Ground-truth strategist benchmark & cross-cut version-diff suite
│   ├── dataset.py              # Loader for microdrama-review-examples notes.json & series bibles
│   ├── matcher.py              # Hungarian bipartite note matcher (±5s / same-shot + semantic)
│   ├── version_diff.py         # Cross-cut v1 -> vN issue resolution & regression verifier
│   ├── runner.py               # `python -m eval` benchmark runner
│   ├── report.py               # 1-page Markdown rubric scorecard & JSON diagnostics generator
│   └── tests/                  # Dataset, matcher, runner & version-diff unit tests
├── scripts/
│   └── run_benchmark_report.py # End-to-end real MP4 decomposition + strategist benchmark script
├── tests/
│   └── test_e2e_stack.py       # Cross-package E2E tests on real encoded vertical MP4 media
├── Dockerfile                  # Production image (Python 3.12 + FFmpeg + GStreamer + Uvicorn)
├── docker-compose.yml          # One-command local container stack
├── render.yaml                 # Render Blueprint for cloud deployment (Deliverable 1 live link)
├── pyproject.toml              # Unified PEP 621 package & pytest configuration
├── requirements.txt            # Unified Python dependencies
└── APPROACH_AND_ACCURACY.md    # 1-page architecture & empirical accuracy write-up (Deliverable 3)
```

---

## Prerequisites & Local Setup

### 1. System Media Dependencies
Install **FFmpeg** (recommended primary decoder/audio analyzer) and/or **GStreamer** (automatic fallback decoder):

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y \
  ffmpeg fonts-dejavu-core fontconfig \
  gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav

# macOS (Homebrew)
brew install ffmpeg
```

### 2. Python Virtual Environment
Requires **Python 3.10+**:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# Optional: editable install with CLI scripts (`episode-review`, `episode-eval`)
pip install -e ".[vlm,dev]"
```

### 3. Configure API Credentials (Optional)
Copy `.env.example` to `.env` (auto-loaded by `web/server.py` and `reviewer.pipeline`) or export a multimodal provider key. When `GEMINI_API_KEY` or `OPENAI_API_KEY` is present, the pipeline runs full VLM + deterministic multimodal passes; when omitted, it runs cleanly in zero-cost **offline deterministic/heuristic mode**.

```bash
cp .env.example .env
# Then set GEMINI_API_KEY in .env, or export directly:
export GEMINI_API_KEY="your-gemini-api-key"
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | *(unset)* | Google Gemini API key (enables native HUD video + uncompressed audio passes via `gemini-3.8-flash` / `gemini-3.1-pro-preview`). |
| `OPENAI_API_KEY` | *(unset)* | OpenAI API key (enables `gpt-4o` vision passes + Whisper ASR). |
| `REVIEW_ENGINE_MODE` | `auto` | Web adapter backend: `auto` (`reviewer.pipeline` -> `reviewer.cli` -> `fixture`), `pipeline`, `cli`, or `fixture`. |
| `REVIEW_PROVIDER` | `auto` | Pipeline VLM provider: `auto`, `gemini`, `openai`, or `offline`. |
| `REVIEW_MODEL` | `gemini-3.8-flash` | Primary model for raw-WAV audio, global watch, and critic passes. |
| `REVIEW_VISUAL_MODEL` | *(unset)* | Optional stronger model routed to Pro Visual Craft & Microdrama Director chunks (e.g., `gemini-3.1-pro-preview`). |
| `REVIEW_MODE` | `hybrid` | Architecture mode: `hybrid` (HUD video+audio specialists), `stills` (still grids only), or `naive` (single-pass baseline). |
| `REVIEW_ASR_PROVIDER` | `auto` | Speech-to-text backend: `auto`, `openai`, `faster-whisper`, `gemini` (`gemini-3.5-flash-lite`), or `none`. |
| `REVIEW_MIN_CONFIDENCE` | `0.55` | Critic confidence cutoff in `[0.0, 1.0]` for filtering low-certainty candidates. |
| `REVIEW_MAX_COST_USD` | *(unlimited)* | Optional per-episode USD budget cap; remaining passes gracefully switch offline if reached. |
| `HOST` | `0.0.0.0` | Bind host for the FastAPI/Uvicorn web server. |
| `PORT` | `8000` | Bind port for the FastAPI/Uvicorn web server. |
| `EPISODE_REVIEW_STORAGE_DIR` | `/tmp/episode_inspector_uploads` | Directory for uploaded MP4 episodes served via byte-range streaming. |

---

## Running the Web Application

### Local Execution (FastAPI / Uvicorn)
```bash
uvicorn web.server:app --host 0.0.0.0 --port 8000
```
Open **http://localhost:8000** in your browser:
1. **Upload** any `.mp4` microdrama cut via drag-and-drop or file picker.
2. **Review** progress updates live across decomposition, multimodal passes, and critic calibration.
3. **Inspect** timecoded issues (`Character consistency`, `Continuity`, `Visual defects`, `Audio`, `Story`) next to the 9:16 vertical player — clicking any issue card or timeline marker seeks and pauses the video at that exact timestamp.

Health endpoint:
```bash
curl http://localhost:8000/api/health
# {"status":"ok","engine":"reviewer.pipeline"}
```

### Docker & Docker Compose
```bash
# Using Docker Compose
GEMINI_API_KEY="your-key" docker compose up --build

# Or standalone Docker build & run
docker build -t microdrama-episode-reviewer .
docker run --rm -p 8000:8000 \
  -e GEMINI_API_KEY="${GEMINI_API_KEY:-}" \
  -e OPENAI_API_KEY="${OPENAI_API_KEY:-}" \
  microdrama-episode-reviewer
```

### Cloud Deployment (Render — Deliverable 1)
This repository includes [`render.yaml`](render.yaml) for one-click deployment on [Render](https://render.com):
1. Push this repository to GitHub/GitLab.
2. In Render, choose **New -> Blueprint** and select the repository.
3. Enter `GEMINI_API_KEY` (and/or `OPENAI_API_KEY`) when prompted; Render builds [`Dockerfile`](Dockerfile) with `ffmpeg` + `gstreamer1.0-tools`, monitors `/api/health`, and exposes the live HTTPS application link.

---

## CLI Usage (`reviewer.cli`)

Run the review engine directly on any `.mp4` file and emit strict schema-validated JSON:

```bash
python -m reviewer.cli path/to/v1.mp4 \
  -o review.json \
  --diagnostics diagnostics.json \
  --provider auto \
  --min-confidence 0.55
```

Example output (`review.json`):
```json
{
  "duration": 136.4,
  "cost_usd": 0.0184,
  "elapsed_seconds": 14.82,
  "issues": [
    {
      "time": 98.7,
      "timecode": "1:38.7",
      "category": "continuity",
      "severity": "critical",
      "description": "Character's face is wet with water in the preceding shot but completely dry immediately after the cut."
    }
  ]
}
```

---

## Evaluation & Strategist Benchmark

### 1. Full Real-Video Benchmark Report (`scripts/run_benchmark_report.py`)
Decomposes and reviews the `.mp4` cuts in `microdrama-review-examples/`, feeds real shot boundaries (`ShotSpan`) and predictions into the Hungarian bipartite matcher, and writes both JSON telemetry and a Markdown rubric scorecard:

```bash
python scripts/run_benchmark_report.py \
  --examples-dir microdrama-review-examples \
  --provider auto \
  --output-json benchmark_runs/benchmark.json \
  --output-markdown benchmark_runs/scorecard.md
```

*(If `.mp4` files are stored outside `microdrama-review-examples/`, pass `--video-root /path/to/videos`.)*

### 2. Evaluation Harness CLI (`python -m eval`)
Evaluate precomputed prediction JSONs, an in-process Python callable, or any shell command against the 5 example episodes (21 cuts, 143 strategist notes):

```bash
# Run using EpisodeReviewPipeline in-process
python -m eval \
  --examples-dir microdrama-review-examples \
  --callable reviewer.pipeline:EpisodeReviewPipeline \
  --markdown-out benchmark_runs/scorecard.md

# Evaluate precomputed JSON predictions
python -m eval \
  --examples-dir microdrama-review-examples \
  --predictions path/to/predictions.json
```

---

## Running Tests

Run all unit, static-contract, and real-MP4 end-to-end integration tests:

```bash
pytest
# Or explicitly across all four test suites:
pytest reviewer/tests eval/tests web/tests tests/test_e2e_stack.py
```

See **[APPROACH_AND_ACCURACY.md](APPROACH_AND_ACCURACY.md)** for the 1-page architectural rationale, negative results, empirical recall/precision/timecode metrics on the example episodes, and remaining failure modes.
