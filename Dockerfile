FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    HOST=0.0.0.0 \
    REVIEW_ENGINE_MODE=auto \
    REVIEW_PROVIDER=auto \
    EPISODE_REVIEW_STORAGE_DIR=/tmp/episode_inspector_uploads

# Install FFmpeg, DejaVu fonts (for burned-in HUD drawtext), and GStreamer media tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    fontconfig \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-libav \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY reviewer ./reviewer
COPY eval ./eval
COPY web ./web
COPY scripts ./scripts
COPY tests ./tests
COPY README.md APPROACH_AND_ACCURACY.md ./

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /tmp/episode_inspector_uploads \
    && chown -R appuser:appuser /app /tmp/episode_inspector_uploads

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD sh -c 'curl -fsS "http://127.0.0.1:${PORT:-8000}/api/health" || exit 1'

CMD ["sh", "-c", "uvicorn web.server:app --host ${HOST:-0.0.0.0} --port ${PORT:-8000}"]
