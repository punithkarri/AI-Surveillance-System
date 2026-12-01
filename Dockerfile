FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Install minimal system dependencies for OpenCV, PyAV/FFmpeg, and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install Python dependencies first for better layer caching, keeping only headless OpenCV
COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir --no-deps --force-reinstall opencv-python-headless==4.11.0.86

# Copy application source
COPY --chown=user:user . /app

# Ensure writable runtime directories exist
RUN mkdir -p /app/models /app/outputs/videos /app/outputs/reports /app/outputs/snapshots /tmp/Ultralytics \
    && chown -R user:user /app /tmp/Ultralytics

USER user

# Pre-download and verify YOLOv8n weights at build time for fast cold starts
RUN python -c "from pathlib import Path; from ultralytics import YOLO; target = Path('/app/models/yolov8n.pt'); model = YOLO(str(target)); assert target.exists() and target.stat().st_size > 1_000_000, f'Invalid model file: {target}'; print(f'Verified {target} ({target.stat().st_size} bytes)')"

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:7860/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
