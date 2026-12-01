# ==============================================================================
# FloraMind TPU — Production Container Image (FastAPI Gateway + 6-Studio PWA)
# Supports Google Cloud Run, GKE Autopilot, and Cloud TPU VM Serving Nodes
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    HOST=0.0.0.0

WORKDIR /app

# OpenCV / Pillow runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /app/requirements.txt

COPY floramind_tpu /app/floramind_tpu
COPY frontend /app/frontend
COPY .agents /app/.agents
COPY scripts /app/scripts
COPY artifacts /app/artifacts

EXPOSE 8080

CMD ["sh", "-c", "uvicorn floramind_tpu.api.app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
