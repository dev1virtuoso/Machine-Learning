# CPU-only image for the model-theoretic grounding API.
#
# Build:  docker build -t mtg:0.1.0 .
# Run:    docker run --rm -p 8000:8000 -v "$PWD/.cache/hf:/models" mtg:0.1.0
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    MTG_CACHE_DIR=/models

WORKDIR /app

# libgomp1 is required by the CPU PyTorch wheel; the slim base does not ship it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install the CPU PyTorch wheel first so pip does not pull a CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Project metadata and sources (see .dockerignore for what is excluded).
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

RUN pip install -e ".[all]"

# Non-root runtime user; /models and /data are meant to be mounted.
RUN groupadd --gid 10001 mtg \
    && useradd --uid 10001 --gid mtg --create-home mtg \
    && mkdir -p /models /data \
    && chown -R mtg:mtg /app /models /data

USER mtg

EXPOSE 8000

VOLUME ["/models", "/data"]

# Python is used instead of curl, which is not installed in this image.
# A 200 response with status "ok" means the grounding system was built.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c 'import json, sys, urllib.request; d = json.load(urllib.request.urlopen("http://127.0.0.1:8000/healthz", timeout=3)); sys.exit(0 if d.get("status") == "ok" else 1)'

CMD ["uvicorn", "mtg.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
