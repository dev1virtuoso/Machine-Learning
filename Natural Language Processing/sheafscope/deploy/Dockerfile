# syntax=docker/dockerfile:1.7
#
# SheafScope — production image (CPU by default).
#
# Build from the repository root:
#   docker build -t sheafscope:1.0.0 -f deploy/Dockerfile .
#
# Run:
#   docker run --rm -p 8099:8099 \
#     -e SHEAFSCOPE_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
#     sheafscope:1.0.0
#
# ---------------------------------------------------------------------------
# CUDA / GPU builds
# ---------------------------------------------------------------------------
# The default install resolves CPU-only PyTorch wheels.  For a CUDA image you
# have two options:
#
#   (a) CUDA-enabled wheels on this same slim base (large, but simple):
#         RUN pip install --index-url https://download.pytorch.org/whl/cu124 "torch>=2.0"
#       placed *before* the `pip install ".[hf,server]"` line, and run the
#       container with `--gpus all` (plus the NVIDIA container toolkit).
#
#   (b) an NVIDIA base image, e.g. `FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04`
#       (install python3.12 + pip yourself, then the CUDA wheel index above).
#
# Conversely, to explicitly pin the small CPU wheel index (recommended for
# CPU-only hosts, saves >1.5 GB):
#
#         RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.0"
#
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Copy only the build inputs first so the (slow) dependency layer is cached
# across source edits.  README.md is referenced by pyproject.toml metadata.
COPY pyproject.toml README.md LICENSE ./
COPY sheafscope ./sheafscope

# Hugging Face backend + FastAPI guard server extras.
RUN pip install --upgrade pip && \
    pip install ".[hf,server]"

# --- non-root runtime user ---------------------------------------------------
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin sheafscope && \
    mkdir -p /home/sheafscope/.cache/huggingface && \
    chown -R sheafscope:sheafscope /app /home/sheafscope

USER sheafscope

# Sensible container defaults; override any of them at `docker run` time.
ENV HF_HOME=/home/sheafscope/.cache/huggingface \
    TRANSFORMERS_CACHE=/home/sheafscope/.cache/huggingface \
    SHEAFSCOPE_BACKEND=hf \
    SHEAFSCOPE_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
    SHEAFSCOPE_DEVICE=auto \
    SHEAFSCOPE_HOST=0.0.0.0 \
    SHEAFSCOPE_PORT=8099 \
    SHEAFSCOPE_GUARD_MODE=monitor \
    SHEAFSCOPE_MODE=standard \
    SHEAFSCOPE_LOG_LEVEL=INFO \
    SHEAFSCOPE_LOG_JSON=true \
    SHEAFSCOPE_ANALYZER_WARMUP=true

EXPOSE 8099

# Uses the Python standard library only: no curl/wget in the slim image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8099/healthz', timeout=3).read()"

# Effective command: `sheafscope serve --host 0.0.0.0 --port 8099`
ENTRYPOINT ["sheafscope"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8099"]
