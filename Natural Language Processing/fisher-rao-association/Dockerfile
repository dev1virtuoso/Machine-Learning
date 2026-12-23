# FRAD — CPU-only service image.
#
# The image installs the package with the extras declared in pyproject.toml:
#   * clap  -> torch + transformers (default PyPI wheels, i.e. *CPU* builds)
#   * serve -> fastapi, uvicorn[standard], python-multipart (upload endpoints)
#
# GPU CAVEAT: this image does NOT provide CUDA/MPS acceleration and does not
# claim GPU support.  It is intended for CPU inference and for the synthetic
# backend (zero weights).  For GPU inference, derive a separate image from an
# `nvidia/cuda` base and install the matching CUDA `torch` wheel *before*
# running `pip install .[clap,serve]`.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FRAD_CONFIG=/app/configs/default.yaml

# libsndfile1 backs the `soundfile` dependency at runtime; curl is used by the
# HEALTHCHECK below; build-essential covers source builds of optional extras
# (soundfile/cffi wheels are used on linux/amd64 and linux/arm64 when present).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the package itself first for better layer caching: dependency layers
# only invalidate when pyproject.toml changes.
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --upgrade pip \
    && python -m pip install ".[clap,serve]"

# Runtime assets and helper scripts.
COPY configs ./configs
COPY data ./data
COPY scripts ./scripts

# Run as a non-root user.  /app/state is the writable volume mount point for a
# fitted calibration/anchor state file (see docker-compose.yml); /app/results
# holds generated reports.
RUN useradd --create-home --uid 10001 frad \
    && mkdir -p /app/state /app/results \
    && chown -R frad:frad /app/state /app/results
USER frad

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# `--factory` is required: frad.api.app exposes app_factory(), not a module-level app.
CMD ["uvicorn", "frad.api.app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
