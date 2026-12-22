# syntax=docker/dockerfile:1
#
# TopoBind — multi-stage slim image.
#
# Stage 1 (builder) installs the package and the HTTP extras into an isolated
# virtual environment.  Stage 2 (runtime) copies only that environment, drops
# privileges to a non-root user, and serves the FastAPI app with uvicorn.
#
# The default backend is the deterministic offline `rule` compiler, so the
# container works with no model download and no network.  Point
# TOPOBIND_LLM_BACKEND at `ollama` (see docker-compose.yml, profile `qwen`) or
# `openai` to enable the neural semantic front-end.

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[server]"


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"

# Unprivileged runtime user.
RUN groupadd --system --gid 1000 topobind \
    && useradd --system --uid 1000 --gid topobind --create-home topobind

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

USER topobind

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "topobind.server.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
