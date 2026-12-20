FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache

WORKDIR /app

# CPU torch first, so pip does not pull the multi-gigabyte CUDA wheel
RUN pip install --upgrade pip \
 && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e . \
 && pip install "numpy>=1.24" "PyYAML>=6.0" "fastapi>=0.110" "uvicorn[standard]>=0.29" "pydantic>=2.5"

COPY tests ./tests
COPY configs ./configs

RUN python -m pytest tests -q -k "not qwen"

EXPOSE 8000

CMD ["python", "-m", "ncalg", "info"]
