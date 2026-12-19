# SheafScope — developer tasks.
#
# Uses the repository virtualenv when it exists, otherwise whatever `python3`
# is on PATH.  Override explicitly, e.g. `make test PYTHON=/usr/bin/python3.12`.
#
# Extras (pyproject.toml):
#   dev         pytest, pytest-cov, ruff, mypy, build
#   server      fastapi, uvicorn, httpx
#   hf          torch, transformers, accelerate
#   all         hf + server

PYTHON ?= python3
VENV_PYTHON := .venv/bin/python
ifneq ($(wildcard $(VENV_PYTHON)),)
PYTHON := $(VENV_PYTHON)
endif

DOCKER_IMAGE ?= sheafscope:1.0.0
PYTEST_ARGS ?=

.PHONY: install install-all test test-fast lint format typecheck bench calibrate demo serve build docker clean

## Install the package plus runtime dependencies (numpy only).
install:
	$(PYTHON) -m pip install -e .

## Install every optional dependency plus the dev tooling.
install-all:
	$(PYTHON) -m pip install -e ".[all,dev]"

## Run the full test suite.
test:
	$(PYTHON) -m pytest -q $(PYTEST_ARGS)

## Run the fast tests only (skips tests marked `slow`).
test-fast:
	$(PYTHON) -m pytest -q -m "not slow" $(PYTEST_ARGS)

## Lint with ruff (configuration lives in pyproject.toml).
lint:
	$(PYTHON) -m ruff check sheafscope tests

## Auto-format with ruff.
format:
	$(PYTHON) -m ruff format sheafscope tests

## Static type checking (mypy configuration lives in pyproject.toml).
typecheck:
	$(PYTHON) -m mypy sheafscope

## Evaluate detection on the bundled seed set with the synthetic backend.
bench:
	$(PYTHON) benchmarks/run_eval.py --backend synthetic --mode fast \
		--dataset benchmarks/seed_eval.jsonl --out benchmarks/results.json

## Fit a conformal calibration artefact on the bundled coherent corpus.
calibrate:
	$(PYTHON) -m sheafscope calibrate --out calibration.json

## End-to-end demo on the deterministic synthetic backend.
demo:
	$(PYTHON) examples/quickstart.py

## Run the OpenAI-compatible guard server (requires the server extra).
serve:
	$(PYTHON) -m sheafscope serve

## Build the sdist and wheel (requires the dev extra: build).
build:
	$(PYTHON) -m build

## Build the production container image.
docker:
	docker build -t $(DOCKER_IMAGE) -f deploy/Dockerfile .

## Remove build/cache artefacts.
clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
