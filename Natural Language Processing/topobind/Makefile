# TopoBind — developer Makefile.
# Every target is English-only and safe to run from a clean checkout.

PY ?= python3
VENV ?= .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.PHONY: help install install-all test test-fast lint format cov bench quickbench experiments figures demo selfcheck serve docker-build docker-run clean

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

$(VENV)/bin/activate: pyproject.toml
	$(PY) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	@touch $(VENV)/bin/activate

install: $(VENV)/bin/activate  ## install package + dev dependencies

install-all:  ## install everything (server + HF backends + plotting)
	$(PIP) install -e ".[all,dev]"

test:  ## run the full test suite
	$(PYTHON) -m pytest -q

test-fast:  ## run tests excluding the slow neural-training ones
	$(PYTHON) -m pytest -q -m "not slow"

lint:  ## static checks
	$(VENV)/bin/ruff check src tests

cov:  ## test suite with coverage
	$(PYTHON) -m pytest -q --cov=topobind --cov-report=term-missing

bench:  ## full benchmark (neural baselines + all experiments + figures)
	$(PYTHON) scripts/run_benchmarks.py --full

quickbench:  ## fast benchmark for a laptop / CI
	$(PYTHON) scripts/run_benchmarks.py --quick

experiments:  ## side experiments only (protection, readout radius, verification)
	$(PYTHON) scripts/run_experiments.py

figures:  ## regenerate docs assets from the last benchmark report
	$(PYTHON) scripts/make_figures.py

demo:  ## end-to-end demonstration
	$(PYTHON) -m topobind demo

selfcheck:  ## internal consistency checks (exit code 0 = healthy)
	$(PYTHON) -m topobind selfcheck

serve:  ## run the HTTP API
	$(PYTHON) -m topobind serve --host 127.0.0.1 --port 8000

docker-build:  ## build the container image
	docker build -t topobind:1.0.0 .

docker-run:  ## run the container image
	docker run --rm -p 8000:8000 --name topobind topobind:1.0.0

clean:  ## remove caches and build artifacts
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .coverage htmlcov
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
