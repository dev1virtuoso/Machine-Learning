# FRAD — reproducible local commands.
#
# The Python interpreter defaults to the project virtualenv and falls back to
# `python3`.  Run `make help` for the target list.
SHELL := /bin/bash
SRC := src

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
CONFIG ?= configs/default.yaml
IMAGE ?= frad:latest
HOST ?= 0.0.0.0
PORT ?= 8000
EXP1_DIR ?= results/exp1
RESULTS_DIR ?= results/run_all

export PYTHONPATH := $(SRC)$(if $(PYTHONPATH),:$(PYTHONPATH))

.DEFAULT_GOAL := help
.PHONY: help install test lint demo demo-assets exp1 serve smoke run-all docker docker-run clean

help:
	@echo "FRAD targets:"
	@echo "  install     create .venv and install the package with [dev,serve] extras"
	@echo "  test        run the full pytest suite (no network, synthetic backend)"
	@echo "  lint        run ruff (falls back to a compile check when ruff is absent)"
	@echo "  demo        run the self-contained synthetic demo (no downloads)"
	@echo "  demo-assets regenerate the deterministic demo WAV corpus + manifest"
	@echo "  exp1        run experiment 1 on the generated demo corpus"
	@echo "  serve       start the FastAPI service (FRAD_CONFIG=$(CONFIG))"
	@echo "  smoke       end-to-end smoke test: demo + pytest subset + live API"
	@echo "  run-all     reproduce demo + full test suite into $(RESULTS_DIR)"
	@echo "  docker      build the serving image ($(IMAGE))"
	@echo "  docker-run  run the image on port $(PORT)"
	@echo "  clean       remove local caches and generated experiment output"

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e ".[dev,serve]"

test:
	$(PYTHON) -m pytest tests -q

lint:
	@if $(PYTHON) -m ruff --version >/dev/null 2>&1; then \
		$(PYTHON) -m ruff check $(SRC) tests scripts; \
	else \
		echo "ruff is not installed; falling back to a syntax/compile check"; \
		$(PYTHON) -m compileall -q $(SRC) tests scripts; \
	fi

demo:
	$(PYTHON) -m frad demo --config $(CONFIG)

demo-assets:
	$(PYTHON) scripts/make_demo_assets.py

exp1: demo-assets
	@mkdir -p $(EXP1_DIR)
	@$(PYTHON) -c "import pathlib, yaml; from frad.data.demo import demo_concept_set; out = pathlib.Path('$(EXP1_DIR)'); (out / 'concepts.yaml').write_text(yaml.safe_dump(demo_concept_set().to_dict(), sort_keys=False)); (out / 'config.yaml').write_text('concepts:\n  path: ' + str((out / 'concepts.yaml').resolve()) + '\n')"
	$(PYTHON) -m frad exp1 --config $(EXP1_DIR)/config.yaml --dataset manifest --manifest data/demo/manifest.jsonl --out $(EXP1_DIR) --no-latency --name demo

serve:
	FRAD_CONFIG=$(CONFIG) $(PYTHON) -m uvicorn frad.api.app:app_factory --factory --host $(HOST) --port $(PORT)

smoke:
	bash scripts/smoke.sh

run-all:
	bash scripts/run_all.sh

docker:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):8000 -v frad-state:/app/state $(IMAGE)

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
	find $(SRC) tests scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf $(EXP1_DIR) $(RESULTS_DIR)
