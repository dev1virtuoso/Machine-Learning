# Development tasks. Uses the repository virtualenv when it exists.
PYTHON := $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)

.PHONY: install test lint format selftest demo pipeline serve clean

install:
	$(PYTHON) -m pip install -e ".[all]"

test:
	$(PYTHON) -m pytest -m "not slow and not network"

lint:
	$(PYTHON) -m ruff check src tests

# Applies lint fixes and formats; pre-commit runs the lint fix only.
format:
	$(PYTHON) -m ruff check --fix src tests
	$(PYTHON) -m ruff format src tests

selftest:
	$(PYTHON) -m mtg.cli selftest

demo:
	$(PYTHON) -m mtg.cli demo

# Offline pipeline: no model download. Writes scratch artifacts so the
# reference report in reports/eval.md is never overwritten.
pipeline:
	$(PYTHON) -m mtg.cli pipeline --backend hash --n-worlds 4 --items-per-world 8 \
		--data data/tiny --features data/tiny/features \
		--probes artifacts/tiny/probes --report reports/tmp/pipeline.md

serve:
	$(PYTHON) -m mtg.cli serve

clean:
	rm -rf .pytest_cache .ruff_cache
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
	find src tests -type f -name '*.py[co]' -delete
