.PHONY: help install smoke test lint quickstart benchmark theory clean

help:
	@echo "make install    install the package (editable) with dev extras"
	@echo "make test       run the test suite"
	@echo "make smoke      ~60s end-to-end CI run"
	@echo "make quickstart pretrain + one FABLE run + report"
	@echo "make benchmark  full method sweep + budget sweep + theory + figures"
	@echo "make theory     validate the forgetting identity and rank bound"
	@echo "make clean      remove results and caches"

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest tests/ -q

lint:
	python -m ruff check fable tests scripts

smoke:
	python -m fable smoke

quickstart:
	bash scripts/quickstart.sh

benchmark:
	bash scripts/run_benchmark.sh

theory:
	bash scripts/validate_theory.sh

clean:
	rm -rf results .pytest_cache .ruff_cache **/__pycache__
