.PHONY: help install test verify demo benchmark quick clean

help:
	@echo "ICL-LoRA Control"
	@echo "  make install     install the package in editable mode"
	@echo "  make test        run the test suite"
	@echo "  make verify      run the mathematical identity checks"
	@echo "  make demo        adapt one held-out instruction"
	@echo "  make benchmark   full experiment suite"
	@echo "  make quick       fast smoke benchmark (no CNN)"
	@echo "  make clean       remove caches and generated artifacts"

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest -q

verify:
	python -m icl_lora.cli verify

demo:
	python -m icl_lora.cli demo --task rot_cw_strong --demos 24 --rank 2

benchmark:
	MPLCONFIGDIR=$${MPLCONFIGDIR:-/tmp/icl-lora-mpl} python -m icl_lora.cli benchmark --out results

quick:
	MPLCONFIGDIR=$${MPLCONFIGDIR:-/tmp/icl-lora-mpl} python -m icl_lora.cli benchmark --quick --no-vision --out results_quick

clean:
	rm -rf artifacts results_quick .pytest_cache .venv-test
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
