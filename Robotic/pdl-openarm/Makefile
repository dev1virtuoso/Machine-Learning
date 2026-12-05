PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: install test scene sim-check collect train eval report demo demo-train all clean

install:
	pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

scene:
	$(PY) -m pdl_openarm.cli scene --preview artifacts/scene/preview.png

sim-check:
	$(PY) -m pdl_openarm.cli sim-check --out artifacts/sim/sim_check.json

collect:
	$(PY) -m pdl_openarm.cli collect --out artifacts/data/tier1

train: collect
	$(PY) scripts/run_experiments.py --epochs 16 --batch-size 96

eval:
	$(PY) -m pdl_openarm.cli eval --runs artifacts/runs --out artifacts/results

report:
	$(PY) -m pdl_openarm.cli report --results artifacts/results --out docs/RESULTS.md

demo:
	./demo.sh --mode trained

demo-train:
	./demo.sh --mode train

all: test scene sim-check train report

clean:
	rm -rf artifacts/runs artifacts/results artifacts/figures
