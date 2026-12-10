.PHONY: help install install-dev test lint smoke quickstart benchmark theory \
        deploy deploy-dry preflight latency audit decide-gate bench docs clean

PY ?= python3

help:
	@echo "FABLE v0.2 — certified continual adaptation for real robot arms"
	@echo ""
	@echo "  make install        install the package (editable)"
	@echo "  make test           run the full test suite"
	@echo "  make lint           ruff check"
	@echo "  make smoke          ~60 s end-to-end research run (CI)"
	@echo ""
	@echo "  Deployment stack (no hardware needed):"
	@echo "  make deploy-dry     build + preflight the mock deployment"
	@echo "  make deploy         run the mock-arm deployment (2 tasks, fast)"
	@echo "  make preflight      static checks for the OpenArm config"
	@echo "  make latency        gate/policy latency + sync-vs-async deadline measurement"
	@echo "  make audit          predicted-vs-measured certificate audit"
	@echo "  make decide-gate    does the gate pay for itself? (sim probe)"
	@echo "  make bench          semantic-conflict benchmark (quick)"
	@echo ""
	@echo "  Research core:"
	@echo "  make quickstart     pretrain + one FABLE run + report"
	@echo "  make benchmark      full method sweep + budget sweep + theory + figures"
	@echo "  make theory         validate the forgetting identity and rank bound"

install:
	$(PY) -m pip install -e .

install-dev:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest tests/ -q

lint:
	$(PY) -m ruff check fable tests scripts

smoke:
	$(PY) -m fable smoke

# --------------------------------------------------------------------------------------
# Deployment stack (mock cell; works on a laptop, no ROS, no checkpoint)
# --------------------------------------------------------------------------------------
MOCK := configs/deploy/mock.yaml
OPENARM := configs/deploy/openarm_v2.yaml

deploy-dry:
	$(PY) -m fable preflight --config $(MOCK)

deploy:
	$(PY) -m fable deploy --config $(MOCK) --tasks 2 --episodes 1 --eval-episodes 1 \
	  --set runtime.max_episode_steps=24 adaptation.calibration_episodes=1 adaptation.min_samples=8 \
	  --quiet

preflight:
	$(PY) -m fable preflight --config $(OPENARM)

latency:
	$(PY) -m fable latency-bench --dim 4096 --rank 64 --n-tasks 5 --control-hz 20 --gate-ms 25

audit:
	$(PY) -m fable audit --run-dir $$(ls -dt runs/mock-deploy-* 2>/dev/null | head -1)

decide-gate:
	$(PY) -m fable decide-gate --seeds 0,1 --out results/gate_necessity.json

bench:
	$(PY) -m fable.bench.runner --suite semantic_conflict --quick --methods fable,fable_no_gate,ewc,fixed_lora_8

# --------------------------------------------------------------------------------------
# Research core
# --------------------------------------------------------------------------------------
quickstart:
	bash scripts/quickstart.sh

benchmark:
	bash scripts/run_benchmark.sh

theory:
	bash scripts/validate_theory.sh

docs:
	$(PY) scripts/make_readme.py --help

clean:
	rm -rf results runs .pytest_cache .ruff_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
