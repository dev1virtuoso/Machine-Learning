PY ?= python
CONFIG ?= configs/openarm_cell.yaml
QUICK_CONFIG ?= configs/quick_cpu.yaml
VISION_CONFIG ?= configs/openarm_cell_vision.yaml
CKPT ?= runs/openarm_pose/pretrain/best.pt
VISION_CKPT ?= runs/openarm_vision/pretrain/best.pt
DEPLOY_CKPT ?= runs/openarm_pose/adapt_full40/best.pt

.PHONY: help install install-openarm install-deploy test test-openarm lint openarm-check \
        pretrain adapt sweep diagnose baseline analyze vision vision-sweep vision-full \
        quickstart export deploy-selftest deploy-dry deploy clean

help:
	@echo "make install          install core package (no MuJoCo)"
	@echo "make install-openarm  core + official OpenArm MuJoCo digital twin"
	@echo "make install-deploy   openarm + CAN driver + OpenCV"
	@echo "make test             full test suite (OpenArm tests skip if not installed)"
	@echo "make test-openarm     OpenArm backend + deployment tests"
	@echo "make openarm-check    validate MJCF, Jacobian, renderer, expert, goal pool"
	@echo "make pretrain         source S6 pretraining"
	@echo "make diagnose         rho + spectra on S6 and OpenArm"
	@echo "make baseline         zero-learning analytic projection baseline"
	@echo "make sweep            diagnostic-selected (r_p, r_l) frontier"
	@echo "make analyze          figures + generated report"
	@echo "make vision           vision-only pretrain + adapt + analyse"
	@echo "make quickstart       pretrain -> diagnose -> baseline -> sweep -> analyze"
	@echo "make export           build a deployable bundle"
	@echo "make deploy-selftest  end-to-end deployment loop without hardware"
	@echo "make deploy-dry       real-arm loop, sends nothing"
	@echo "make clean            remove runs/results/data caches"

install:
	$(PY) -m pip install -e ".[dev]"

install-openarm:
	$(PY) -m pip install -e ".[dev,openarm]"

install-deploy:
	$(PY) -m pip install -e ".[dev,openarm,deploy]"

test:
	$(PY) -m pytest -q

test-openarm:
	$(PY) -m pytest -q -m "openarm or deploy"

lint:
	$(PY) -m ruff check src tests

openarm-check:
	$(PY) -m lowrank_vla.cli openarm-check --config $(CONFIG) --out results/openarm_check

pretrain:
	$(PY) -m lowrank_vla.cli pretrain --config $(CONFIG) --out runs/openarm_pose/pretrain

diagnose:
	$(PY) -m lowrank_vla.cli diagnose --config $(CONFIG) --ckpt $(CKPT) --out results

baseline:
	$(PY) -m lowrank_vla.cli baseline --config $(CONFIG) --out results/baseline.json --arms S6,OPENARM

sweep:
	$(PY) -m lowrank_vla.cli sweep --config $(CONFIG) --ckpt $(CKPT) --out runs/openarm_pose/sweep

analyze:
	$(PY) -m lowrank_vla.cli analyze --config $(CONFIG) --sweep runs/openarm_pose/sweep --ckpt $(CKPT) --out results

reproduce: pretrain diagnose baseline sweep analyze
	@echo "pose path complete -> results/REPORT.md"

vision:
	$(PY) -m lowrank_vla.cli pretrain --config $(VISION_CONFIG) --out runs/openarm_vision/pretrain2
	$(PY) -m lowrank_vla.cli diagnose --config $(VISION_CONFIG) --ckpt $(VISION_CKPT) --out results/vision
	$(PY) -m lowrank_vla.cli sweep --config $(VISION_CONFIG) --ckpt $(VISION_CKPT) --out runs/openarm_vision/sweep
	$(PY) -m lowrank_vla.cli analyze --config $(VISION_CONFIG) --sweep runs/openarm_vision/sweep --ckpt $(VISION_CKPT) --out results/vision

vision-sweep:
	$(PY) -m lowrank_vla.cli sweep --config $(VISION_CONFIG) --ckpt $(VISION_CKPT) --out runs/openarm_vision/sweep

vision-full:
	$(PY) -m lowrank_vla.cli adapt --config $(VISION_CONFIG) --ckpt $(VISION_CKPT) --rp 6 --rl 8 \
		--scope full --out runs/openarm_vision/full

quickstart:
	$(PY) -m lowrank_vla.cli openarm-check --config $(QUICK_CONFIG) --out runs/quick/openarm_check
	$(PY) -m lowrank_vla.cli pretrain --config $(QUICK_CONFIG) --out runs/quick/pretrain
	$(PY) -m lowrank_vla.cli diagnose --config $(QUICK_CONFIG) --ckpt runs/quick/pretrain/best.pt --out results/quick
	$(PY) -m lowrank_vla.cli baseline --config $(QUICK_CONFIG) --out results/quick/baseline.json
	$(PY) -m lowrank_vla.cli sweep --config $(QUICK_CONFIG) --ckpt runs/quick/pretrain/best.pt --out runs/quick/sweep
	$(PY) -m lowrank_vla.cli analyze --config $(QUICK_CONFIG) --sweep runs/quick/sweep \
		--ckpt runs/quick/pretrain/best.pt --out results/quick
	@echo "quick path complete -> results/quick/REPORT.md"

# The deployable bundle is the full-trunk policy driven by the calibrated
# colour-perception front-end (the vision-only path is a research result, not a
# working policy at this scale -- see results/vision/).
export:
	$(PY) -m lowrank_vla.cli export --config $(CONFIG) --ckpt $(DEPLOY_CKPT) \
		--rp 6 --rl 8 --scope full --out runs/openarm_pose/bundle

deploy-selftest:
	$(PY) -m lowrank_vla.cli deploy-selftest --config $(CONFIG) \
		--bundle runs/openarm_pose/bundle --steps 250

deploy-dry:
	$(PY) -m lowrank_vla.cli deploy --config $(CONFIG) \
		--bundle runs/openarm_pose/bundle --backend openarm_can --dry-run --duration 10

deploy:
	$(PY) -m lowrank_vla.cli deploy --config $(CONFIG) \
		--bundle runs/openarm_pose/bundle --backend openarm_can --duration 30

clean:
	rm -rf runs results/*.png results/*.json results/*.md data/*.npz .pytest_cache
