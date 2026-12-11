.PHONY: help install install-dev test lint verify sim-verify demo adapt bench bench-quick deploy-mock deploy-mujoco calibrate vla clean

help:
	@echo "ICL-LoRA Control -- analytic adaptation deployed on a 7-DOF OpenArm"
	@echo
	@echo "  make install        install the package (training + simulation extras)"
	@echo "  make install-min    install only the NumPy runtime (robot controller)"
	@echo "  make test           full test suite"
	@echo "  make lint           ruff correctness gate"
	@echo "  make verify         analytic identities (planar reference system)"
	@echo "  make sim-verify     OpenArm model / dynamics / gravity checks"
	@echo "  make demo           planar adaptation demo"
	@echo "  make adapt          adapt a 7-DOF OpenArm task and save a checkpoint"
	@echo "  make bench          full phase-1 experiment suite -> results/openarm"
	@echo "  make bench-quick    reduced phase-1 suite (~2 min)"
	@echo "  make deploy-mock    end-to-end deployment on the mock backend"
	@echo "  make deploy-mujoco  MuJoCo deployment dry run (position parity)"
	@echo "  make calibrate      commissioning checks on the MuJoCo backend"
	@echo "  make vla            phase-2 VLA LoRA-initialisation study"
	@echo "  make clean          remove caches and generated artefacts"

PYTHON ?= .venv/bin/python
MPLCONFIGDIR ?= /tmp/icl-lora-mpl
export MPLCONFIGDIR

install:
	$(PYTHON) -m pip install -e ".[dev,sim]"

install-min:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests experiments tools

verify:
	$(PYTHON) -m icl_lora.cli verify

sim-verify:
	$(PYTHON) -m icl_lora.cli sim verify

demo:
	$(PYTHON) -m icl_lora.cli demo --task rot_cw_strong --demos 24 --rank 2

adapt:
	$(PYTHON) -m icl_lora.cli sim adapt --task joint_curl --rank 4 --out artifacts/checkpoints/joint_curl_r4.npz

bench:
	$(PYTHON) experiments/run_phase1_openarm.py --out results/openarm

bench-quick:
	$(PYTHON) experiments/run_phase1_openarm.py --quick --out results/openarm_quick

deploy-mock:
	$(PYTHON) -m icl_lora.deploy.cli_deploy checkpoint --out artifacts/deploy/mock_head.npz
	$(PYTHON) -m icl_lora.deploy.cli_deploy doctor --config configs/runtime_mock.yaml
	$(PYTHON) -m icl_lora.deploy.cli_deploy run --config configs/runtime_mock.yaml

deploy-mujoco:
	$(PYTHON) -m icl_lora.deploy.cli_deploy run --config configs/runtime_mujoco.yaml

calibrate:
	$(PYTHON) -m icl_lora.deploy.cli_deploy calibrate --config configs/runtime_mujoco.yaml --out results/deploy/calibration

vla:
	$(PYTHON) experiments/run_phase2_vla.py --out results/vla

clean:
	rm -rf results_quick results/openarm_quick .pytest_cache artifacts/logs
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
