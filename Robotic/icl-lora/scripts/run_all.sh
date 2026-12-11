#!/usr/bin/env bash
set -euo pipefail

# Full reproduction: tests, both experiment programmes, and the deployment dry
# runs.  Takes tens of minutes on a laptop (CPU only).
cd "$(dirname "$0")/.."

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/icl-lora-mpl}"
PYTHON="${PYTHON:-python}"

"$PYTHON" -m pytest -q
"$PYTHON" -m icl_lora.cli verify
"$PYTHON" -m icl_lora.cli sim verify

"$PYTHON" experiments/run_phase1_openarm.py --out results/openarm
"$PYTHON" experiments/run_phase2_vla.py --out results/vla

"$PYTHON" -m icl_lora.deploy.cli_deploy checkpoint --out artifacts/deploy/mock_head.npz
"$PYTHON" -m icl_lora.deploy.cli_deploy run --config configs/runtime_mock.yaml
"$PYTHON" -m icl_lora.deploy.cli_deploy run --config configs/runtime_mujoco.yaml
"$PYTHON" -m icl_lora.deploy.cli_deploy calibrate --config configs/runtime_mujoco.yaml --out results/deploy/calibration

echo
echo "all experiments and dry runs complete"
