#!/usr/bin/env bash
set -euo pipefail

# Quickstart: install, verify the math and the robot model, run the tests, and
# exercise the deployment runtime on the mock backend.  About two minutes.
cd "$(dirname "$0")/.."

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/icl-lora-mpl}"

PYTHON="${PYTHON:-python}"
"$PYTHON" -m pip install -e ".[dev,sim]"

"$PYTHON" -m icl_lora.cli verify
"$PYTHON" -m icl_lora.cli sim verify
"$PYTHON" -m pytest -q

"$PYTHON" -m icl_lora.deploy.cli_deploy checkpoint --out artifacts/deploy/mock_head.npz
"$PYTHON" -m icl_lora.deploy.cli_deploy doctor --config configs/runtime_mock.yaml
"$PYTHON" -m icl_lora.deploy.cli_deploy run --config configs/runtime_mock.yaml

echo
echo "quickstart OK"
