#!/usr/bin/env bash
set -euo pipefail

# Quickstart: install, verify the math, adapt one instruction, run the tests.
cd "$(dirname "$0")/.."

python -m pip install -e ".[dev]"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/icl-lora-mpl}"

python -m icl_lora.cli verify
python -m icl_lora.cli demo --task rot_cw_strong --demos 24 --rank 2
python -m pytest -q
