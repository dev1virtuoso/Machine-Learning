#!/usr/bin/env bash
# Theory instantiation + cross-embodiment rho comparison (requires a checkpoint).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
CONFIG=${CONFIG:-configs/openarm_cell.yaml}
CKPT=${CKPT:-runs/openarm_pose/pretrain/best.pt}

"$PY" -m lowrank_vla.cli theory --config "$CONFIG" --ckpt "$CKPT" --out results/theory.json
"$PY" -m lowrank_vla.cli diagnose --config "$CONFIG" --ckpt "$CKPT" --out results
"$PY" scripts/make_theory_figures.py results/theory.json results
