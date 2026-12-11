#!/usr/bin/env bash
# Fast end-to-end reproduction on the OpenArm v2 digital twin (64 px config).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
CONFIG=${CONFIG:-configs/quick_cpu.yaml}

"$PY" -m lowrank_vla.cli openarm-check --config "$CONFIG" --out runs/quick/openarm_check
"$PY" -m lowrank_vla.cli pretrain --config "$CONFIG" --out runs/quick/pretrain
"$PY" -m lowrank_vla.cli diagnose --config "$CONFIG" --ckpt runs/quick/pretrain/best.pt --out results/quick
"$PY" -m lowrank_vla.cli baseline --config "$CONFIG" --out results/quick/baseline.json
"$PY" -m lowrank_vla.cli sweep --config "$CONFIG" --ckpt runs/quick/pretrain/best.pt --out runs/quick/sweep
"$PY" -m lowrank_vla.cli analyze --config "$CONFIG" --sweep runs/quick/sweep \
    --ckpt runs/quick/pretrain/best.pt --out results/quick
"$PY" -m lowrank_vla.cli preview --config "$CONFIG" --out results/quick/preview.png
echo "done -> results/quick/REPORT.md"
