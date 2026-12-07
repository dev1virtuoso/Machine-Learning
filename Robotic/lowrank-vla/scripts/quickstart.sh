#!/usr/bin/env bash
# Full reproduction: pre-train -> frontier sweep -> figures/report.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
"$PY" -m lowrank_vla.cli pretrain --out runs/pretrain
"$PY" -m lowrank_vla.cli sweep --ckpt runs/pretrain/best.pt --out runs/sweep --scope head+blocks
"$PY" -m lowrank_vla.cli analyze --sweep runs/sweep --ckpt runs/pretrain/best.pt --out results
"$PY" -m lowrank_vla.cli preview --out results/preview.png
echo "done -> results/REPORT.md"
