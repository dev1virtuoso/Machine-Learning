#!/usr/bin/env bash
# Theory-only experiment: estimate the spectra and bounds from a checkpoint.
# Produces results/theory.json, which analyze.py overlays on the measured sweep.
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT=${1:-runs/pretrain/best.pt}
python -m lowrank_vla.cli theory --ckpt "$CKPT" --out results/theory.json
