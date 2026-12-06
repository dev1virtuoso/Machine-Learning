#!/usr/bin/env bash
# One-command reproduction: pretrain, run FABLE on the 5-task stream, print metrics.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m fable pretrain --config configs/quickstart.yaml
python -m fable run --config configs/quickstart.yaml --set seed=0
python -m fable report --runs results/quickstart --out results/quickstart/figures
