#!/usr/bin/env bash
# Reproduce the empirical validation of Theorems 1-3 (figures in docs/figures).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m fable validate-theory --config configs/quickstart.yaml --out results/theory
