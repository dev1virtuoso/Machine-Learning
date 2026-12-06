#!/usr/bin/env bash
# Full benchmark: all methods + the forgetting-budget sweep + theory validation.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/run_benchmark.py --config configs/quickstart.yaml --out results/benchmark "$@"
