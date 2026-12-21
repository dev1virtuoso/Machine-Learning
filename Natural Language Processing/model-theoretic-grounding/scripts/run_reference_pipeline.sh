#!/usr/bin/env bash
# Regenerate the reference evaluation report.
#   ./scripts/run_reference_pipeline.sh [n_worlds] [items_per_world]
set -euo pipefail
cd "$(dirname "$0")/.."

NW="${1:-60}"
IPW="${2:-15}"

.venv/bin/mtg pipeline \
  --config configs/qwen-0.5b.yaml \
  --n-worlds "$NW" \
  --items-per-world "$IPW" \
  --report reports/eval.md
