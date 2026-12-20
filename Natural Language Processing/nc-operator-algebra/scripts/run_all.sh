#!/usr/bin/env bash
# Reproduce the full artifact: tests, both sweeps, figures, and the Qwen smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pytest tests -q
python -m ncalg reproduce --include-text
python scripts/make_figures.py results/perm_s3/summary.json docs/assets/sample_efficiency.png
python -m ncalg qwen-smoke
echo "done: see results/REPORT.md"
