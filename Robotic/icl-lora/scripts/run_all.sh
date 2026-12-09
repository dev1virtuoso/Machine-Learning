#!/usr/bin/env bash
set -euo pipefail

# Full benchmark. The first run trains and caches the vision encoder.
cd "$(dirname "$0")/.."

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/icl-lora-mpl}"
python -m icl_lora.cli benchmark --out results
