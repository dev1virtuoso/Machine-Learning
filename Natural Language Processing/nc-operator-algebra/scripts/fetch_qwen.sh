#!/usr/bin/env bash
# Download Qwen2.5-0.5B-Instruct into the repository-local HF cache.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/.hf-cache}"
python - <<'PY'
from huggingface_hub import snapshot_download
path = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")
print("downloaded to", path)
PY
