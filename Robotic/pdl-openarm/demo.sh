#!/usr/bin/env bash
# One command to demo PDL-on-OpenArm in MuJoCo on this laptop.
#
#   ./demo.sh                     # auto: trained model if one exists, else train on screen
#   ./demo.sh --mode train        # watch it learn, then demo the saved checkpoint
#   ./demo.sh --mode trained      # use artifacts/runs/<variant>/checkpoint.pt
#
# Everything after the script name is passed straight to `pdl-openarm demo`;
# run `./demo.sh --help` for the full list (variant, speed, setpoints, camera,
# --record out.gif, --headless ...).
set -euo pipefail

cd "$(dirname "$0")"

VENV="${PDL_VENV:-.venv}"
PY="$VENV/bin/python"

banner() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }

if [ ! -x "$PY" ]; then
  banner "first run: creating $VENV"
  python3 -m venv "$VENV"
  "$PY" -m pip install --quiet --upgrade pip >/dev/null 2>&1 || true
fi

if ! "$PY" - <<'EOF' >/dev/null 2>&1
import mujoco, torch, PIL, numpy, yaml
EOF
then
  banner "installing dependencies (mujoco, torch, ...) - one time, a few minutes"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PY" -e ".[dev]"
  else
    "$PY" -m pip install -e ".[dev]"
  fi
fi

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

# A window needs a GUI session; fall back to a recording instead of crashing.
if [ -z "${PDL_HEADLESS:-}" ] && [ "${1:-}" != "--help" ] && [ "${1:-}" != "-h" ]; then
  banner "starting the MuJoCo demo (press q in the window to quit)"
fi

exec "$PY" -m pdl_openarm.cli demo "$@"
