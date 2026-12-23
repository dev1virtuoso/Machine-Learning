#!/usr/bin/env bash
# Reproduce the FRAD demo and the complete test suite, writing a results bundle.
#
#   bash scripts/run_all.sh
#   RESULTS_DIR=results/my-run bash scripts/run_all.sh
#
# The bundle contains:
#   summary.txt   environment + outcome of the run
#   demo.json     experiment-1 verdict/artifacts from `frad demo`
#   demo.md       human-readable experiment report
#   demo_trials.csv
#   pytest.log    full test-suite log
#   pytest.xml    JUnit report (machine-readable)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="python3"
fi
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

RESULTS_DIR="${RESULTS_DIR:-$ROOT_DIR/results/run_all}"
mkdir -p "$RESULTS_DIR"

{
    echo "FRAD reproducibility run"
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "python: $("$PYTHON" --version 2>&1)"
    echo "root: $ROOT_DIR"
    echo "results_dir: $RESULTS_DIR"
} | tee "$RESULTS_DIR/summary.txt"

echo "==> [1/2] demo (synthetic backend, no downloads)"
"$PYTHON" -m frad demo --config configs/default.yaml --out "$RESULTS_DIR" 2>&1 \
    | tee "$RESULTS_DIR/demo.log"

echo "==> [2/2] full test suite"
set +e
"$PYTHON" -m pytest tests -q --junitxml="$RESULTS_DIR/pytest.xml" 2>&1 \
    | tee "$RESULTS_DIR/pytest.log"
pytest_status="${PIPESTATUS[0]}"
set -e

{
    echo ""
    echo "outcome:"
    echo "  demo: ok"
    if [[ "$pytest_status" -eq 0 ]]; then
        echo "  pytest: ok"
    else
        echo "  pytest: FAILED (exit ${pytest_status})"
    fi
    echo ""
    echo "artifacts:"
    find "$RESULTS_DIR" -maxdepth 1 -type f -print | sort | sed "s|$ROOT_DIR/||"
} | tee -a "$RESULTS_DIR/summary.txt"

if [[ "$pytest_status" -ne 0 ]]; then
    echo "error: test suite failed (exit ${pytest_status}); see $RESULTS_DIR/pytest.log" >&2
    exit "$pytest_status"
fi

echo "==> results written to $RESULTS_DIR"
