#!/usr/bin/env bash
# L.E.P.A.U.T.E. acceptance gate.
# Builds the shared C core (Lie-group + real-geometry kernels), the MCU
# static-memory target, and runs every unit-test suite on both deployment paths.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

echo "==> [1/4] C core build"
cmake -S core -B core/build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build core/build -j4

echo "==> [2/4] C core unit tests (SE(3) + real geometry)"
(cd core/build && ctest --output-on-failure)

echo "==> [3/4] MCU static-memory build + unit tests"
cmake -S mcu -B mcu/build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build mcu/build -j4
(cd mcu/build && ctest --output-on-failure)
./mcu/build/lepaute_mcu

echo "==> [4/4] Python standard layer unit tests"
(cd main && "$PY" -m unittest test_module.py test_real_geometry.py test_real_nets.py test_integration.py)

echo "==> All L.E.P.A.U.T.E. acceptance gates passed."
