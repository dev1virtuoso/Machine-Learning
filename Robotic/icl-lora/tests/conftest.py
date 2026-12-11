"""Make the ``src`` layout importable when the package is not pip-installed.

The repository intentionally keeps ``icl_lora`` under ``src/``; CI and the
docker image install it, but a plain ``pytest`` from a checkout should work too.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
