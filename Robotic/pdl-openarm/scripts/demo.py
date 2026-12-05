"""Live MuJoCo demo.

    python scripts/demo.py               # auto: trained checkpoint, else train live
    python scripts/demo.py --mode train  # train on screen, then demo the result

Same as ``./demo.sh`` / ``pdl-openarm demo`` (see docs/DEMO.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdl_openarm.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo", *sys.argv[1:]]))
