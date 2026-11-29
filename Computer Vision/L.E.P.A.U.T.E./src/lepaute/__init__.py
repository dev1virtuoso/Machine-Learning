"""L.E.P.A.U.T.E. - Lie Equivariant Perception Algebraic Unified Transform Embedding.

Top-level package metadata plus the development CLI entry point.  The full
framework lives in the repository's ``main/`` directory; :func:`main` launches
that pipeline through ``runpy`` so ``uv run lepaute`` works from a source
checkout without duplicating the command-line handling here.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

__version__ = "2.0.0"
__all__ = ["__version__", "main"]


def _framework_dir() -> Path | None:
    """Return the repository ``main/`` directory when running from a checkout."""
    here = Path(__file__).resolve()
    candidates = [
        # <repo>/src/lepaute/__init__.py  ->  <repo>/main
        here.parents[2] / "main",
        # Fallback for flattened layouts where the package sits next to main/
        here.parent / "main",
    ]
    for candidate in candidates:
        if (candidate / "main.py").is_file():
            return candidate
    return None


def main(argv: list[str] | None = None) -> None:
    """Launch the standard Python pipeline (development checkout only)."""
    framework_dir = _framework_dir()
    if framework_dir is None:
        raise SystemExit(
            "The 'main/' directory was not found next to the installed package. "
            "Run the pipeline from a source checkout: "
            "cd 'main' && python main.py --help"
        )
    if argv is not None:
        sys.argv = [str(framework_dir / "main.py"), *argv]
    sys.path.insert(0, str(framework_dir))
    os.chdir(framework_dir)
    runpy.run_path(str(framework_dir / "main.py"), run_name="__main__")
