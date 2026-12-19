"""Allow ``python -m sheafscope`` to dispatch to the CLI."""

from __future__ import annotations

from sheafscope.runtime.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
