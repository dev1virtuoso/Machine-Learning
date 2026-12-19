"""Runtime layer: configuration, CLI, HTTP guard server and diagnostics.

Public API
----------
:class:`RuntimeConfig`
    Declarative configuration shared by the CLI, the server and deploys.
:func:`create_app`
    Build the FastAPI guard server (requires the ``server`` extras).
:func:`main`
    CLI entry point (``sheafscope`` / ``python -m sheafscope``).
:func:`run_doctor`
    Collect (and optionally render) an installation health report.

Importing this package is deliberately cheap and dependency-light: FastAPI,
torch and the analysis pipeline are only imported when the corresponding
feature is actually used.  ``main`` and ``create_app`` are lazy re-exports so
that ``python -m sheafscope.runtime.cli`` does not import the CLI twice.
"""

from __future__ import annotations

from sheafscope.runtime.config import RuntimeConfig, configure_logging
from sheafscope.runtime.doctor import render_doctor, run_doctor

__all__ = [
    "RuntimeConfig",
    "configure_logging",
    "create_app",
    "main",
    "render_doctor",
    "run_doctor",
]


def __getattr__(name: str):
    if name == "main":
        from sheafscope.runtime.cli import main

        return main
    if name == "create_app":
        from sheafscope.runtime.server import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
