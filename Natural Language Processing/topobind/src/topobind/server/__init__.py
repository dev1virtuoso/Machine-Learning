"""HTTP API for TopoBind (FastAPI).

Importing :mod:`topobind.server` is cheap: the ASGI application is built at
import time (no network), and the LLM backend is only resolved on the first
request that needs one.  The ASGI object itself lives in
:mod:`topobind.server.app` as ``app`` (the uvicorn target); this package exports
it as ``asgi_app`` so that the submodule name is never shadowed.
"""

from __future__ import annotations

from .app import app as asgi_app
from .app import create_app
from .schemas import (
    CompileRequest,
    CompileResponse,
    ErrorResponse,
    ExecuteRequest,
    ExecutionResponse,
    GroupInfo,
    HealthResponse,
    ReasonResponse,
    VerifyRequest,
    VerifyResponse,
)

__all__ = [
    "CompileRequest",
    "CompileResponse",
    "ErrorResponse",
    "ExecuteRequest",
    "ExecutionResponse",
    "GroupInfo",
    "HealthResponse",
    "ReasonResponse",
    "VerifyRequest",
    "VerifyResponse",
    "asgi_app",
    "create_app",
]
