"""FastAPI application for TopoBind.

The app is intentionally stateless: :func:`create_app` builds a fresh instance
with its own settings snapshot and its own (lazily resolved) LLM backend.  The
module-level ``app`` exists only as a uvicorn factory target for production
containers, and it performs no network I/O at import time.

Endpoints
---------
``GET  /health``      liveness + resolved backend name
``GET  /v1/groups``   registered finite groups with their invariants
``POST /v1/execute``  execute a VM program, return answer + certificate
``POST /v1/verify``   structurally/execution-verify a VM program
``POST /v1/compile``  natural language -> certified program
``POST /v1/reason``   natural language -> condensed answer + certificate
"""

from __future__ import annotations

import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .. import __version__
from ..config import Settings, default_settings
from ..errors import BackendError, GroupError, ProgramError, TopoBindError
from ..groups.families import available_groups, get_group
from ..llm.backends import LLMBackend, default_backend
from ..llm.compiler import SemanticCompiler
from ..llm.verifier import Verifier
from ..vm import Program, execute
from ..vm.executor import ExecutionResult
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

__all__ = ["app", "create_app"]

_LOCALHOST_ORIGIN = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"
_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Malformed request or invalid program"},
    503: {"model": ErrorResponse, "description": "LLM backend unavailable"},
}


def _program_from_payload(payload: dict[str, Any]) -> Program:
    """Decode a VM program from its JSON payload, mapping errors to HTTP 400."""
    try:
        return Program.from_json(payload)
    except ProgramError as exc:
        raise HTTPException(status_code=400, detail=f"invalid program: {exc}") from exc


def _group_for(program: Program) -> Any:
    """Resolve a program's group, mapping registry errors to HTTP 400."""
    try:
        return get_group(program.group_name)
    except GroupError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _execute(program: Program) -> ExecutionResult:
    """Execute with a per-step ledger for an auditable certificate."""
    group = _group_for(program)
    return execute(program, group, collect_ledger=True)


def create_app(backend: LLMBackend | None = None) -> FastAPI:
    """Build a FastAPI application around an optional explicit backend.

    Parameters
    ----------
    backend:
        Backend to use for every request.  When ``None``, the environment-
        configured default is resolved lazily on the first request that needs a
        model (so an unreachable Ollama server never breaks import or startup).
    """
    settings: Settings = default_settings()
    application = FastAPI(
        title="TopoBind",
        version=__version__,
        description=(
            "Discrete topological-phase reasoning: natural language is compiled to "
            "exact finite-gauge register programs, executed deterministically, and "
            "returned with a machine-checkable conservation certificate."
        ),
        contact={"name": "TopoBind contributors"},
        license_info={"name": "Apache-2.0"},
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=_LOCALHOST_ORIGIN,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    lock = threading.Lock()
    verifier = Verifier()
    application.state.settings = settings
    application.state.backend = backend
    application.state.backend_lock = lock

    def resolve_backend() -> LLMBackend:
        """Return the configured backend, creating it at most once."""
        if application.state.backend is None:
            with lock:
                if application.state.backend is None:
                    application.state.backend = default_backend()
        return application.state.backend

    # ------------------------------------------------------------------ errors
    @application.exception_handler(TopoBindError)
    async def _topobind_error_handler(request: Request, exc: TopoBindError) -> JSONResponse:
        """Map typed domain failures to 400/503 instead of leaking 500s."""
        status_code = 503 if isinstance(exc, BackendError) else 400
        error = "backend_unavailable" if isinstance(exc, BackendError) else type(exc).__name__
        return JSONResponse(status_code=status_code, content={"detail": str(exc), "error": error})

    # ------------------------------------------------------------------ endpoints
    @application.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        """Tiny discovery payload."""
        return {
            "name": "topobind",
            "version": __version__,
            "docs": "/docs",
            "endpoints": [
                "/health",
                "/v1/groups",
                "/v1/execute",
                "/v1/verify",
                "/v1/compile",
                "/v1/reason",
            ],
        }

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["meta"],
        summary="Liveness probe and resolved backend identifier",
    )
    def health() -> HealthResponse:
        """Report service health and which semantic backend is active."""
        return HealthResponse(status="ok", version=__version__, backend=resolve_backend().name())

    @application.get(
        "/v1/groups",
        response_model=list[GroupInfo],
        tags=["algebra"],
        summary="List registered finite groups",
    )
    def groups() -> list[GroupInfo]:
        """Describe every group in the registry (order, abelian flag, classes)."""
        return [GroupInfo(**get_group(name).describe()) for name in available_groups()]

    @application.post(
        "/v1/execute",
        response_model=ExecutionResponse,
        responses=_ERROR_RESPONSES,
        tags=["vm"],
        summary="Execute a VM program and return its answer + certificate",
    )
    def execute_program(request: ExecuteRequest) -> ExecutionResponse:
        """Execute the program exactly; the certificate is included in the reply."""
        program = _program_from_payload(request.program)
        result = _execute(program)
        return ExecutionResponse(**_json_safe(result.to_json(_group_for(program))))

    @application.post(
        "/v1/verify",
        response_model=VerifyResponse,
        responses=_ERROR_RESPONSES,
        tags=["vm"],
        summary="Verify a VM program structurally, statically and by execution",
    )
    def verify_program(request: VerifyRequest) -> VerifyResponse:
        """Check the program and its certificate; never trusts the client."""
        program = _program_from_payload(request.program)
        group = _group_for(program)
        valid, problems = verifier.check(program, group)
        result = execute(program, group, collect_ledger=True)
        return VerifyResponse(
            valid=valid,
            problems=list(problems),
            certificate=_json_safe(result.certificate.to_json(group)),
        )

    @application.post(
        "/v1/compile",
        response_model=CompileResponse,
        responses=_ERROR_RESPONSES,
        tags=["semantic"],
        summary="Compile text to a certified VM program",
    )
    def compile_text(request: CompileRequest) -> CompileResponse:
        """Run the full semantic pipeline (backend + repair loop + certificate)."""
        group_name = request.group or settings.group
        try:
            get_group(group_name)  # fail fast with a 400 on an unknown group name
        except GroupError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        compiler = SemanticCompiler(
            backend=resolve_backend(),
            group_name=group_name,
            max_repairs=settings.max_repairs,
            n_samples=request.n_samples or settings.samples,
            temperature=0.0 if request.temperature is None else request.temperature,
        )
        result = compiler.compile(
            request.text,
            task=request.task,
            variables=request.variables,
            values=request.values,
        )
        return CompileResponse(**_json_safe(result.to_dict()))

    @application.post(
        "/v1/reason",
        response_model=ReasonResponse,
        responses=_ERROR_RESPONSES,
        tags=["semantic"],
        summary="Answer a natural-language instance with a certificate",
    )
    def reason(request: CompileRequest) -> ReasonResponse:
        """Compile and return the condensed answer + certificate verdict."""
        group_name = request.group or settings.group
        try:
            get_group(group_name)
        except GroupError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        compiler = SemanticCompiler(
            backend=resolve_backend(),
            group_name=group_name,
            max_repairs=settings.max_repairs,
            n_samples=request.n_samples or settings.samples,
            temperature=0.0 if request.temperature is None else request.temperature,
        )
        result = compiler.compile(
            request.text,
            task=request.task,
            variables=request.variables,
            values=request.values,
        )
        payload = _json_safe(result.to_dict())
        return ReasonResponse(
            answer=payload["answer"],
            answer_name=payload["answer_name"],
            valid=payload["valid"],
            problems=payload["problems"],
            certificate=payload["certificate"],
            program=payload["program"],
            latency_ms=payload["latency_ms"],
            backend=payload["backend"],
            group=payload["group"],
            attempts=payload["attempts"],
            agreement=payload["agreement"],
        )

    return application


def _json_safe(value: Any) -> Any:
    """Recursively convert tuples to lists so Pydantic sees plain JSON types."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


#: Default ASGI application used by ``uvicorn topobind.server.app:app``.
app: FastAPI = create_app()


if __name__ == "__main__":  # pragma: no cover - entry point
    import uvicorn

    _settings = default_settings()
    uvicorn.run("topobind.server.app:app", host=_settings.host, port=_settings.port)
