"""Pydantic v2 request/response models for the TopoBind HTTP API.

The models are deliberately thin: the request payloads carry the exact VM
program JSON (so clients can round-trip what the CLI produced), and the response
models mirror the dicts returned by the VM/compiler `to_json()` helpers.  Every
model carries examples so ``/docs`` is immediately usable.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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
]

_EXAMPLE_PROGRAM: dict[str, Any] = {
    "topobind_ir": 1,
    "group": "S3",
    "n_sites": 3,
    "answer_site": 2,
    "initial_charges": [],
    "ops": [
        {"op": "set", "args": [0, 1]},
        {"op": "alias", "args": [1, 0]},
        {"op": "alias", "args": [2, 1]},
    ],
    "metadata": {"task": "binding"},
}

_EXAMPLE_COMPILE_TEXT = "x0 = a\nx1 = x0\nx2 = x1\nQuery: x2"


class HealthResponse(BaseModel):
    """Liveness/readiness payload for ``GET /health``."""

    status: Literal["ok"] = Field(default="ok", examples=["ok"])
    version: str = Field(..., examples=["1.0.0"], description="TopoBind package version.")
    backend: str = Field(
        ...,
        examples=["rule", "ollama:qwen3.5:9b"],
        description="Resolved semantic-compiler backend identifier.",
    )


class GroupInfo(BaseModel):
    """Summary of one registered finite group (``FiniteGroup.describe``)."""

    name: str = Field(..., examples=["S3"])
    order: int = Field(..., examples=[6])
    abelian: bool = Field(..., examples=[False])
    n_conjugacy_classes: int = Field(..., examples=[3])
    identity: list[int] = Field(..., examples=[[0, 1, 2]])
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExecuteRequest(BaseModel):
    """Request body for ``POST /v1/execute``."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"program": _EXAMPLE_PROGRAM}]})

    program: dict[str, Any] = Field(
        ...,
        description="A TopoBind VM program in its JSON IR form.",
        examples=[_EXAMPLE_PROGRAM],
    )


class ExecutionResponse(BaseModel):
    """Execution outcome: answer, final state and proof certificate."""

    ok: bool = Field(..., examples=[True])
    error: str | None = Field(default=None, examples=[None])
    answer: list[int] | None = Field(
        default=None, examples=[[0, 2, 1]], description="Answer element (index tuple form)."
    )
    answer_site: int = Field(..., examples=[2])
    final_word: list[list[int]] = Field(..., examples=[[[0, 2, 1], [0, 2, 1], [0, 2, 1]]])
    final_state: dict[str, Any] = Field(..., examples=[{"word": [], "reservoir": [0, 1, 2]}])
    certificate: dict[str, Any] = Field(..., description="Machine-checkable proof certificate.")


class VerifyRequest(BaseModel):
    """Request body for ``POST /v1/verify``."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"program": _EXAMPLE_PROGRAM}]})

    program: dict[str, Any] = Field(
        ...,
        description="A TopoBind VM program in its JSON IR form.",
        examples=[_EXAMPLE_PROGRAM],
    )


class VerifyResponse(BaseModel):
    """Result of structural/static/execution certificate verification."""

    valid: bool = Field(..., examples=[True])
    problems: list[str] = Field(default_factory=list, examples=[[]])
    certificate: dict[str, Any] = Field(..., description="Certificate carried by the execution.")


class CompileRequest(BaseModel):
    """Request body for ``POST /v1/compile``."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "text": _EXAMPLE_COMPILE_TEXT,
                    "task": "binding",
                    "group": "S3",
                    "n_samples": 1,
                }
            ]
        }
    )

    text: str = Field(
        ...,
        min_length=1,
        description="Instance text: formal statements or a natural-language paraphrase.",
        examples=[_EXAMPLE_COMPILE_TEXT],
    )
    task: Literal["binding", "protected"] = Field(default="binding", examples=["binding"])
    group: str | None = Field(
        default=None, examples=["S3"], description="Finite-group registry name override."
    )
    n_samples: int | None = Field(
        default=None, ge=1, le=32, description="Self-consistency samples (majority vote)."
    )
    variables: list[str] | None = Field(
        default=None, examples=[["x0", "x1", "x2"]], description="Declared variable names."
    )
    values: list[str] | None = Field(
        default=None, examples=[["a", "b", "c", "d", "e"]], description="Declared value codebook."
    )
    temperature: float | None = Field(
        default=None, ge=0.0, le=2.0, description="Sampling temperature override."
    )


class CompileResponse(BaseModel):
    """Full compiler outcome, including the program and its certificate."""

    group: str = Field(..., examples=["S3"])
    backend: str = Field(..., examples=["rule"])
    answer: list[int] | None = Field(default=None, examples=[[0, 2, 1]])
    answer_name: str = Field(default="", examples=["a"])
    valid: bool = Field(..., examples=[True])
    problems: list[str] = Field(default_factory=list, examples=[[]])
    attempts: int = Field(..., examples=[1])
    latency_ms: float = Field(..., examples=[1.23])
    agreement: float = Field(..., ge=0.0, le=1.0, examples=[1.0])
    program: dict[str, Any] | None = Field(default=None, examples=[_EXAMPLE_PROGRAM])
    certificate: dict[str, Any] | None = Field(default=None)
    raw: str = Field(default="", description="Raw backend text (auditing/debugging).")


class ReasonResponse(BaseModel):
    """Condensed end-to-end answer for ``POST /v1/reason``."""

    answer: list[int] | None = Field(default=None, examples=[[0, 2, 1]])
    answer_name: str = Field(default="", examples=["a"])
    valid: bool = Field(..., examples=[True])
    problems: list[str] = Field(default_factory=list)
    certificate: dict[str, Any] | None = Field(default=None)
    program: dict[str, Any] | None = Field(default=None)
    latency_ms: float = Field(..., examples=[1.23])
    backend: str = Field(..., examples=["rule"])
    group: str = Field(..., examples=["S3"])
    attempts: int = Field(default=1, examples=[1])
    agreement: float = Field(default=1.0, ge=0.0, le=1.0, examples=[1.0])


class ErrorResponse(BaseModel):
    """Uniform error body returned for typed TopoBind failures."""

    detail: str = Field(..., examples=["program is structurally invalid"])
    error: str = Field(default="topobind_error", examples=["topobind_error"])
