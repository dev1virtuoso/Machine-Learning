"""Semantic compiler layer: LLM backends, prompts, verification, compilation.

The public surface is intentionally small:

* :func:`~topobind.llm.backends.default_backend` — environment-driven backend;
* :class:`~topobind.llm.backends.RuleBackend` — deterministic offline compiler;
* :class:`~topobind.llm.compiler.SemanticCompiler` — natural language to a
  certified exact program;
* :class:`~topobind.llm.verifier.Verifier` — the model-output trust boundary.
"""

from __future__ import annotations

from .backends import (
    HFBackend,
    LLMBackend,
    MockBackend,
    OllamaBackend,
    OpenAICompatBackend,
    RuleBackend,
    default_backend,
    make_backend,
    strip_thinking,
)
from .compiler import CompileResult, SemanticCompiler
from .prompts import (
    INSTANCE_BEGIN,
    INSTANCE_END,
    JSON_SCHEMA_HINT,
    SYSTEM_PROMPT,
    build_compile_messages,
    build_repair_messages,
)
from .verifier import Verifier

__all__ = [
    "HFBackend",
    "INSTANCE_BEGIN",
    "INSTANCE_END",
    "JSON_SCHEMA_HINT",
    "LLMBackend",
    "MockBackend",
    "OllamaBackend",
    "OpenAICompatBackend",
    "RuleBackend",
    "SYSTEM_PROMPT",
    "CompileResult",
    "SemanticCompiler",
    "Verifier",
    "build_compile_messages",
    "build_repair_messages",
    "default_backend",
    "make_backend",
    "strip_thinking",
]
