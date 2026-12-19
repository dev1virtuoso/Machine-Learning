"""Model backends.

Public API
----------
:class:`Backend`
    The protocol every backend implements.
:func:`load_backend`
    Factory: ``load_backend("hf", model="Qwen/Qwen2.5-1.5B-Instruct")``.

Built-in backends
-----------------
``hf``
    Local Hugging Face causal LM (Qwen2.5/Qwen3, Phi-3, Llama, Gemma, ...) with
    hidden-state and next-token-distribution access.  Requires the ``hf`` extra.
``openai``
    Any OpenAI-compatible HTTP endpoint (vLLM, Ollama, LM Studio, llama.cpp
    server, TGI).  Distribution access via ``logprobs``; no hidden states.
``synthetic``
    Deterministic, model-free backend used by the test suite, CI and the
    ``sheafscope doctor --demo`` smoke test.  It is *not* a semantic model and
    must never be used to claim empirical results.
"""

from __future__ import annotations

from sheafscope.backends.base import (
    Backend,
    BackendInfo,
    available_backends,
    backend_from_spec,
    load_backend,
    register_backend,
)

__all__ = [
    "Backend",
    "BackendInfo",
    "available_backends",
    "backend_from_spec",
    "load_backend",
    "register_backend",
]
