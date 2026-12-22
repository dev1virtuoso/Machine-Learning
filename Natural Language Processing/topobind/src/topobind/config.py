"""Runtime configuration for TopoBind deployments.

Every setting can be overridden by an environment variable with the
``TOPOBIND_`` prefix.  The dataclass is intentionally immutable-ish and has no
process-global mutable state: :meth:`Settings.from_env` builds a fresh snapshot
and :func:`default_settings` returns another one.  Code that needs a cached
configuration (the HTTP server, the CLI) owns that cache itself.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["Settings", "default_settings", "ENV_PREFIX"]

ENV_PREFIX = "TOPOBIND_"

_DEFAULTS: dict[str, Any] = {
    "group": "S3",
    "llm_backend": "auto",
    "ollama_model": "qwen3.5:9b",
    "ollama_url": "http://127.0.0.1:11434",
    "openai_base": "",
    "openai_model": "",
    "openai_key": "",
    "hf_model": "Qwen/Qwen2.5-1.5B-Instruct",
    "device": "",
    "host": "127.0.0.1",
    "port": 8000,
    "max_repairs": 2,
    "samples": 1,
    "cache_dir": "",
}


@dataclass
class Settings:
    """A complete, environment-resolved configuration snapshot.

    Attributes
    ----------
    group:
        Default finite group for tasks and demos (registry name such as ``S3``).
    llm_backend:
        Backend selector: ``auto``, ``rule``, ``ollama``, ``openai`` or ``hf``.
    ollama_model:
        Ollama model tag used by :class:`~topobind.llm.backends.OllamaBackend`.
    ollama_url:
        Base URL of the Ollama HTTP server.
    openai_base:
        Base URL of an OpenAI-compatible ``/v1`` endpoint (vLLM, DashScope, ...).
    openai_model:
        Model name sent to the OpenAI-compatible endpoint.
    openai_key:
        Optional bearer token for the OpenAI-compatible endpoint.
    hf_model:
        Hugging Face model id for the local transformers backend.
    device:
        Torch device hint for the HF backend (``cpu``, ``mps``, ``cuda``).
    host:
        Bind address used by the CLI ``serve`` command.
    port:
        Bind port used by the CLI ``serve`` command.
    max_repairs:
        Maximum number of repair rounds in the semantic compiler.
    samples:
        Default number of self-consistency samples per compile.
    cache_dir:
        Directory used for optional on-disk artefacts (empty = no caching).
    """

    group: str = _DEFAULTS["group"]
    llm_backend: str = _DEFAULTS["llm_backend"]
    ollama_model: str = _DEFAULTS["ollama_model"]
    ollama_url: str = _DEFAULTS["ollama_url"]
    openai_base: str = _DEFAULTS["openai_base"]
    openai_model: str = _DEFAULTS["openai_model"]
    openai_key: str = _DEFAULTS["openai_key"]
    hf_model: str = _DEFAULTS["hf_model"]
    device: str = _DEFAULTS["device"]
    host: str = _DEFAULTS["host"]
    port: int = _DEFAULTS["port"]
    max_repairs: int = _DEFAULTS["max_repairs"]
    samples: int = _DEFAULTS["samples"]
    cache_dir: str = _DEFAULTS["cache_dir"]
    extra: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------ factories
    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build a :class:`Settings` instance from ``TOPOBIND_*`` variables.

        Unknown ``TOPOBIND_*`` variables are preserved in :attr:`extra` so that
        forward-compatible deployments can inspect them without failing.
        Invalid integer values raise :class:`ValueError` instead of being
        silently ignored.
        """
        source = os.environ if env is None else env
        known = {
            "group": "GROUP",
            "llm_backend": "LLM_BACKEND",
            "ollama_model": "OLLAMA_MODEL",
            "ollama_url": "OLLAMA_URL",
            "openai_base": "OPENAI_BASE",
            "openai_model": "OPENAI_MODEL",
            "openai_key": "OPENAI_KEY",
            "hf_model": "HF_MODEL",
            "device": "DEVICE",
            "host": "HOST",
            "port": "PORT",
            "max_repairs": "MAX_REPAIRS",
            "samples": "SAMPLES",
            "cache_dir": "CACHE_DIR",
        }
        values: dict[str, Any] = {}
        consumed: set[str] = set()
        for attr, suffix in known.items():
            key = f"{ENV_PREFIX}{suffix}"
            consumed.add(key)
            raw = source.get(key)
            if raw is None or raw == "":
                continue
            if attr in ("port", "max_repairs", "samples"):
                values[attr] = _parse_int(key, raw)
            else:
                values[attr] = raw
        extra = {
            key: value
            for key, value in source.items()
            if key.startswith(ENV_PREFIX) and key not in consumed
        }
        return cls(**values, extra=extra)

    # ------------------------------------------------------------------ helpers
    def with_overrides(self, **kwargs: Any) -> Settings:
        """Return a copy with the given fields replaced.

        Unknown keyword arguments raise :class:`TypeError`, which keeps typos in
        call sites visible instead of silently ignored.
        """
        unknown = set(kwargs) - set(self.to_dict())
        if unknown:
            raise TypeError(f"unknown Settings field(s): {sorted(unknown)}")
        payload = self.to_dict()
        payload.update(kwargs)
        payload.pop("extra", None)
        return Settings(**payload, extra=dict(self.extra))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation (all fields, ``extra`` included)."""
        data = asdict(self)
        data["extra"] = dict(self.extra)
        return data

    def backend_kwargs(self) -> dict[str, Any]:
        """Keyword arguments used to build the configured backend.

        Kept on the settings object so the CLI and the server share one
        resolution path instead of each re-reading environment variables.
        """
        return {
            "backend": self.llm_backend,
            "ollama_url": self.ollama_url,
            "ollama_model": self.ollama_model,
            "openai_base": self.openai_base,
            "openai_model": self.openai_model,
            "openai_key": self.openai_key,
            "hf_model": self.hf_model,
            "device": self.device,
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Settings(group={self.group!r}, llm_backend={self.llm_backend!r}, "
            f"ollama_model={self.ollama_model!r}, host={self.host!r}, port={self.port})"
        )


def _parse_int(key: str, raw: str) -> int:
    """Parse an integer environment variable, raising a descriptive error."""
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"environment variable {key}={raw!r} is not an integer") from exc


def default_settings() -> Settings:
    """Return a fresh :class:`Settings` resolved from the current environment."""
    return Settings.from_env()
