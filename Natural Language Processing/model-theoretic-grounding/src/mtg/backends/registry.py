"""Backend construction from configuration dictionaries."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from .base import Backend, BackendUnavailable
from .hash import HashBackend

logger = logging.getLogger(__name__)


def build_backend(spec: Optional[Mapping[str, Any]] = None) -> Backend:
    """Create a backend from a config mapping.

    ``{"kind": "hash"}`` always works.  ``{"kind": "qwen", ...}`` loads a real
    model.  ``{"kind": "auto"}`` tries Qwen and falls back to the hash backend
    with a warning, which keeps demos and CI running in offline environments.
    """
    spec = dict(spec or {})
    kind = str(spec.pop("kind", "auto")).lower()
    if kind == "hash":
        return HashBackend(**spec)
    if kind in ("qwen", "hf", "transformers"):
        from .qwen import QwenBackend

        spec.pop("kind", None)
        spec.pop("fallback", None)
        return QwenBackend(**spec)
    if kind == "auto":
        try:
            from .qwen import QwenBackend

            kwargs = {k: v for k, v in spec.items() if k != "kind"}
            return QwenBackend(**kwargs)
        except BackendUnavailable as exc:
            logger.warning("Qwen backend unavailable (%s); using hash backend", exc)
            fallback = spec.get("fallback", {}) or {}
            return HashBackend(**{k: v for k, v in fallback.items() if k != "kind"})
    raise BackendUnavailable(f"unknown backend kind {kind!r}")


def load_backend(spec: Optional[Mapping[str, Any]] = None) -> Backend:
    """Alias kept for symmetry with the other loaders."""
    return build_backend(spec)
