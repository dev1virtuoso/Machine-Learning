"""Backend protocol: the only place SheafScope touches a model.

A backend exposes up to four capabilities:

``generate``
    Sample completions.  Always required.
``hidden_states``
    Token-aligned hidden states for one text.  Required by the *linear* layer.
``distribution``
    A next-token distribution at a probe position.  Required by the
    *statistical* layer.
``embed``
    Sentence embeddings.  Used for claim alignment and graph construction.

Remote OpenAI-compatible endpoints typically expose ``generate``, ``embed`` and
``distribution`` (via ``logprobs``) but not ``hidden_states``; SheafScope then
degrades gracefully and reports which layers were active.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from sheafscope.core.errors import CapabilityError
from sheafscope.core.types import Generation, HiddenStateBatch
from sheafscope.geometry.fisher import SparseDistribution

CAPABILITIES = frozenset({"generate", "hidden_states", "distribution", "embed", "tokenize"})


@dataclass(frozen=True)
class BackendInfo:
    """Immutable description of a loaded backend."""

    name: str
    model: str
    device: str = "cpu"
    dtype: str = "float32"
    hidden_dim: int | None = None
    n_layers: int | None = None
    vocab_size: int | None = None
    max_context: int | None = None
    capabilities: frozenset[str] = field(default_factory=lambda: frozenset({"generate"}))
    extra: Mapping[str, Any] = field(default_factory=dict)

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def require(self, capability: str) -> None:
        if not self.supports(capability):
            raise CapabilityError(
                f"backend {self.name!r} ({self.model}) does not support {capability!r}; "
                f"available: {sorted(self.capabilities)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "device": self.device,
            "dtype": self.dtype,
            "hidden_dim": self.hidden_dim,
            "n_layers": self.n_layers,
            "vocab_size": self.vocab_size,
            "max_context": self.max_context,
            "capabilities": sorted(self.capabilities),
            "extra": dict(self.extra),
        }


class Backend(abc.ABC):
    """Abstract model backend.

    Subclasses must set :attr:`info` before returning from ``__init__``.  All
    array-returning methods return numpy arrays (never framework tensors) so the
    analytical layers are framework-agnostic and testable without torch.
    """

    info: BackendInfo

    # ------------------------------------------------------------------ required
    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        n: int = 1,
        stop: Sequence[str] | None = None,
        seed: int | None = None,
        system: str | None = None,
    ) -> list[Generation]:
        """Return ``n`` completions for ``prompt``.

        ``temperature == 0`` means greedy decoding and must be deterministic.
        Implementations must respect ``seed`` when given.
        """

    # -------------------------------------------------------------- optional-ish
    def hidden_states(
        self,
        text: str,
        *,
        layers: Sequence[int] | None = None,
        system: str | None = None,
    ) -> HiddenStateBatch:
        """Token-aligned hidden states, shape ``(T, H)`` per layer."""
        self.info.require("hidden_states")
        raise NotImplementedError  # pragma: no cover - abstract-ish

    def next_token_distribution(
        self, prompt: str, *, top_k: int = 64, system: str | None = None
    ) -> SparseDistribution:
        """Distribution over the next token after ``prompt``."""
        self.info.require("distribution")
        raise NotImplementedError  # pragma: no cover - abstract-ish

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a batch of texts into a shared Euclidean space."""
        self.info.require("embed")
        raise NotImplementedError  # pragma: no cover - abstract-ish

    def tokenize(self, text: str, *, with_offsets: bool = False):
        """Token ids, optionally with ``(T, 2)`` character offsets."""
        self.info.require("tokenize")
        raise NotImplementedError  # pragma: no cover - abstract-ish

    # ------------------------------------------------------------------ helpers
    def count_tokens(self, text: str) -> int:
        if self.info.supports("tokenize"):
            return len(self.tokenize(text))
        return max(1, len(text) // 4)

    def default_layers(self) -> list[int]:
        """Layers the linear layer should probe by default.

        Uses three points in the middle-to-late band where semantic abstraction
        is highest and next-token prediction is already formed: 55%, 70%, 85% of
        depth.  These are the layers used by the published probing literature on
        instruction-tuned models and are deliberately *not* tuned per model.
        """
        n = self.info.n_layers or 24
        return sorted({max(1, int(round(n * f))) for f in (0.55, 0.70, 0.85)})

    def close(self) -> None:
        """Release model memory.  Idempotent."""

    def __enter__(self) -> "Backend":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        info = getattr(self, "info", None)
        return f"{type(self).__name__}(model={getattr(info, 'model', '?')!r})"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_REGISTRY: dict[str, str] = {
    "hf": "sheafscope.backends.hf:HFBackend",
    "transformers": "sheafscope.backends.hf:HFBackend",
    "openai": "sheafscope.backends.openai_compat:OpenAICompatBackend",
    "openai-compat": "sheafscope.backends.openai_compat:OpenAICompatBackend",
    "synthetic": "sheafscope.backends.synthetic:SyntheticBackend",
    "mock": "sheafscope.backends.synthetic:SyntheticBackend",
}


def available_backends() -> list[str]:
    """Registered backend names."""
    return sorted(_REGISTRY)


def register_backend(name: str, target: str) -> None:
    """Register a backend under ``name``; ``target`` is ``"module:attribute"``."""
    if ":" not in target:
        raise ValueError("target must look like 'package.module:ClassName'")
    _REGISTRY[name.lower()] = target


def _import_target(target: str):
    module_name, _, attr = target.partition(":")
    import importlib

    module = importlib.import_module(module_name)
    try:
        return getattr(module, attr)
    except AttributeError as exc:  # pragma: no cover - defensive
        raise ImportError(f"{module_name!r} has no attribute {attr!r}") from exc


def load_backend(name: str = "auto", **kwargs: Any) -> Backend:
    """Instantiate a backend by name.

    ``name="auto"`` picks the best available option in this order: a local
    Hugging Face model (if torch + transformers are installed and the requested
    model is present), then a synthetic backend for dry runs.

    Examples
    --------
    >>> load_backend("hf", model="Qwen/Qwen2.5-1.5B-Instruct", device="auto")
    >>> load_backend("openai", base_url="http://localhost:11434/v1", model="qwen2.5")
    """
    key = (name or "auto").lower()
    if key == "auto":
        key = "hf"
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception:
            key = "synthetic"
    if key not in _REGISTRY:
        raise ValueError(
            f"unknown backend {name!r}; available: {', '.join(available_backends())}"
        )
    cls = _import_target(_REGISTRY[key])
    return cls(**kwargs)


def backend_from_spec(spec: Mapping[str, Any]) -> Backend:
    """Build a backend from a declarative spec (used by the server config)."""
    spec = dict(spec)
    name = spec.pop("name", "auto")
    return load_backend(name, **spec)
