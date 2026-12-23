"""Backend abstraction: audio in, concept logits out.

A backend owns a frozen audio-text model and exposes exactly the quantities the
geometry needs:

* ``concept_logits(clips)`` -- raw scores ``f(audio, concept)`` whose softmax is
  the model's conditional concept distribution;
* ``anchor_logits()`` -- scores of each concept's *semantic neighbourhood*
  (text-only), used as zero-shot anchors;
* ``embed_audio`` / ``embed_text`` -- Euclidean baselines and diagnostics.

Temperature/calibration is applied by :class:`frad.models.concept_model.ConceptModel`,
not by backends, so the geometry layer sees one consistent object.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import ClassVar, Sequence

import numpy as np

from ...config import BackendConfig
from ...errors import BackendNotAvailableError
from ...types import AudioClip

__all__ = ["BackendInfo", "AudioConceptBackend", "resolve_device", "normalise_rows"]


def normalise_rows(array: np.ndarray) -> np.ndarray:
    """L2-normalise every row (zero rows are returned unchanged)."""
    array = np.asarray(array, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return array / norms


def resolve_device(requested: str) -> str:
    """Resolve ``auto`` to the best available torch device."""
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:  # pragma: no cover - torch optional
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class BackendInfo:
    """Serialisable description of a loaded backend."""

    name: str
    model_id: str | None
    device: str
    dtype: str
    embedding_dim: int | None
    n_concepts: int | None
    loaded: bool
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "model_id": self.model_id,
            "device": self.device,
            "dtype": self.dtype,
            "embedding_dim": self.embedding_dim,
            "n_concepts": self.n_concepts,
            "loaded": self.loaded,
            **self.extra,
        }


class AudioConceptBackend(abc.ABC):
    """Abstract frozen audio-text model used to induce the statistical manifold."""

    name: ClassVar[str] = "base"
    #: Temperature that reproduces the model's native logit scaling.
    default_temperature: float = 1.0

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self.device = config.device
        self._loaded = False
        self._concepts = None
        self._concept_fingerprint: str | None = None

    # ------------------------------------------------------------- lifecycle
    @classmethod
    @abc.abstractmethod
    def is_available(cls) -> tuple[bool, str]:
        """Return ``(available, reason)`` without importing heavy dependencies if possible."""

    @abc.abstractmethod
    def load(self) -> None:
        """Load model weights; idempotent."""

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def clear_cache(self) -> None:
        """Drop backend-level caches (used by latency benchmarks)."""
        return None

    def close(self) -> None:
        """Release model resources (best effort)."""
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------- concepts
    @abc.abstractmethod
    def prepare_concepts(self, concepts) -> None:
        """Precompute concept-side tensors (text embeddings, token ids, centroids)."""

    def ensure_concepts(self, concepts) -> None:
        if self._concepts is None or self._concept_fingerprint != concepts.fingerprint():
            self.prepare_concepts(concepts)
        self._concepts = concepts
        self._concept_fingerprint = concepts.fingerprint()

    @property
    def n_concepts(self) -> int:
        if self._concepts is None:
            raise BackendNotAvailableError("concepts have not been prepared; call prepare_concepts()")
        return len(self._concepts)

    # -------------------------------------------------------------- compute
    @abc.abstractmethod
    def embed_audio(self, clips: Sequence[AudioClip]) -> np.ndarray:
        """Audio embeddings ``(N, d)``; used for embedding-space baselines."""

    def embed_text(self, texts: Sequence[str]) -> np.ndarray | None:
        """Text embeddings ``(N, d)`` when the model has a shared text space."""
        return None

    def concept_embeddings(self) -> np.ndarray | None:
        """Concept-side embeddings ``(C, d)`` for an embedding-space baseline."""
        return None

    @abc.abstractmethod
    def concept_logits(self, clips: Sequence[AudioClip]) -> np.ndarray:
        """Raw concept scores ``(N, C)``; softmax over C is ``p(c | audio)``."""

    @abc.abstractmethod
    def anchor_logits(self) -> np.ndarray:
        """Concept-neighbourhood scores ``(C, C)`` from text-only prompts."""

    def info(self) -> BackendInfo:
        return BackendInfo(
            name=self.name,
            model_id=self.config.model_id,
            device=self.device,
            dtype=self.config.dtype,
            embedding_dim=getattr(self, "embedding_dim", None),
            n_concepts=len(self._concepts) if self._concepts is not None else None,
            loaded=self._loaded,
        )

    # ------------------------------------------------------------- helpers
    def _prepare_clip(self, clip: AudioClip) -> AudioClip:
        """Resample and trim to the backend's expected input."""
        sr = self.config.target_sample_rate
        prepared = clip.resample(sr) if clip.sample_rate != sr else clip
        return prepared.pad_or_trim(self.config.max_audio_seconds)

    def _check_loaded(self) -> None:
        if not self._loaded:
            raise BackendNotAvailableError(f"backend {self.name!r} is not loaded; call load() first")
