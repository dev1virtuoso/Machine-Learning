"""Deterministic synthetic backend.

Purpose
-------
Run the *entire* measurement pipeline -- including experiment 1 -- on any
machine, in <1 s, with no model download.  It simulates a frozen audio encoder
with a known concept geometry: every concept owns a Gaussian cluster in
``R^d``, and the predictive distribution is a softmax over negative squared
distances.  The resulting statistical manifold is curved, so geodesic and
chordal association rankings genuinely differ; this backend is therefore also
the reference implementation used by the test-suite.

It is **not** a semantic audio model: clip content is only used to derive a
deterministic fallback embedding for unlabelled clips.  Use CLAP or Qwen2-Audio
for real audio semantics.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ...config import BackendConfig
from ...types import AudioClip
from ...utils import stable_hash
from .base import AudioConceptBackend, BackendInfo

__all__ = ["SyntheticBackend"]


class SyntheticBackend(AudioConceptBackend):
    """Simulated encoder with concept clusters and an RBF concept head."""

    name = "synthetic"
    default_temperature = 1.0

    def __init__(self, config: BackendConfig | None = None, seed: int = 0) -> None:
        super().__init__(config or BackendConfig(name="synthetic"))
        self.seed = int(seed)
        self.dim = int(self.config.synthetic_dim)
        self.noise = float(self.config.synthetic_noise)
        self.separation = float(self.config.synthetic_separation)
        self.sigma = float(self.config.synthetic_sigma)
        self.embedding_dim = self.dim
        self._centroids: np.ndarray | None = None
        self._concept_ids: list[str] = []
        self._loaded = True  # nothing to load

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        return True, "always available (NumPy only)"

    def load(self) -> None:
        self._loaded = True

    # ------------------------------------------------------------ concepts
    def _centroid_for(self, concept_id: str) -> np.ndarray:
        rng = np.random.default_rng(stable_hash(f"{self.seed}:{concept_id}"))
        return self.separation * rng.normal(size=self.dim)

    def prepare_concepts(self, concepts) -> None:
        self._concept_ids = list(concepts.ids)
        self._centroids = np.stack([self._centroid_for(cid) for cid in self._concept_ids], axis=0)
        self._concepts = concepts
        self._concept_fingerprint = concepts.fingerprint()

    def _check_ready(self) -> np.ndarray:
        if self._centroids is None:
            raise RuntimeError("synthetic backend has no concepts; call prepare_concepts()")
        return self._centroids

    # ------------------------------------------------------------- compute
    def embed_audio(self, clips: Sequence[AudioClip]) -> np.ndarray:
        centroids = self._check_ready()
        index = {cid: i for i, cid in enumerate(self._concept_ids)}
        out = np.zeros((len(clips), self.dim), dtype=np.float64)
        for row, clip in enumerate(clips):
            concept_id = clip.metadata.get("concept_id") or clip.label
            if concept_id is not None and concept_id in index:
                rng = np.random.default_rng(stable_hash(f"clip:{clip.fingerprint()}"))
                noise = self.noise * rng.normal(size=self.dim)
                out[row] = centroids[index[concept_id]] + noise
            elif "synthetic_embedding" in clip.metadata:
                out[row] = np.asarray(clip.metadata["synthetic_embedding"], dtype=np.float64)
            else:
                # Unlabelled clip: deterministic pseudo-embedding from content hash.
                rng = np.random.default_rng(stable_hash(f"unlabelled:{clip.fingerprint()}"))
                out[row] = rng.normal(size=self.dim)
        return out

    def concept_logits(self, clips: Sequence[AudioClip]) -> np.ndarray:
        centroids = self._check_ready()
        embeddings = self.embed_audio(clips)
        diff = embeddings[:, None, :] - centroids[None, :, :]
        return -0.5 * np.sum(diff * diff, axis=-1) / (self.sigma**2)

    def anchor_logits(self) -> np.ndarray:
        centroids = self._check_ready()
        diff = centroids[:, None, :] - centroids[None, :, :]
        return -0.5 * np.sum(diff * diff, axis=-1) / (self.sigma**2)

    def embed_text(self, texts: Sequence[str]) -> np.ndarray | None:  # pragma: no cover - not semantic
        return None

    def concept_embeddings(self) -> np.ndarray | None:
        if self._centroids is None:
            return None
        norms = np.linalg.norm(self._centroids, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        return self._centroids / norms

    def info(self) -> BackendInfo:
        info = super().info()
        info.extra = {
            "kind": "simulator",
            "dim": self.dim,
            "noise": self.noise,
            "separation": self.separation,
        }
        return info
