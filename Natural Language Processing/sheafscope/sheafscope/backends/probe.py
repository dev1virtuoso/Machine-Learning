"""Turning backend activations into stalk vectors.

This is the bridge between the model and the sheaf: it defines *what a local
section is*, concretely and reproducibly.

A local section has two ingredients:

1. **Where** to read it (the *probe*): a character span whose token states are
   pooled.  For question views the probe is the tail of the prompt (the model's
   state immediately before answering); for answer views it is the answer span.
2. **How** to reduce it (the *projection*): a linear map from the model's hidden
   width to the stalk dimension.  Principal-component projection captures the
   most variance in the analysed batch; Johnson--Lindenstrauss projection
   carries an explicit distortion guarantee.  Both are reported with a quality
   figure so downstream consumers can see whether the reduction was lossy.

Stalk vectors are L2-normalised and concatenated across probed layers, then
scaled by ``1/sqrt(n_layers)`` so that a stalk always has unit norm.  This makes
the harmonics fraction --- and therefore the coherence score --- independent of
model width, layer count and activation scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from sheafscope.core.errors import NumericalError
from sheafscope.core.linalg import jl_epsilon, project_jl, project_pca
from sheafscope.core.types import HiddenStateBatch, Span


@dataclass(frozen=True)
class Projection:
    """A fitted linear reduction from hidden width to stalk dimension."""

    matrix: np.ndarray  # (output_dim, input_dim)
    mean: np.ndarray  # (input_dim,)
    method: str = "pca"
    quality: float = 1.0
    input_dim: int = 0
    output_dim: int = 0
    jl_bound: float | None = None

    def __post_init__(self) -> None:
        m = np.asarray(self.matrix, dtype=np.float64)
        mu = np.asarray(self.mean, dtype=np.float64).ravel()
        if m.ndim != 2:
            raise ValueError("projection matrix must be 2-D")
        if mu.size != m.shape[1]:
            raise ValueError("mean has the wrong dimension")
        object.__setattr__(self, "matrix", m)
        object.__setattr__(self, "mean", mu)
        object.__setattr__(self, "input_dim", int(m.shape[1]))
        object.__setattr__(self, "output_dim", int(m.shape[0]))

    def apply(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        arr2 = np.atleast_2d(arr)
        if arr2.shape[1] != self.input_dim:
            raise ValueError(f"expected input_dim={self.input_dim}, got {arr2.shape[1]}")
        out = (arr2 - self.mean) @ self.matrix.T
        return out[0] if single else out

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "quality": self.quality,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "jl_bound": self.jl_bound,
        }


def fit_projection(
    vectors: Sequence[np.ndarray] | np.ndarray,
    dim: int,
    *,
    method: str = "pca",
    seed: int = 0,
) -> Projection:
    """Fit a projection on the node vectors of one sheaf."""
    x = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    if x.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    n, d = x.shape
    if method in {"pca", "svd"}:
        proj, mean, quality = project_pca(x, dim, seed=seed)
        return Projection(
            matrix=proj, mean=mean, method="pca", quality=float(quality), jl_bound=None
        )
    if method in {"jl", "random"}:
        proj = project_jl(d, min(dim, d), seed=seed)
        bound = jl_epsilon(min(dim, d), n)
        return Projection(
            matrix=proj,
            mean=np.zeros(d),
            method="jl",
            quality=1.0,
            jl_bound=bound,
        )
    if method in {"identity", "none"}:
        k = min(dim, d)
        return Projection(
            matrix=np.eye(d)[:k], mean=np.zeros(d), method="identity", quality=1.0
        )
    raise ValueError(f"unknown projection method {method!r}")


def normalize_rows(x: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def tail_span(batch: HiddenStateBatch, n_tokens: int) -> Span:
    """Character span covering the last ``n_tokens`` tokens of a batch.

    Special tokens with zero-width offsets are skipped so the probe always
    covers real content.
    """
    offsets = batch.offsets
    if offsets.size == 0:
        raise ValueError("empty batch")
    width = offsets[:, 1] - offsets[:, 0]
    content = np.flatnonzero(width > 0)
    if content.size == 0:
        return Span(0, len(batch.text), batch.text)
    idx = content[-max(1, n_tokens) :]
    start = int(offsets[idx[0], 0])
    end = int(max(offsets[idx, 1].max(), start + 1))
    return Span(start, min(end, len(batch.text)), batch.text[start:end])


def answer_span(batch: HiddenStateBatch, answer_start: int) -> Span:
    """Span from a character offset to the end of the batch text."""
    answer_start = max(0, min(answer_start, len(batch.text)))
    if answer_start >= len(batch.text):
        raise ValueError("answer_start is beyond the end of the text")
    return Span(answer_start, len(batch.text), batch.text[answer_start:])


def stack_layer_vectors(
    pooled: dict[int, np.ndarray], layers: Sequence[int], *, normalize: bool = True
) -> np.ndarray:
    """Concatenate layer vectors into one unit-norm stalk vector."""
    parts = []
    for layer in layers:
        v = np.asarray(pooled[layer], dtype=np.float64).ravel()
        if normalize:
            n = float(np.linalg.norm(v))
            if n > 1e-12:
                v = v / n
        parts.append(v)
    out = np.concatenate(parts)
    return out / np.sqrt(max(1, len(parts)))


@dataclass
class StalkBatch:
    """Stalk vectors for a family of nodes, with the projection used."""

    vectors: np.ndarray
    raw: np.ndarray
    projection: Projection
    labels: list[str] = field(default_factory=list)
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vectors = np.atleast_2d(np.asarray(self.vectors, dtype=np.float64))
        if self.vectors.ndim != 2:
            raise ValueError("vectors must be 2-D")

    @property
    def n_nodes(self) -> int:
        return int(self.vectors.shape[0])

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def to_dict(self) -> dict:
        return {
            "n_nodes": self.n_nodes,
            "dim": self.dim,
            "projection": self.projection.to_dict(),
            "labels": list(self.labels),
        }


def build_stalks(
    raw_vectors: Sequence[np.ndarray],
    *,
    dim: int,
    method: str = "pca",
    seed: int = 0,
    labels: Sequence[str] | None = None,
) -> StalkBatch:
    """Fit one projection on a family of raw node vectors, then project them.

    Fitting a *single* projection for the whole family is essential: a per-node
    projection would make the restriction maps meaningless (each node would live
    in a different basis).  With one orthogonal projection, identity restriction
    maps remain valid and the energy is a well-defined quadratic form.
    """
    raw = np.atleast_2d(np.asarray(raw_vectors, dtype=np.float64))
    if raw.shape[0] == 0:
        raise NumericalError("cannot build stalks from zero vectors")
    if not np.all(np.isfinite(raw)):
        raise NumericalError("raw stalk vectors contain non-finite values")
    projection = fit_projection(raw, dim, method=method, seed=seed)
    vectors = projection.apply(raw)
    vectors = normalize_rows(vectors)
    return StalkBatch(
        vectors=vectors,
        raw=raw,
        projection=projection,
        labels=list(labels) if labels is not None else list(range(raw.shape[0])),
    )


def pool_answer_vectors(
    batches: Sequence[HiddenStateBatch],
    answer_starts: Sequence[int],
    layers: Sequence[int],
    *,
    mode: str = "mean",
) -> np.ndarray:
    """Stack answer-span stalk vectors for a family of answer views."""
    if len(batches) != len(answer_starts):
        raise ValueError("one start offset per batch is required")
    rows = []
    for batch, start in zip(batches, answer_starts):
        span = answer_span(batch, start)
        pooled = {
            layer: batch.pool(layer, span, mode=mode) for layer in layers if layer in batch.layers
        }
        if not pooled:
            raise NumericalError(f"batch for answer at {start} has none of the requested layers")
        rows.append(stack_layer_vectors(pooled, layers))
    return np.vstack(rows)


def pool_tail_vectors(
    batches: Sequence[HiddenStateBatch],
    layers: Sequence[int],
    *,
    tail_tokens: int = 16,
    mode: str = "mean",
) -> np.ndarray:
    """Stack pre-answer stalk vectors (tail of each prompt)."""
    rows = []
    for batch in batches:
        span = tail_span(batch, tail_tokens)
        try:
            pooled = {layer: batch.pool(layer, span, mode=mode) for layer in layers if layer in batch.layers}
        except ValueError:
            pooled = {layer: batch.pool(layer, None, mode=mode) for layer in layers if layer in batch.layers}
        if not pooled:
            raise NumericalError("batch has none of the requested layers")
        rows.append(stack_layer_vectors(pooled, layers))
    return np.vstack(rows)


def layer_slices(layers: Sequence[int], dim: int) -> Iterable[tuple[int, slice]]:
    """Yield ``(layer, slice)`` for each layer block inside a stacked stalk."""
    for i, layer in enumerate(layers):
        yield layer, slice(i * dim, (i + 1) * dim)


def pool_span_vectors(
    batches: Sequence[HiddenStateBatch],
    spans: Sequence[Span],
    layers: Sequence[int],
    *,
    mode: str = "mean",
) -> np.ndarray:
    """Stack stalk vectors pooled over an explicit span per batch.

    This is the general probe: the caller decides *which characters* constitute
    a local context (the question body, the answer, a claim), and the hidden
    states are pooled exactly there.  Pooling over an explicit span rather than
    over the whole prompt removes the confound of shared template suffixes.
    """
    if len(batches) != len(spans):
        raise ValueError("one span per batch is required")
    rows = []
    for batch, span in zip(batches, spans):
        start = max(0, min(span.start, len(batch.text)))
        end = max(start + 1, min(span.end, len(batch.text)))
        local = Span(start, end, batch.text[start:end])
        pooled = {}
        for layer in layers:
            if layer not in batch.layers:
                continue
            try:
                pooled[layer] = batch.pool(layer, local, mode=mode)
            except ValueError:
                continue
        if not pooled:
            raise NumericalError("batch has none of the requested layers inside the span")
        rows.append(stack_layer_vectors(pooled, layers))
    return np.vstack(rows)
