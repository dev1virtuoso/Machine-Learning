"""Probe heads.

Three small heads sit on top of frozen hidden states:

``TypeHead``
    Predicts the semantic *type class* of a constituent (a Montague-style
    type: ``e``, ``t``, ``e -> t``, ``(e -> t) -> t``, ...).  This is the
    syntactic-semantic interface: if the predicted type disagrees with a
    candidate derivation, that derivation is penalised.

``DenotationHead``
    Scores constituents against model symbols (entities and predicates).  A
    bilinear map into a small symbol embedding space; with 64 dimensions the
    whole head stays under 100k parameters for a 896-d encoder.

``VerityHead``
    Predicts whether the claim is true, false, or undefined *in the world
    described in the context*.  This is the neural half of the consistency
    monitor: the symbolic checker computes the exact answer, this head
    estimates what the model internally represents, and a disagreement is an
    actionable signal.

Every head is a few layers deep at most; the combined parameter count is
reported by :meth:`mtg.probes.bundle.ProbeBundle.n_params` and kept under one
million by construction (and checked by the test suite).
"""

from __future__ import annotations

import torch
from torch import nn


class MLPHead(nn.Module):
    """Two-layer MLP classifier used by the type and verity probes."""

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class TypeHead(MLPHead):
    """Semantic-type classifier over :data:`mtg.types.TYPE_CLASSES`."""


class VerityHead(MLPHead):
    """Three-way classifier: true / false / undefined."""


class DenotationHead(nn.Module):
    """Bilinear scorer over a closed symbol vocabulary.

    The symbol table is a learned parameter (it is part of the probe, not of
    the base model), which is why the probe stays tiny: ~64 * |symbols|
    parameters on top of a linear projection.
    """

    def __init__(
        self,
        in_dim: int,
        n_symbols: int,
        embed_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.symbol_embedding = nn.Parameter(torch.randn(n_symbols, embed_dim) * 0.02)
        self.symbol_bias = nn.Parameter(torch.zeros(n_symbols))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = self.proj(features)
        return projected @ self.symbol_embedding.t() + self.symbol_bias
