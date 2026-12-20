"""Readouts from an algebra element to a real feature vector.

A phrase is an algebra element ``P``.  A representation ``rho`` of the algebra
turns it into an operator on a vector space.  The default readout is the
*matrix coefficient* (GNS) form

    x  =  rho(P) v0        (a "state" produced by acting on a vacuum/context v0)

with ``v0`` a learned element.  Equivalently, for the left regular
representation, ``x = P * v0`` in the algebra itself: the readout is the
algebraic analogue of applying a sentence operator to a context state.  A
learned probe then reads features out of ``x``.

Alternatives:

``flat``        the coefficient vector of ``P`` itself;
``state_flat``  concatenation of both.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ncalg.algebras.base import Algebra


class AlgebraReadout(nn.Module):
    """Turns a composed element ``(B, D)`` into features ``(B, F)``."""

    def __init__(self, algebra: Algebra, mode: str = "state", init: str = "identity"):
        super().__init__()
        if mode not in {"state", "flat", "state_flat"}:
            raise ValueError(f"unknown readout mode {mode!r}")
        self.algebra = algebra
        self.mode = mode
        if mode in {"state", "state_flat"}:
            if init == "identity":
                v0 = algebra.identity()
            elif init == "random":
                v0 = algebra.normalize(torch.randn(algebra.dim))
            else:
                raise ValueError(f"unknown state init {init!r}")
            self.state = nn.Parameter(v0.clone())
        self.out_dim = {
            "state": algebra.dim,
            "flat": algebra.dim,
            "state_flat": 2 * algebra.dim,
        }[mode]

    def forward(self, element: Tensor, ops: Tensor | None = None) -> Tensor:
        if self.mode == "flat":
            return element
        state = self.algebra.mul(element, self.state.to(element.dtype))
        if self.mode == "state":
            return state
        return torch.cat([state, element], dim=-1)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"mode={self.mode}, out_dim={self.out_dim}"
