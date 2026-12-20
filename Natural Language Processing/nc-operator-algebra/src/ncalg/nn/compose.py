"""Ordered vs commutative composition of operator sequences.

The scientific contrast of the project lives here.  Both
:class:`OrderedComposer` and :class:`CommutativeComposer` receive the *same*
token operators; they differ only in how the phrase operator is formed:

* ordered:  ``P = a_1 * a_2 * ... * a_T``  (non-commutative)
* sum:      ``P = sum_t a_t``               (commutative)
* mean:     ``P = mean_t a_t``              (commutative)

Any downstream readout and classifier is shared, so an accuracy difference
between ``ordered`` and ``sum`` isolates the contribution of non-commutativity
rather than of capacity or features.  Padding is handled by substituting the
algebra identity, which makes padded positions neutral for multiplication (and
zero for summation).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ncalg.algebras.base import Algebra


class OrderedComposer(nn.Module):
    """Left-to-right product of algebra elements, with identity padding."""

    def __init__(self, algebra: Algebra):
        super().__init__()
        self.algebra = algebra

    def forward(self, ops: Tensor, mask: Tensor | None = None) -> Tensor:
        """``ops``: ``(B, T, D)``; ``mask``: ``(B, T)`` bool, True = valid."""
        if ops.ndim != 3:
            raise ValueError(f"expected (B, T, D) operators, got {tuple(ops.shape)}")
        batch, time, dim = ops.shape
        if dim != self.algebra.dim:
            raise ValueError(f"operator dim {dim} != algebra dim {self.algebra.dim}")
        total = self.algebra.identity((batch,), device=ops.device, dtype=ops.dtype)
        identity = self.algebra.identity(device=ops.device, dtype=ops.dtype)
        for t in range(time):
            op = ops[:, t]
            if mask is not None:
                op = torch.where(mask[:, t].bool().unsqueeze(-1), op, identity)
            total = self.algebra.mul(total, op)
        return total

    def reversed(self, ops: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.forward(ops.flip(1), None if mask is None else mask.flip(1))


class CommutativeComposer(nn.Module):
    """Commutative control: sum or mean of the token operators."""

    def __init__(self, algebra: Algebra, mode: str = "sum"):
        super().__init__()
        if mode not in {"sum", "mean"}:
            raise ValueError("mode must be 'sum' or 'mean'")
        self.algebra = algebra
        self.mode = mode

    def forward(self, ops: Tensor, mask: Tensor | None = None) -> Tensor:
        if mask is None:
            total = ops.sum(dim=1)
            count = torch.full((ops.shape[0],), float(ops.shape[1]), device=ops.device)
        else:
            weight = mask.to(ops.dtype).unsqueeze(-1)
            total = (ops * weight).sum(dim=1)
            count = mask.to(ops.dtype).sum(dim=1).clamp_min(1.0)
        if self.mode == "mean":
            total = total / count.unsqueeze(-1)
        return total


def build_composer(algebra: Algebra, mode: str) -> nn.Module:
    if mode == "ordered":
        return OrderedComposer(algebra)
    if mode in {"sum", "mean"}:
        return CommutativeComposer(algebra, mode=mode)
    raise ValueError(f"unknown composition mode {mode!r}")


def commutator_magnitude(algebra: Algebra, ops: Tensor, mask: Tensor | None = None) -> Tensor:
    """Relative norm ``||P - P_rev|| / (||P|| + 1e-8)`` per sequence.

    A direct, per-example measurement of how much order matters to the composed
    operator.  It is zero for any commutative composition rule.
    """
    composer = OrderedComposer(algebra)
    fwd = composer(ops, mask)
    rev = composer(ops.flip(1), None if mask is None else mask.flip(1))
    num = algebra.norm(fwd - rev)
    den = algebra.norm(fwd) + 1e-8
    return num / den
