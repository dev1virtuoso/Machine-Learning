"""Hamilton's quaternions ``H``: a 4-dimensional real division algebra.

Quaternions are the smallest non-commutative division algebra and the
universal cover of rotations in three dimensions (unit quaternions are
``SU(2)``, double-covering ``SO(3)``).  They give a compact, exactly
implementable test case for the claim that *order of application* is semantic:
``i j = k`` but ``j i = -k``, and rotating a rigid body by ``q1`` then ``q2``
differs from ``q2`` then ``q1``.

The ``"unitary"`` element mode maps a raw 3-vector ``v`` to the unit quaternion
``exp(v) = (cos|v|, sin|v| * v/|v|)``, so token operators live on ``S^3`` and
composed phrase operators stay on ``S^3`` automatically.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ncalg.algebras.base import Algebra


class QuaternionAlgebra(Algebra):
    """``H`` with elements ``(w, x, y, z)``, ``dim = 4``."""

    def __init__(self) -> None:
        self.dim = 4
        self.name = "H"
        self._commutative_cache = False

    def _identity_single(self, device=None, dtype=None) -> Tensor:
        out = torch.zeros(4, device=device, dtype=dtype)
        out[0] = 1.0
        return out

    def mul(self, a: Tensor, b: Tensor) -> Tensor:
        a0, a1, a2, a3 = a.unbind(-1)
        b0, b1, b2, b3 = b.unbind(-1)
        return torch.stack(
            [
                a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
            ],
            dim=-1,
        )

    def inner(self, a: Tensor, b: Tensor) -> Tensor:
        return (a * b).sum(-1)

    def basis(self, *, device=None, dtype=None) -> Tensor:
        return torch.eye(4, device=device, dtype=dtype)

    def conjugate(self, a: Tensor) -> Tensor:
        return a * torch.tensor([1.0, -1.0, -1.0, -1.0], device=a.device, dtype=a.dtype)

    def left_regular(self, a: Tensor) -> Tensor:
        w, x, y, z = a.unbind(-1)
        rows = [
            torch.stack([w, -x, -y, -z], -1),
            torch.stack([x, w, -z, y], -1),
            torch.stack([y, z, w, -x], -1),
            torch.stack([z, -y, x, w], -1),
        ]
        return torch.stack(rows, dim=-2)

    def is_commutative(self) -> bool:
        return False

    def param_dim(self, mode: str = "free") -> int:
        if mode == "free":
            return 4
        if mode in {"unitary", "unit"}:
            return 3
        raise ValueError(f"unknown element mode {mode!r} for {self.name}")

    def from_params(self, raw: Tensor, mode: str = "free") -> Tensor:
        if mode == "free":
            if raw.shape[-1] != 4:
                raise ValueError(f"expected last dim 4, got {raw.shape[-1]}")
            return raw
        if mode not in {"unitary", "unit"}:
            raise ValueError(f"unknown element mode {mode!r} for {self.name}")
        if raw.shape[-1] != 3:
            raise ValueError(f"expected last dim 3, got {raw.shape[-1]}")
        theta = raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = torch.sin(theta) / theta
        w = torch.cos(theta)
        return torch.cat([w, raw * scale], dim=-1)

    def norm(self, a: Tensor) -> Tensor:  # |q| is multiplicative
        return self.inner(a, a).clamp_min(0).sqrt()

    def describe(self) -> dict:
        d = super().describe()
        d["unit_group"] = "S^3 = SU(2)"
        return d
