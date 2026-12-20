"""The full matrix algebra ``M_n(R)``.

``M_n(R)`` is the universal finite-dimensional real algebra: every
finite-dimensional real associative algebra embeds into some ``M_n(R)`` through
its left regular representation.  It is therefore the natural "free" carrier:
a model whose token operators are arbitrary matrices is, in principle,
expressive enough to implement any finite-dimensional algebraic composition
scheme.

For stable products over long phrases we recommend the ``"unitary"`` element
mode, which maps raw parameters through ``exp`` of a skew-symmetric matrix and
therefore produces orthogonal operators (``SO(n)``).  Products of orthogonal
operators are orthogonal, so the composed sentence operator never blows up and
is always invertible -- order genuinely matters.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ncalg.algebras.base import Algebra


class MatrixAlgebra(Algebra):
    """``M_n(R)`` with elements stored as row-major flattened matrices."""

    def __init__(self, n: int):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = int(n)
        self.dim = self.n * self.n
        self.name = f"M_{self.n}(R)"

    # ---------------------------------------------------------------- core
    def _identity_single(self, device=None, dtype=None) -> Tensor:
        return torch.eye(self.n, device=device, dtype=dtype).reshape(self.dim)

    def _as_matrix(self, a: Tensor) -> Tensor:
        return a.reshape(*a.shape[:-1], self.n, self.n)

    def mul(self, a: Tensor, b: Tensor) -> Tensor:
        am, bm = self._as_matrix(a), self._as_matrix(b)
        return (am @ bm).reshape(*a.shape[:-1], self.dim)

    def inner(self, a: Tensor, b: Tensor) -> Tensor:
        return (a * b).sum(-1)

    def basis(self, *, device=None, dtype=None) -> Tensor:
        return torch.eye(self.dim, device=device, dtype=dtype)

    def left_regular(self, a: Tensor) -> Tensor:
        """``vec(A B) = (A kron I_n) vec(B)`` for row-major ``vec``."""
        am = self._as_matrix(a)
        eye = torch.eye(self.n, device=a.device, dtype=a.dtype)
        out = torch.kron(am, eye)
        return out.reshape(*a.shape[:-1], self.dim, self.dim)

    def is_commutative(self) -> bool:
        return self.n == 1

    # ------------------------------------------------------------- elements
    def param_dim(self, mode: str = "free") -> int:
        if mode in {"free", "unitary", "orthogonal"}:
            return self.dim
        raise ValueError(f"unknown element mode {mode!r} for {self.name}")

    def from_params(self, raw: Tensor, mode: str = "free") -> Tensor:
        if raw.shape[-1] != self.dim:
            raise ValueError(f"expected last dim {self.dim}, got {raw.shape[-1]}")
        m = self._as_matrix(raw)
        if mode == "free":
            return raw
        if mode in {"unitary", "orthogonal"}:
            skew = 0.5 * (m - m.transpose(-1, -2))
            return torch.linalg.matrix_exp(skew).reshape(*raw.shape[:-1], self.dim)
        raise ValueError(f"unknown element mode {mode!r} for {self.name}")

    def random_element(self, batch_shape=(), *, generator=None, device=None, dtype=None) -> Tensor:
        return torch.randn(*batch_shape, self.dim, generator=generator, device=device, dtype=dtype)

    def describe(self) -> dict:
        d = super().describe()
        d["n"] = self.n
        d["orthogonal_param_dim"] = self.dim
        return d
