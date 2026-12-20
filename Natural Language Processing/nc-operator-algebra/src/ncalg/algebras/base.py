"""Finite-dimensional associative algebras with a uniform real-tensor interface.

Every algebra in NCALG is a real vector space ``R^D`` equipped with a bilinear,
associative multiplication.  Elements are represented as tensors of shape
``(..., D)`` so that arbitrary batch dimensions broadcast through :meth:`mul`.
This is the only interface the neural models rely on: given a token id, produce
an element; given a phrase, multiply the elements left to right.

The algebras
------------
* :class:`~ncalg.algebras.matrix.MatrixAlgebra` -- ``M_n(R)``, the universal
  finite-dimensional real algebra (every finite-dimensional real algebra embeds
  in some ``M_n(R)`` via the left regular representation).
* :class:`~ncalg.algebras.s3.GroupAlgebraS3` -- the real group algebra
  ``R[S_3]``, the smallest non-abelian semisimple example, with an exact
  non-commutative Fourier transform (Wedderburn decomposition).
* :class:`~ncalg.algebras.weyl.WeylAlgebra` -- the finite Weyl (clock-and-shift)
  algebra, the canonical finite-dimensional representation of the rational
  non-commutative torus of Connes: ``U V = omega V U`` with
  ``omega = exp(2 pi i p / q)``.
* :class:`~ncalg.algebras.quaternion.QuaternionAlgebra` -- Hamilton's
  quaternions, a 4-dimensional division algebra; unit quaternions give
  ``SU(2)`` and hence ``SO(3)``.

Representations
---------------
A faithful representation ``rho`` is available through
:meth:`Algebra.left_regular`, which returns the matrix of left multiplication
by ``a`` on the algebra itself.  ``rho(a)`` acts on the vector space ``R^D``;
mixing ``rho(a) v`` with a learned state ``v`` yields the *matrix coefficients*
``<u, rho(a) v>`` that a GNS construction would produce.  The neural readout in
:mod:`ncalg.nn.readout` implements exactly this idea.

All operations are differentiable and work on CPU, CUDA and Apple MPS.  We use
only real tensors: the complex Weyl algebra is stored as a real pair
``(Re, Im)``, which keeps the whole stack compatible with ``float32``
autograd everywhere.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import Tensor


def _default_dtype() -> torch.dtype:
    return torch.get_default_dtype()


class Algebra(ABC):
    """Base class for a finite-dimensional real associative algebra.

    Subclasses must set :attr:`name` and :attr:`dim` and implement
    :meth:`_identity_single`, :meth:`mul` and :meth:`inner`.
    """

    name: str = "abstract"
    dim: int = 0

    # ------------------------------------------------------------------ core
    @abstractmethod
    def _identity_single(self, device: torch.device | None, dtype: torch.dtype | None) -> Tensor:
        """Return the multiplicative identity as a ``(dim,)`` tensor."""

    @abstractmethod
    def mul(self, a: Tensor, b: Tensor) -> Tensor:
        """Bilinear product ``a * b`` with broadcasting over leading dims."""

    @abstractmethod
    def inner(self, a: Tensor, b: Tensor) -> Tensor:
        """Real Hilbert-Schmidt inner product, shape ``(...,)``."""

    # ------------------------------------------------------------- helpers
    def identity(
        self,
        batch_shape: Sequence[int] = (),
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        e = self._identity_single(device, dtype)
        if batch_shape:
            e = e.expand(*batch_shape, self.dim)
        return e

    def norm(self, a: Tensor) -> Tensor:
        return self.inner(a, a).clamp_min(0).sqrt()

    def normalize(self, a: Tensor, eps: float = 1e-8) -> Tensor:
        return a / self.norm(a).clamp_min(eps).unsqueeze(-1)

    def commutator(self, a: Tensor, b: Tensor) -> Tensor:
        """``[a, b] = ab - ba``; the order-sensitive part of composition."""
        return self.mul(a, b) - self.mul(b, a)

    def anti_commutator(self, a: Tensor, b: Tensor) -> Tensor:
        return self.mul(a, b) + self.mul(b, a)

    # -------------------------------------------------------- representation
    def basis(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> Tensor:
        """Rows are the canonical basis ``e_0 .. e_{D-1}``; shape ``(D, D)``."""
        return torch.eye(self.dim, device=device, dtype=dtype or _default_dtype())

    def left_regular(self, a: Tensor) -> Tensor:
        """Matrix of left multiplication ``x -> a * x`` in the basis ``e_j``.

        Returned shape is ``(..., D, D)`` and satisfies
        ``left_regular(a) @ v == mul(a, v)``.  It is a faithful (left regular)
        representation of the algebra.
        """
        basis = self.basis(device=a.device, dtype=a.dtype)  # (D, D), row j = e_j
        # a broadcast over the *output* index i, basis over j:
        # result[..., i, j] = (a * e_j)[i]
        return self.mul(a.unsqueeze(-2), basis)

    def regular_apply(self, a: Tensor, v: Tensor) -> Tensor:
        """Apply the left-regular representation: ``rho(a) v == a * v``."""
        return self.mul(a, v)

    # ------------------------------------------------------------- factories
    def from_params(self, raw: Tensor, mode: str = "free") -> Tensor:
        """Map unconstrained real parameters to algebra elements.

        ``mode`` is algebra specific; the default ``"free"`` interprets ``raw``
        as a coefficient vector.  Subclasses may implement ``"unitary"``,
        ``"unit"``, etc.
        """
        if mode != "free":
            raise ValueError(f"{type(self).__name__} does not implement element mode {mode!r}")
        if raw.shape[-1] != self.dim:
            raise ValueError(f"expected last dim {self.dim}, got {raw.shape[-1]}")
        return raw

    @property
    def param_dim_free(self) -> int:
        return self.dim

    def param_dim(self, mode: str = "free") -> int:
        if mode == "free":
            return self.dim
        raise ValueError(f"{type(self).__name__} does not implement element mode {mode!r}")

    # ----------------------------------------------------------- properties
    def is_commutative(self) -> bool:
        """Numerically test commutativity on random elements (cached)."""
        cached = getattr(self, "_commutative_cache", None)
        if cached is not None:
            return cached
        g = torch.Generator().manual_seed(0)
        a = torch.randn(16, self.dim, generator=g)
        b = torch.randn(16, self.dim, generator=g)
        with torch.no_grad():
            comm = (self.commutator(a, b)).abs().max().item()
            scale = max(self.norm(self.mul(a, b)).max().item(), 1e-8)
        self._commutative_cache = bool(comm < 1e-5 * scale)
        return self._commutative_cache

    def noncommutativity(self, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        """Relative commutator norm ``||[a,b]|| / (||a|| ||b||)`` and the commutator."""
        c = self.commutator(a, b)
        denom = (self.norm(a) * self.norm(b)).clamp_min(1e-8)
        return self.norm(c) / denom, c

    def describe(self) -> dict:
        return {
            "name": self.name,
            "dim": self.dim,
            "commutative": self.is_commutative(),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r}, dim={self.dim})"


def check_algebra(
    alg: Algebra,
    *,
    n: int = 8,
    seed: int = 0,
    atol: float = 1e-4,
) -> dict:
    """Numerically audit the algebra axioms and the regular representation.

    Returns a dictionary of measured residuals; every value should be below
    ``atol``.  Used by the test-suite and by ``ncalg bench``.
    """
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, alg.dim, generator=g)
    b = torch.randn(n, alg.dim, generator=g)
    c = torch.randn(n, alg.dim, generator=g)
    e = alg.identity((n,))
    lhs = alg.mul(alg.mul(a, b), c)
    rhs = alg.mul(a, alg.mul(b, c))
    out = {
        "associativity": (lhs - rhs).abs().max().item(),
        "left_identity": (alg.mul(e, a) - a).abs().max().item(),
        "right_identity": (alg.mul(a, e) - a).abs().max().item(),
        "inner_symmetry": (alg.inner(a, b) - alg.inner(b, a)).abs().max().item(),
        "inner_positivity": (-alg.inner(a, a)).max().item(),
    }
    # representation is multiplicative and faithful on the sample
    rho_a = alg.left_regular(a)
    rho_b = alg.left_regular(b)
    rho_ab = alg.left_regular(alg.mul(a, b))
    out["representation_multiplicative"] = (
        (rho_a @ rho_b) - rho_ab
    ).abs().max().item()
    out["representation_apply"] = (
        alg.regular_apply(a, b) - (rho_a @ b.unsqueeze(-1)).squeeze(-1)
    ).abs().max().item()
    if not alg.is_commutative():
        out["noncommutativity_witness"] = alg.commutator(a, b).abs().max().item()
    return out
