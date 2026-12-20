"""The real group algebra ``R[S_3]`` with an exact non-commutative Fourier transform.

``S_3`` is the smallest non-abelian group, and ``R[S_3]`` is the smallest
non-commutative semisimple real group algebra.  It is an ideal controlled test
bed: elements are six-dimensional, multiplication is exact, and the
Wedderburn/Artin decomposition is completely explicit:

    R[S_3]  ~=  R  x  R  x  M_2(R)

corresponding to the trivial, sign and standard (2-dimensional, real)
irreducible representations.  The **non-commutative Fourier transform**

    F(a)_rho = sum_g a_g rho(g)          (blockwise: scalar, scalar, 2x2)

turns convolution into pointwise multiplication,

    F(a * b) = F(a) . F(b),

which is the convolution theorem for a non-abelian group.  ``mul_fourier``
implements this blockwise product; ``fourier``/``inverse_fourier`` are exact
inverses.  Together with the Plancherel identity this makes every claim in the
theory document a numerically checkable statement, and the test-suite checks
all of them.

Because only the 2x2 block is non-commutative, the algebra carries precisely
the order information that the abelian Fourier transform cannot: two words with
the same multiset of letters can still differ in the ``M_2(R)`` block.
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import Tensor

from ncalg.algebras.base import Algebra

Perm = tuple[int, int, int]


def _compose(p: Perm, q: Perm) -> Perm:
    """Function composition ``p . q`` (apply ``q`` first)."""
    return (p[q[0]], p[q[1]], p[q[2]])


def _cycle_notation(p: Perm) -> str:
    seen = [False, False, False]
    parts: list[str] = []
    for start in range(3):
        if seen[start] or p[start] == start:
            seen[start] = True
            continue
        cycle = []
        i = start
        while not seen[i]:
            seen[i] = True
            cycle.append(i)
            i = p[i]
        parts.append("(" + "".join(str(c) for c in cycle) + ")")
    return "".join(parts) if parts else "e"


class GroupAlgebraS3(Algebra):
    """The real group algebra of the symmetric group on three letters."""

    #: canonical ordering of the six permutations
    PERMS: tuple[Perm, ...] = tuple(itertools.permutations((0, 1, 2)))
    NAMES: tuple[str, ...] = tuple(_cycle_notation(p) for p in PERMS)
    IDENTITY_INDEX: int = 0

    def __init__(self) -> None:
        self.dim = 6
        self.name = "R[S3]"

        # multiplication table: TABLE[h, g] = index of (perm_h . perm_g)
        table = [[0] * 6 for _ in range(6)]
        for h, ph in enumerate(self.PERMS):
            for g, pg in enumerate(self.PERMS):
                table[h][g] = self.PERMS.index(_compose(ph, pg))
        self._table = torch.tensor(table, dtype=torch.long)
        # one-hot structure tensor (h, g, k) with k = h * g
        structure = torch.zeros(6, 6, 6)
        structure.scatter_(2, self._table.unsqueeze(-1), 1.0)
        self._structure = structure
        self._inv = torch.tensor(
            [self.PERMS.index(tuple(sorted(range(3), key=lambda i: p[i]))) for p in self.PERMS],
            dtype=torch.long,
        )
        # sign of each permutation (parity of the inversion count)
        sign = []
        for p in self.PERMS:
            inv = sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
            sign.append(-1.0 if inv % 2 else 1.0)
        self._sign = torch.tensor(sign)

        # standard 2-dimensional real representation, built from r and s
        c = math.cos(2 * math.pi / 3)
        s = math.sin(2 * math.pi / 3)
        R = torch.tensor([[c, -s], [s, c]])
        S = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        r: Perm = (1, 2, 0)
        sw: Perm = (1, 0, 2)
        rho: list[Tensor] = [torch.zeros(2, 2) for _ in range(6)]
        r_pows = [self.PERMS[self.IDENTITY_INDEX]]
        for _ in range(2):
            r_pows.append(_compose(r_pows[-1], r))
        R_pows = [torch.eye(2), R, R @ R]
        for k in range(3):
            idx = self.PERMS.index(r_pows[k])
            rho[idx] = R_pows[k]
            idx = self.PERMS.index(_compose(r_pows[k], sw))
            rho[idx] = R_pows[k] @ S
        self._rho = torch.stack(rho)  # (6, 2, 2)
        # exactness guard: rho must be a homomorphism
        for h in range(6):
            for g in range(6):
                lhs = self._rho[self._table[h, g]]
                rhs = self._rho[h] @ self._rho[g]
                if not torch.allclose(lhs, rhs, atol=1e-5):
                    raise RuntimeError("internal error: standard representation is not a homomorphism")
        self._commutative_cache = False

    # ---------------------------------------------------------------- core
    def _identity_single(self, device=None, dtype=None) -> Tensor:
        out = torch.zeros(6, device=device, dtype=dtype)
        out[self.IDENTITY_INDEX] = 1.0
        return out

    def mul(self, a: Tensor, b: Tensor) -> Tensor:
        """Group-algebra convolution ``(a*b)_k = sum_{h g = k} a_h b_g``."""
        structure = self._structure.to(device=a.device, dtype=a.dtype)
        return torch.einsum("...h,...g,hgk->...k", a, b, structure)

    def inner(self, a: Tensor, b: Tensor) -> Tensor:
        return (a * b).sum(-1)

    def basis(self, *, device=None, dtype=None) -> Tensor:
        return torch.eye(6, device=device, dtype=dtype)

    def left_regular(self, a: Tensor) -> Tensor:
        """``L(a)[k, j] = a[k * e_j^{-1}]``, so that ``L(a) v = a * v``."""
        idx = self._table[:, self._inv]  # (6, 6), idx[k, j] = k * j^{-1}
        return a[..., idx]

    def is_commutative(self) -> bool:
        return False

    # -------------------------------------------------------------- Fourier
    def fourier(self, a: Tensor) -> Tensor:
        """Non-commutative Fourier transform; output ``(..., 6)`` = [triv, sign, M(2x2)]."""
        if a.shape[-1] != 6:
            raise ValueError(f"expected last dim 6, got {a.shape[-1]}")
        triv = a.sum(-1)
        sign = (a * self._sign.to(a.dtype)).sum(-1)
        rho = self._rho.to(device=a.device, dtype=a.dtype)
        m = torch.einsum("...g,gij->...ij", a, rho)
        return torch.cat([triv.unsqueeze(-1), sign.unsqueeze(-1), m.reshape(*a.shape[:-1], 4)], -1)

    def inverse_fourier(self, f: Tensor) -> Tensor:
        """Exact inverse of :meth:`fourier`."""
        if f.shape[-1] != 6:
            raise ValueError(f"expected last dim 6, got {f.shape[-1]}")
        triv = f[..., 0]
        sign = f[..., 1]
        m = f[..., 2:].reshape(*f.shape[:-1], 2, 2)
        rho_inv = self._rho.transpose(-1, -2)  # rho(g^{-1}) = rho(g)^T (orthogonal)
        rho_inv = rho_inv.to(device=f.device, dtype=f.dtype)
        # tr(rho(g^{-1}) M) = sum_ij rho(g^{-1})_ij M_ji
        trace = torch.einsum("gij,...ji->...g", rho_inv, m)
        sign_t = self._sign.to(f.dtype)
        return (triv.unsqueeze(-1) + sign.unsqueeze(-1) * sign_t + 2.0 * trace) / 6.0

    def mul_fourier(self, a: Tensor, b: Tensor) -> Tensor:
        """Coefficient-space product computed through the Fourier domain."""
        fa, fb = self.fourier(a), self.fourier(b)
        batch = a.shape[:-1]
        mat = (fa[..., 2:].reshape(*batch, 2, 2) @ fb[..., 2:].reshape(*batch, 2, 2)).reshape(
            *batch, 4
        )
        out = torch.cat(
            [
                (fa[..., 0] * fb[..., 0]).unsqueeze(-1),
                (fa[..., 1] * fb[..., 1]).unsqueeze(-1),
                mat,
            ],
            dim=-1,
        )
        return self.inverse_fourier(out)

    def plancherel(self, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        """Left side ``sum_g a_g b_g`` and right side ``(1/|G|) sum_rho d_rho <F(a),F(b)>``."""
        coeff = self.inner(a, b)
        fa, fb = self.fourier(a), self.fourier(b)
        blocks = (
            fa[..., 0] * fb[..., 0]
            + fa[..., 1] * fb[..., 1]
            + 2.0 * (fa[..., 2:] * fb[..., 2:]).sum(-1)
        )
        return coeff, blocks / 6.0

    # ------------------------------------------------------------- elements
    def generators(self) -> list[Tensor]:
        """The six group elements as one-hot algebra elements."""
        return [torch.eye(6)[i] for i in range(6)]

    def generator_names(self) -> list[str]:
        return list(self.NAMES)

    def one_hot(self, index: int) -> Tensor:
        e = torch.zeros(6)
        e[index] = 1.0
        return e

    def inverse_element(self, a: Tensor) -> Tensor:
        """Group inverse, extended linearly: ``a`` must be a one-hot group element."""
        return a[..., self._inv]

    def param_dim(self, mode: str = "free") -> int:
        if mode == "free":
            return 6
        raise ValueError(f"unknown element mode {mode!r} for {self.name}")

    def describe(self) -> dict:
        d = super().describe()
        d["wedderburn"] = "R x R x M_2(R)"
        d["generators"] = list(self.NAMES)
        return d
