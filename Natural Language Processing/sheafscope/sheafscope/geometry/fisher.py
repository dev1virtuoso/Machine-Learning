"""Fisher--Rao information geometry on stalks.

Why this module exists
----------------------
The Fisher information metric is the *unique* (up to a positive scale)
Riemannian metric on a statistical manifold that is invariant under sufficient
statistics (Chentsov's theorem).  That is what lets SheafScope claim that its
"semantic distance" is not an arbitrary choice of norm: on a stalk of
probability distributions, the Fisher--Rao metric is forced.

The key computational fact
--------------------------
For categorical distributions, the map

    p |--> 2 * sqrt(p)

embeds the probability simplex isometrically into a sphere of radius 2 (the
Hellinger embedding).  The induced metric is exactly the Fisher--Rao metric, so

    d_FR(p, q) = 2 * arccos( sum_i sqrt(p_i q_i) )

and the *chordal* distance of the embedding satisfies

    ||2 sqrt(p) - 2 sqrt(q)||^2 = 8 (1 - BC(p, q)),

where ``BC`` is the Bhattacharyya coefficient.  The chordal distance therefore
turns the statistical sheaf into an ordinary *linear* sheaf over Euclidean
space -- one Laplacian, one spectrum, one set of theorems for both layers.

All routines accept either dense probability vectors or
:class:`SparseDistribution` (top-k) objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from sheafscope.core.errors import NumericalError

_EPS = 1e-12


@dataclass(frozen=True)
class SparseDistribution:
    """A categorical distribution carried on a top-k support.

    ``probs`` need not sum to one; the distribution is renormalised on
    construction over its own support, and :meth:`merged` renormalises over the
    union support when two distributions are compared.  Truncation error is
    bounded by the discarded tail mass and is reported by
    :attr:`tail_mass` when known.
    """

    ids: np.ndarray
    probs: np.ndarray
    tail_mass: float = 0.0

    def __post_init__(self) -> None:
        ids = np.asarray(self.ids, dtype=np.int64).ravel()
        probs = np.asarray(self.probs, dtype=np.float64).ravel()
        if ids.size != probs.size:
            raise ValueError("ids and probs must have the same length")
        if ids.size == 0:
            raise ValueError("empty distribution")
        if not np.all(np.isfinite(probs)):
            raise NumericalError("non-finite probabilities")
        if np.any(probs < 0):
            raise NumericalError("negative probabilities")
        total = float(probs.sum())
        if total <= 0:
            raise NumericalError("distribution has zero mass")
        probs = probs / total
        # Merge duplicate ids defensively (some APIs repeat ids).
        uniq, inv = np.unique(ids, return_inverse=True)
        if uniq.size != ids.size:
            merged = np.zeros(uniq.size)
            np.add.at(merged, inv, probs)
            ids, probs = uniq, merged / merged.sum()
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "probs", probs)

    # ------------------------------------------------------------------ basics
    @property
    def support_size(self) -> int:
        return int(self.ids.size)

    def entropy(self) -> float:
        p = self.probs
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    def top(self, k: int) -> "SparseDistribution":
        if k >= self.support_size:
            return self
        idx = np.argsort(self.probs)[::-1][:k]
        return SparseDistribution(self.ids[idx], self.probs[idx], tail_mass=1.0 - float(self.probs[idx].sum()))

    def to_dense(self, vocab_size: int | None = None) -> np.ndarray:
        n = int(self.ids.max()) + 1 if vocab_size is None else vocab_size
        dense = np.zeros(n)
        dense[self.ids] = self.probs
        return dense

    # ------------------------------------------------------------------ fusion
    def merged(self, other: "SparseDistribution") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(support, p, q)`` renormalised on the union support."""
        if not isinstance(other, SparseDistribution):
            raise TypeError("merged expects another SparseDistribution")
        support = np.union1d(self.ids, other.ids)
        p = np.zeros(support.size)
        q = np.zeros(support.size)
        p[np.searchsorted(support, self.ids)] = self.probs
        q[np.searchsorted(support, other.ids)] = other.probs
        p_sum, q_sum = p.sum(), q.sum()
        if p_sum <= 0 or q_sum <= 0:
            raise NumericalError("distribution lost all mass on the union support")
        return support, p / p_sum, q / q_sum

    def hellinger(self, other: "SparseDistribution") -> tuple[np.ndarray, np.ndarray]:
        """Hellinger coordinates ``(2 sqrt(p), 2 sqrt(q))`` on the union support."""
        _, p, q = self.merged(other)
        return 2.0 * np.sqrt(p), 2.0 * np.sqrt(q)

    def fr_distance(self, other: "SparseDistribution") -> float:
        """Exact Fisher--Rao geodesic distance (radians of sphere arc)."""
        _, p, q = self.merged(other)
        bc = float(np.sum(np.sqrt(p * q)))
        bc = min(1.0, max(-1.0, bc))
        return float(2.0 * np.arccos(bc))

    def chordal_distance_sq(self, other: "SparseDistribution") -> float:
        """Squared chordal distance of the Hellinger embedding (sheaf energy)."""
        hp, hq = self.hellinger(other)
        return float(np.sum((hp - hq) ** 2))

    def kl(self, other: "SparseDistribution") -> float:
        _, p, q = self.merged(other)
        p = np.maximum(p, _EPS)
        q = np.maximum(q, _EPS)
        return float(np.sum(p * np.log(p / q)))

    def js(self, other: "SparseDistribution") -> float:
        _, p, q = self.merged(other)
        m = 0.5 * (p + q)
        p = np.maximum(p, _EPS)
        q = np.maximum(q, _EPS)
        m = np.maximum(m, _EPS)
        return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))

    def total_variation(self, other: "SparseDistribution") -> float:
        _, p, q = self.merged(other)
        return float(0.5 * np.abs(p - q).sum())

    @classmethod
    def from_dense(cls, dense: Sequence[float], top_k: int | None = None) -> "SparseDistribution":
        p = np.asarray(dense, dtype=np.float64).ravel()
        if p.size == 0:
            raise ValueError("empty distribution")
        p = np.clip(p, 0.0, None)
        if top_k is not None and top_k < p.size:
            keep = np.argsort(p)[::-1][:top_k]
            tail = 1.0 - float(p[keep].sum() / max(p.sum(), _EPS))
            return cls(keep, p[keep], tail_mass=tail)
        return cls(np.arange(p.size), p)

    @classmethod
    def from_logits(cls, logits: Sequence[float], top_k: int | None = None) -> "SparseDistribution":
        z = np.asarray(logits, dtype=np.float64).ravel()
        z = z - z.max()
        p = np.exp(z)
        return cls.from_dense(p / p.sum(), top_k=top_k)

    def to_dict(self) -> dict:
        return {
            "ids": self.ids.tolist(),
            "probs": self.probs.tolist(),
            "tail_mass": self.tail_mass,
            "entropy": self.entropy(),
        }


# ---------------------------------------------------------------------------
# Dense-vector API
# ---------------------------------------------------------------------------
def _as_prob(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64).ravel()
    if p.size == 0:
        raise ValueError("empty probability vector")
    p = np.clip(p, 0.0, None)
    total = p.sum()
    if total <= 0:
        raise NumericalError("probability vector has zero mass")
    return p / total


def bhattacharyya_coefficient(p: np.ndarray, q: np.ndarray) -> float:
    p, q = _as_prob(p), _as_prob(q)
    if p.shape != q.shape:
        raise ValueError("distributions must share a support")
    return float(np.sum(np.sqrt(p * q)))


def fisher_rao_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Exact Fisher--Rao distance between two categorical distributions."""
    bc = min(1.0, max(-1.0, bhattacharyya_coefficient(p, q)))
    return float(2.0 * np.arccos(bc))


def fisher_rao_distance_sq(p: np.ndarray, q: np.ndarray) -> float:
    """Squared Fisher--Rao distance (small-angle approximation of the chord)."""
    return float(fisher_rao_distance(p, q) ** 2)


def chordal_energy(p: np.ndarray, q: np.ndarray) -> float:
    """``||2 sqrt(p) - 2 sqrt(q)||^2 = 8 (1 - BC)`` -- the linear-sheaf energy."""
    return float(8.0 * (1.0 - bhattacharyya_coefficient(p, q)))


def hellinger_embedding(p: np.ndarray) -> np.ndarray:
    """``2 sqrt(p)``: the isometric embedding of the Fisher--Rao simplex."""
    return 2.0 * np.sqrt(_as_prob(p))


def fisher_information_categorical(p: np.ndarray) -> np.ndarray:
    """Fisher information matrix ``diag(1/p_i)`` in the probability coordinates."""
    p = _as_prob(p)
    return np.diag(1.0 / np.maximum(p, _EPS))


def fisher_information_gaussian(mu: float, sigma: float) -> np.ndarray:
    """Fisher information of ``N(mu, sigma^2)`` in ``(mu, sigma)`` coordinates."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return np.array([[1.0 / sigma**2, 0.0], [0.0, 2.0 / sigma**2]])


def fisher_rao_gaussian(mu1: float, s1: float, mu2: float, s2: float) -> float:
    """Closed-form Fisher--Rao distance between two univariate Gaussians."""
    if s1 <= 0 or s2 <= 0:
        raise ValueError("standard deviations must be positive")
    num = (mu1 - mu2) ** 2 + 2.0 * (s1 - s2) ** 2
    den = 2.0 * s1 * s2
    return float(np.sqrt(2.0) * np.arccosh(1.0 + num / den))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p, q = _as_prob(p), _as_prob(q)
    if p.shape != q.shape:
        raise ValueError("distributions must share a support")
    p = np.maximum(p, _EPS)
    q = np.maximum(q, _EPS)
    return float(np.sum(p * np.log(p / q)))


def symmetric_kl(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * (kl_divergence(p, q) + kl_divergence(q, p))


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    p, q = _as_prob(p), _as_prob(q)
    m = 0.5 * (p + q)
    return float(0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m))


def bregman_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """KL divergence is the Bregman divergence of the negative entropy.

    Its Hessian is the Fisher information, which is the second-order link
    between the divergence-based and the metric-based view of a statistical
    sheaf.
    """
    return kl_divergence(p, q)


def fisher_rao_matrix(distributions: Iterable[np.ndarray]) -> np.ndarray:
    """Pairwise Fisher--Rao distance matrix for a list of distributions."""
    dists = [_as_prob(d) for d in distributions]
    n = len(dists)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = fisher_rao_distance(dists[i], dists[j])
            out[i, j] = out[j, i] = d
    return out


def embed_distributions(distributions: Iterable[SparseDistribution], dim: int) -> np.ndarray:
    """Embed a set of sparse distributions into a common Euclidean space.

    The union support is used so that Hellinger coordinates are comparable
    across nodes: this is the stalk embedding of the statistical sheaf.  A
    random projection to ``dim`` dimensions is applied when the union support is
    larger than ``dim`` (Johnson--Lindenstrauss, with the bound reported by
    :func:`sheafscope.core.linalg.jl_epsilon`).
    """
    dists = list(distributions)
    support = np.unique(np.concatenate([d.ids for d in dists])) if dists else np.array([], dtype=int)
    index = {int(k): i for i, k in enumerate(support)}
    rows = np.zeros((len(dists), support.size))
    for r, d in enumerate(dists):
        cols = np.array([index[int(k)] for k in d.ids], dtype=int)
        rows[r, cols] = d.probs
    coords = 2.0 * np.sqrt(rows)  # Hellinger
    if coords.shape[1] > dim:
        rng = np.random.default_rng(0)
        proj = rng.standard_normal((dim, coords.shape[1])) / np.sqrt(dim)
        coords = coords @ proj.T
    return coords
