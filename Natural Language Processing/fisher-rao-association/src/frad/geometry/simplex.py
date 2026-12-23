"""Closed-form Fisher-Rao geometry on the probability simplex.

Theory
------
Let ``q`` be a probability vector over ``C`` concepts, ``q in int(Delta^{C-1})``.
The Fisher-Rao metric is

    g_q(u, v) = sum_c u_c v_c / q_c ,        u, v in T_q Delta.

Under the square-root map ``psi(q) = 2 sqrt(q)`` the simplex becomes (an octant
of) the round sphere of radius ``2``; the metric above is the pullback of the
Euclidean metric on that sphere.  Consequently every quantity in this module is
available in closed form and is numerically exact:

distance         d(q, r) = 2 * arccos( sum_c sqrt(q_c r_c) )        (Bhattacharyya)
geodesic         q(t) = ( sin((1-t) W) u + sin(t W) v )^2 / sin^2(W),  u = sqrt(q), v = sqrt(r)
curvature        K = 1 / R^2 = 1/4   (constant sectional curvature)
holonomy         angle = spherical excess E of the geodetic triangle  (Gauss-Bonnet)

The module deliberately represents tangent vectors as ambient ``C``-vectors with
``sum_c w_c = 0``.  This keeps the code readable while remaining exact: the
ambient representation is an isometric embedding of the tangent space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..errors import GeometryError
from ..types import HolonomyResult

__all__ = ["SimplexGeometry", "simplex_floor"]

_EPS = 1e-12


def simplex_floor(q: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Clip to a strictly positive simplex and renormalise.

    The floor keeps every log/sqrt/division defined; ``1e-8`` changes geodesic
    lengths by < 1e-4 relative for non-degenerate distributions.
    """
    array = np.asarray(q, dtype=np.float64)
    if array.ndim != 1:
        raise GeometryError(f"expected a 1-D probability vector, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise GeometryError("probability vector contains NaN or inf")
    if np.any(array < 0):
        raise GeometryError("probability vector contains negative entries")
    total = float(array.sum())
    if total <= 0:
        raise GeometryError("probability vector sums to zero")
    array = np.clip(array / total, floor, None)
    return array / array.sum()


class SimplexGeometry:
    """Exact Fisher-Rao geometry on ``Delta^{C-1}``.

    Parameters
    ----------
    floor:
        Probability floor applied to every input before geometric operations.
    geodesic_points:
        Default number of samples returned by :meth:`geodesic`.
    """

    def __init__(self, floor: float = 1e-12, geodesic_points: int = 17) -> None:
        if not (0.0 < floor < 0.5):
            raise ValueError("floor must lie in (0, 0.5)")
        if geodesic_points < 3:
            raise ValueError("geodesic_points must be >= 3")
        self.floor = float(floor)
        self.geodesic_points = int(geodesic_points)

    # ------------------------------------------------------------ basics
    @property
    def curvature(self) -> float:
        """Constant sectional curvature of the Fisher-Rao simplex: ``1/4``."""
        return 0.25

    @property
    def radius(self) -> float:
        """Radius of the isometric sphere: ``sqrt(1/K) = 2``."""
        return 2.0

    def n_concepts(self, q: np.ndarray) -> int:
        return int(np.asarray(q).shape[0])

    def q(self, value: Sequence[float] | np.ndarray) -> np.ndarray:
        """Validate and floor a probability vector."""
        return simplex_floor(np.asarray(value, dtype=np.float64), self.floor)

    # ------------------------------------------------------- metric tools
    def metric_matrix(self, q: np.ndarray) -> np.ndarray:
        """Ambient matrix of ``g_q``: ``diag(1/q)``."""
        q = self.q(q)
        return np.diag(1.0 / q)

    def inner(self, q: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
        """Riemannian inner product of ambient tangent vectors at ``q``."""
        q = self.q(q)
        u = self.tangent_project(q, u)
        v = self.tangent_project(q, v)
        return float(np.sum(u * v / q))

    def norm(self, q: np.ndarray, v: np.ndarray) -> float:
        return float(np.sqrt(max(self.inner(q, v, v), 0.0)))

    def tangent_project(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """g-orthogonal projection of an ambient vector onto ``{sum v = 0}``.

        The g-orthogonal complement of the simplex tangent space is spanned by
        ``q`` (since ``<q, u>_g = sum u`` for that metric), hence the projection is

            v - (sum_i v_i) * q.

        It is idempotent and leaves tangent vectors untouched.
        """
        q = self.q(q)
        v = np.asarray(v, dtype=np.float64)
        return v - float(np.sum(v)) * q

    def tangent_basis(self, q: np.ndarray) -> np.ndarray:
        """Orthonormal basis of the tangent space (``C x (C-1)``), g-orthonormal.

        Built by Gram-Schmidt on ``e_i - e_C`` in the Fisher-Rao inner product.
        """
        q = self.q(q)
        c = q.size
        if c < 2:
            raise GeometryError("tangent basis requires at least two concepts")
        candidates = []
        for i in range(c - 1):
            vec = np.zeros(c)
            vec[i] = 1.0
            vec[-1] = -1.0
            candidates.append(vec)
        cols: list[np.ndarray] = []
        for vec in candidates:
            for basis in cols:
                vec = vec - self.inner(q, vec, basis) * basis
            norm = self.norm(q, vec)
            if norm < 1e-10:
                raise GeometryError("degenerate tangent basis")
            cols.append(vec / norm)
        return np.stack(cols, axis=1)

    def log_chart(self, q: np.ndarray) -> np.ndarray:
        """``theta_i = log q_i - log q_C``: a standard chart of the simplex."""
        """``theta_i = log q_i - log q_C``: a standard chart of the simplex."""
        q = self.q(q)
        return np.log(q[:-1]) - np.log(q[-1])

    # --------------------------------------------------------- distances
    def bhattacharyya(self, q: np.ndarray, r: np.ndarray) -> float:
        """Bhattacharyya coefficient ``sum sqrt(q r)`` (cosine of half-angle)."""
        q = self.q(q)
        r = self.q(r)
        if q.shape != r.shape:
            raise GeometryError(f"shape mismatch: {q.shape} vs {r.shape}")
        return float(np.clip(np.sum(np.sqrt(q * r)), -1.0, 1.0))

    def distance(self, q: np.ndarray, r: np.ndarray) -> float:
        """Fisher-Rao geodesic distance ``2 * arccos(BC)``."""
        bc = self.bhattacharyya(q, r)
        return float(2.0 * np.arccos(np.clip(bc, -1.0, 1.0)))

    def distance_matrix(self, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Pairwise Fisher-Rao distances between rows of ``Q`` and ``R``."""
        Q = np.asarray(Q, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)
        if Q.ndim == 1:
            Q = Q[None, :]
        if R.ndim == 1:
            R = R[None, :]
        if Q.shape[1] != R.shape[1]:
            raise GeometryError(f"concept dimension mismatch: {Q.shape} vs {R.shape}")
        bc = np.sqrt(np.clip(Q, self.floor, None)) @ np.sqrt(np.clip(R, self.floor, None)).T
        return 2.0 * np.arccos(np.clip(bc, -1.0, 1.0))

    def chordal_distance(self, q: np.ndarray, r: np.ndarray) -> float:
        """Euclidean distance in sqrt-probability coordinates (flat baseline).

        ``||sqrt(q) - sqrt(r)||_2 = sqrt(2 - 2 BC)``; it is the chord of the
        Fisher-Rao sphere, i.e. the distance a *flat* metric would report.
        """
        q = self.q(q)
        r = self.q(r)
        return float(np.linalg.norm(np.sqrt(q) - np.sqrt(r)))

    def euclidean_distance(self, q: np.ndarray, r: np.ndarray) -> float:
        """Euclidean distance in probability coordinates (flat-chart baseline).

        Unlike the chordal distance this is *not* a monotone function of the
        Bhattacharyya coefficient, so it can rank concepts differently from the
        Fisher-Rao geodesic.  It is the correct flat baseline for ranking tests.
        """
        q = self.q(q)
        r = self.q(r)
        return float(np.linalg.norm(q - r))

    def euclidean_distance_matrix(self, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
        Q = np.clip(np.asarray(Q, dtype=np.float64), self.floor, None)
        R = np.clip(np.asarray(R, dtype=np.float64), self.floor, None)
        Q = Q / Q.sum(axis=1, keepdims=True)
        R = R / R.sum(axis=1, keepdims=True)
        diff = Q[:, None, :] - R[None, :, :]
        return np.linalg.norm(diff, axis=-1)

    def euclidean_path(self, q: np.ndarray, r: np.ndarray, num_points: int = 17) -> np.ndarray:
        """Straight line in probability coordinates (convex interpolation)."""
        q = self.q(q)
        r = self.q(r)
        ts = np.linspace(0.0, 1.0, int(num_points))
        points = np.stack([(1.0 - t) * q + t * r for t in ts], axis=0)
        return points / points.sum(axis=1, keepdims=True)

    def chordal_distance_matrix(self, Q: np.ndarray, R: np.ndarray) -> np.ndarray:
        Q = np.sqrt(np.clip(np.asarray(Q, dtype=np.float64), self.floor, None))
        R = np.sqrt(np.clip(np.asarray(R, dtype=np.float64), self.floor, None))
        diff = Q[:, None, :] - R[None, :, :]
        return np.linalg.norm(diff, axis=-1)

    # --------------------------------------------------------- geodesics
    def geodesic_at(self, q: np.ndarray, r: np.ndarray, t: float) -> np.ndarray:
        """Point at parameter ``t`` on the geodesic from ``q`` to ``r``."""
        q = self.q(q)
        r = self.q(r)
        if q.shape != r.shape:
            raise GeometryError(f"shape mismatch: {q.shape} vs {r.shape}")
        u = np.sqrt(q)
        v = np.sqrt(r)
        cos_omega = float(np.clip(np.dot(u, v), -1.0, 1.0))
        omega = float(np.arccos(cos_omega))
        if omega < 1e-9:
            point = (1.0 - t) * u + t * v
        else:
            point = (np.sin((1.0 - t) * omega) * u + np.sin(t * omega) * v) / np.sin(omega)
        point = np.clip(point, 0.0, None)
        return point**2 / float(np.sum(point**2))

    def geodesic(
        self,
        q: np.ndarray,
        r: np.ndarray,
        num_points: int | None = None,
        t: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Discretised geodesic path, shape ``(num_points, C)``."""
        if t is None:
            n = int(num_points or self.geodesic_points)
            ts = np.linspace(0.0, 1.0, n)
        else:
            ts = np.asarray(t, dtype=np.float64)
        return np.stack([self.geodesic_at(q, r, float(ti)) for ti in ts], axis=0)

    def chordal_path(self, q: np.ndarray, r: np.ndarray, num_points: int = 17) -> np.ndarray:
        """Straight line in sqrt-probability coordinates (flat/Euclidean baseline).

        Points are the normalised square of ``(1-t) sqrt(q) + t sqrt(r)``, i.e.
        the Euclidean chord projected back onto the Fisher-Rao sphere.  This is
        the path a flat Euclidean geometry would generate.
        """
        q = self.q(q)
        r = self.q(r)
        if q.shape != r.shape:
            raise GeometryError(f"shape mismatch: {q.shape} vs {r.shape}")
        u = np.sqrt(q)
        v = np.sqrt(r)
        ts = np.linspace(0.0, 1.0, int(num_points))
        points = []
        for t in ts:
            point = (1.0 - t) * u + t * v
            point = np.clip(point, 0.0, None)
            points.append(point**2 / float(np.sum(point**2)))
        return np.stack(points, axis=0)

    def geodesic_length(self, points: np.ndarray) -> float:
        """Arc length of a discretised path (sum of segment distances)."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 2:
            raise GeometryError("path needs at least two points")
        return float(sum(self.distance(points[i], points[i + 1]) for i in range(points.shape[0] - 1)))

    def log_map(self, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Riemannian logarithm: tangent at ``q`` pointing to ``r``."""
        q = self.q(q)
        r = self.q(r)
        u = np.sqrt(q)
        v = np.sqrt(r)
        cos_omega = float(np.clip(np.dot(u, v), -1.0, 1.0))
        omega = float(np.arccos(cos_omega))
        if omega < 1e-9:
            return self.tangent_project(q, 2.0 * u * (v - u))
        direction = omega / np.sin(omega) * (v - cos_omega * u)
        tangent = 2.0 * u * direction
        return self.tangent_project(q, tangent)

    def exp_map(self, q: np.ndarray, v: np.ndarray, t: float = 1.0) -> np.ndarray:
        """Riemannian exponential map: walk along the geodesic with tangent ``v``."""
        q = self.q(q)
        v = self.tangent_project(q, v)
        u = np.sqrt(q)
        s = v / (2.0 * u)
        step = float(t) * float(np.linalg.norm(s))
        if step < 1e-12:
            return q
        direction = s / float(np.linalg.norm(s))
        point = np.cos(step) * u + np.sin(step) * direction
        point = np.clip(point, 0.0, None)
        return point**2 / float(np.sum(point**2))

    # -------------------------------------------------- parallel transport
    def parallel_transport(self, q_from: np.ndarray, q_to: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Parallel transport of tangent ``v`` from ``q_from`` to ``q_to``.

        On the isometric sphere the transport along the connecting great circle is

            s' = s - (<s, v_hat> / (1 + <u, v_hat>)) (u + v_hat)

        where ``u = sqrt(q_from)`` and ``s = v / (2u)``.
        """
        q_from = self.q(q_from)
        q_to = self.q(q_to)
        v = self.tangent_project(q_from, v)
        u = np.sqrt(q_from)
        v_hat = np.sqrt(q_to)
        s = v / (2.0 * u)
        denom = 1.0 + float(np.dot(u, v_hat))
        s = s - (float(np.dot(s, v_hat)) / denom) * (u + v_hat)
        tangent = 2.0 * v_hat * s
        return self.tangent_project(q_to, tangent)

    def transport_along_path(self, points: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Transport ``v`` (tangent at ``points[0]``) along a discretised path."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 2:
            raise GeometryError("path needs at least two points")
        current = self.tangent_project(points[0], v)
        for i in range(points.shape[0] - 1):
            current = self.parallel_transport(points[i], points[i + 1], current)
        return current

    def transport_loop(self, qs: Sequence[np.ndarray], v: np.ndarray) -> np.ndarray:
        """Transport around a closed loop ``qs[0] -> qs[1] -> ... -> qs[0]``."""
        if len(qs) < 3:
            raise GeometryError("a loop needs at least three vertices")
        points = [self.q(q) for q in qs]
        start = points[0]
        current = self.tangent_project(start, v)
        closed = points + [start]
        for i in range(len(closed) - 1):
            current = self.parallel_transport(closed[i], closed[i + 1], current)
        return current

    # ------------------------------------------------------- curvature
    def spherical_excess(self, q1: np.ndarray, q2: np.ndarray, q3: np.ndarray) -> float:
        """Spherical excess ``E`` of the geodetic triangle on the radius-2 sphere.

        The three unit vectors ``a = sqrt(q1)``, ``b``, ``c`` span a (at most)
        3-dimensional subspace, in which the triangle is an ordinary spherical
        triangle.  Its solid angle follows from the Gram determinant:

            tan(E/2) = sqrt(det Gram(a,b,c)) / (1 + a.b + b.c + c.a)

        For the Fisher-Rao simplex ``holonomy angle = E`` and ``area = 4 E``.
        """
        a = np.sqrt(self.q(q1))
        b = np.sqrt(self.q(q2))
        c = np.sqrt(self.q(q3))
        ab = float(np.dot(a, b))
        bc = float(np.dot(b, c))
        ca = float(np.dot(c, a))
        gram = np.array([[1.0, ab, ca], [ab, 1.0, bc], [ca, bc, 1.0]])
        numerator = float(np.sqrt(max(np.linalg.det(gram), 0.0)))
        denominator = 1.0 + ab + bc + ca
        if denominator <= 0 or numerator <= 0:
            return 0.0
        return float(2.0 * np.arctan2(numerator, denominator))

    def triangle_area(self, q1: np.ndarray, q2: np.ndarray, q3: np.ndarray) -> float:
        """Geodesic triangle area on the radius-2 Fisher-Rao sphere (``4E``)."""
        return float(self.radius**2 * self.spherical_excess(q1, q2, q3))

    def holonomy_triangle(
        self,
        q1: np.ndarray,
        q2: np.ndarray,
        q3: np.ndarray,
        concept_ids: tuple[str, str, str] = ("q1", "q2", "q3"),
    ) -> HolonomyResult:
        """Holonomy of the geodesic triangle ``q1 -> q2 -> q3 -> q1``.

        Two estimates are produced: the transport angle (numeric) and the
        spherical excess (Gauss-Bonnet).  For a correct connection they agree.
        """
        q1 = self.q(q1)
        q2 = self.q(q2)
        q3 = self.q(q3)
        v = self.log_map(q1, q2)
        norm = self.norm(q1, v)
        if norm < 1e-12:
            raise GeometryError("degenerate loop: first two vertices coincide")
        v = v / norm
        transported = self.transport_loop([q1, q2, q3], v)

        # Oriented orthonormal frame in the plane spanned by (q1->q2, q1->q3).
        e1 = v
        w3 = self.log_map(q1, q3)
        e2 = w3 - self.inner(q1, w3, e1) * e1
        e2_norm = self.norm(q1, e2)
        if e2_norm < 1e-10:
            # Degenerate triangle: pick any g-orthonormal complement.
            basis = self.tangent_basis(q1)
            for column in basis.T:
                candidate = column - self.inner(q1, column, e1) * e1
                if self.norm(q1, candidate) > 1e-10:
                    e2 = candidate
                    e2_norm = self.norm(q1, e2)
                    break
        e2 = e2 / e2_norm

        cos_angle = float(self.inner(q1, transported, e1))
        sin_angle = float(self.inner(q1, transported, e2))
        angle = float(np.arctan2(sin_angle, cos_angle))
        excess = self.spherical_excess(q1, q2, q3)
        orientation = 1 if angle >= 0 else -1
        return HolonomyResult(
            concept_ids=concept_ids,
            transport_angle_rad=angle,
            spherical_excess_rad=excess,
            area=float(self.radius**2 * excess),
            orientation=orientation,
            metadata={"transport_angle_deg": float(np.degrees(angle))},
        )

    def sectional_curvature(self) -> float:
        """Constant sectional curvature ``K = 1/4`` of the Fisher-Rao simplex."""
        return 0.25

    # ------------------------------------------------------------ information
    def entropy(self, q: np.ndarray, base: float = 2.0) -> float:
        q = self.q(q)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = -float(np.sum(q * np.log(q)))
        return value / float(np.log(base))

    def kl(self, q: np.ndarray, r: np.ndarray) -> float:
        """KL divergence ``D_KL(q || r)`` (in nats)."""
        q = self.q(q)
        r = self.q(r)
        return float(np.sum(q * (np.log(q) - np.log(r))))

    def symmetrised_kl(self, q: np.ndarray, r: np.ndarray) -> float:
        return 0.5 * (self.kl(q, r) + self.kl(r, q))

    # ------------------------------------------------------------ sampling
    def random_point(
        self, rng: np.random.Generator, n_concepts: int | None = None, concentration: float = 1.0
    ) -> np.ndarray:
        """Sample a random interior point from a Dirichlet distribution."""
        n = max(2, int(n_concepts if n_concepts is not None else concentration))
        return self.q(rng.dirichlet(np.full(n, max(float(concentration), 1e-3))))

    def mean_point(self, points: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        """Weighted Karcher mean approximated by the normalised sqrt average.

        The normalised mean of ``sqrt(q)`` is the exact barycentre only for
        small spreads; it is stable, deterministic and sufficient for prototype
        anchors (documented approximation).
        """
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2:
            raise GeometryError("mean_point expects (n_points, n_concepts)")
        w = np.ones(points.shape[0]) if weights is None else np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        psi = (np.sqrt(np.clip(points, self.floor, None)) * w[:, None]).sum(axis=0)
        psi = np.clip(psi, 0.0, None)
        return psi**2 / float(np.sum(psi**2))


@dataclass
class GeodesicBundle:
    """Convenience container for a geodesic and its scalar summaries."""

    q_start: np.ndarray
    q_end: np.ndarray
    points: np.ndarray
    length: float
    curvature: float = 0.25

    def to_dict(self) -> dict:
        return {
            "length": self.length,
            "curvature": self.curvature,
            "n_points": int(self.points.shape[0]),
            "points": self.points.tolist(),
        }
