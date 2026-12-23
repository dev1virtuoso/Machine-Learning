"""Generic numerical Riemannian geometry for low-dimensional parameter charts.

The exact, closed-form geometry of the concept simplex lives in
:mod:`frad.geometry.simplex`.  This module complements it with the *embedding
level*: given a smooth map ``theta -> q(theta)`` into the simplex (for example
"audio embedding -> predicted concept distribution"), it computes the pullback
Fisher-Rao metric and the derived connection numerically.

Everything here is finite-difference based and therefore intended for small
charts (``dim <= 16``) used as *diagnostics*: metric conditioning, curvature
anomaly, connection holonomy, geodesic deviation.  It is not on the latency
critical path.

Coordinates are plain ``R^k`` vectors; the metric is supplied by a callable so
the same machinery validates analytic test manifolds (sphere, hyperbolic plane,
flat space) in the test-suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from ..errors import GeometryError

__all__ = [
    "RiemannianManifold",
    "SimplexPullbackManifold",
    "CurvatureReport",
    "numerical_jacobian",
]

Array = np.ndarray


def numerical_jacobian(fn: Callable[[Array], Array], x: Array, step: float = 1e-6) -> Array:
    """Central-difference Jacobian of ``fn`` at ``x`` (shape ``(out, in)``)."""
    x = np.asarray(x, dtype=np.float64)
    base = np.asarray(fn(x), dtype=np.float64).reshape(-1)
    jac = np.zeros((base.size, x.size), dtype=np.float64)
    for i in range(x.size):
        h = step * max(1.0, abs(float(x[i])))
        xp = x.copy()
        xm = x.copy()
        xp[i] += h
        xm[i] -= h
        jac[:, i] = (np.asarray(fn(xp), dtype=np.float64).reshape(-1) - np.asarray(fn(xm), dtype=np.float64).reshape(-1)) / (
            2.0 * h
        )
    return jac


@dataclass
class CurvatureReport:
    """Sectional curvature estimate plus a reliability flag."""

    value: float
    area: float
    holonomy_angle: float
    method: str
    condition_number: float
    reliable: bool

    def to_dict(self) -> dict:
        return {
            "curvature": self.value,
            "area": self.area,
            "holonomy_angle": self.holonomy_angle,
            "method": self.method,
            "condition_number": self.condition_number,
            "reliable": self.reliable,
        }


class RiemannianManifold:
    """A ``k``-dimensional manifold with a numerically evaluated metric.

    Parameters
    ----------
    metric_fn:
        ``theta -> (k, k)`` symmetric positive-definite matrix.
    dim:
        Chart dimension ``k``.
    eps:
        Eigenvalue floor used to regularise ill-conditioned metrics.
    fd_step:
        Relative step for finite differences.
    """

    def __init__(
        self,
        metric_fn: Callable[[Array], Array],
        dim: int,
        eps: float = 1e-9,
        fd_step: float = 1e-5,
    ) -> None:
        self._metric_fn = metric_fn
        self.dim = int(dim)
        self.eps = float(eps)
        self.fd_step = float(fd_step)

    # ------------------------------------------------------------ metric
    def metric(self, theta: Array) -> Array:
        theta = self._as_theta(theta)
        raw = np.asarray(self._metric_fn(theta), dtype=np.float64)
        if raw.shape != (self.dim, self.dim):
            raise GeometryError(f"metric_fn returned shape {raw.shape}, expected {(self.dim, self.dim)}")
        sym = 0.5 * (raw + raw.T)
        # Symmetric eigenvalue floor: keeps the connection defined for
        # near-singular pullbacks (e.g. an almost-collapsed concept head).
        if np.min(np.linalg.eigvalsh(sym)) < self.eps:
            values, vectors = np.linalg.eigh(sym)
            values = np.clip(values, self.eps, None)
            sym = (vectors * values) @ vectors.T
        return sym

    def condition_number(self, theta: Array) -> float:
        values = np.linalg.eigvalsh(self.metric(theta))
        return float(np.max(values) / max(float(np.min(values)), self.eps))

    def inverse_metric(self, theta: Array) -> Array:
        return np.linalg.inv(self.metric(theta))

    def inner(self, theta: Array, u: Array, v: Array) -> float:
        return float(u @ self.metric(theta) @ v)

    def norm(self, theta: Array, v: Array) -> float:
        return float(np.sqrt(max(self.inner(theta, v, v), 0.0)))

    def _as_theta(self, theta: Array) -> Array:
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.dim,):
            raise GeometryError(f"theta must have shape ({self.dim},), got {theta.shape}")
        return theta

    # ------------------------------------------------------- connection
    def metric_derivative(self, theta: Array) -> Array:
        """``dG[k, i, j] = dG_ij / dtheta_k`` via central differences."""
        theta = self._as_theta(theta)
        deriv = np.zeros((self.dim, self.dim, self.dim), dtype=np.float64)
        for k in range(self.dim):
            h = self.fd_step * max(1.0, abs(float(theta[k])))
            tp = theta.copy()
            tm = theta.copy()
            tp[k] += h
            tm[k] -= h
            deriv[k] = (self.metric(tp) - self.metric(tm)) / (2.0 * h)
        return deriv

    def christoffel(self, theta: Array) -> Array:
        """Christoffel symbols ``Gamma[k, i, j]`` of the Levi-Civita connection."""
        theta = self._as_theta(theta)
        g = self.metric(theta)
        g_inv = np.linalg.inv(g)
        dg = self.metric_derivative(theta)
        gamma = np.zeros((self.dim, self.dim, self.dim), dtype=np.float64)
        for k in range(self.dim):
            for i in range(self.dim):
                for j in range(self.dim):
                    total = 0.0
                    for l in range(self.dim):
                        total += g_inv[k, l] * (dg[i, j, l] + dg[j, i, l] - dg[l, i, j])
                    gamma[k, i, j] = 0.5 * total
        return gamma

    # --------------------------------------------------------- geodesics
    def geodesic(self, theta0: Array, theta1: Array, n_points: int = 9, max_nfev: int = 4000) -> Array:
        """Discrete geodesic between two chart points (boundary-value problem).

        Solves the geodesic equation ``x'' + Gamma(x)[x', x'] = 0`` by
        collocation with a nonlinear least-squares solver.  The returned array
        has shape ``(n_points, dim)``.
        """
        theta0 = self._as_theta(theta0)
        theta1 = self._as_theta(theta1)
        if n_points < 3:
            raise GeometryError("n_points must be >= 3")
        h = 1.0 / (n_points - 1)
        guess = np.linspace(0.0, 1.0, n_points)[:, None] * (theta1 - theta0)[None, :] + theta0[None, :]
        interior0 = guess[1:-1].reshape(-1)

        def residual(flat: Array) -> Array:
            interior = flat.reshape(n_points - 2, self.dim)
            xs = np.vstack([theta0[None, :], interior, theta1[None, :]])
            res = np.zeros((n_points - 2, self.dim), dtype=np.float64)
            for i in range(1, n_points - 1):
                gamma = self.christoffel(xs[i])
                velocity = (xs[i + 1] - xs[i - 1]) / (2.0 * h)
                acceleration = (xs[i + 1] - 2.0 * xs[i] + xs[i - 1]) / (h * h)
                res[i - 1] = acceleration + np.einsum("kij,i,j->k", gamma, velocity, velocity)
            return res.reshape(-1)

        solution = least_squares(residual, interior0, method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=max_nfev)
        if not solution.success:
            raise GeometryError(f"geodesic solver did not converge: {solution.message}")
        xs = np.vstack([theta0[None, :], solution.x.reshape(n_points - 2, self.dim), theta1[None, :]])
        return xs

    def path_length(self, path: Array) -> float:
        """Length of a discretised chart path under the metric."""
        path = np.asarray(path, dtype=np.float64)
        total = 0.0
        for i in range(path.shape[0] - 1):
            mid = 0.5 * (path[i] + path[i + 1])
            delta = path[i + 1] - path[i]
            total += float(np.sqrt(max(delta @ self.metric(mid) @ delta, 0.0)))
        return total

    def exp_map(self, theta: Array, velocity: Array, steps: int = 24) -> Array:
        """Exponential map by integrating the geodesic ODE with RK4."""
        theta = self._as_theta(theta)
        velocity = np.asarray(velocity, dtype=np.float64)
        if velocity.shape != (self.dim,):
            raise GeometryError(f"velocity must have shape ({self.dim},)")
        x = theta.copy()
        v = velocity.copy()
        h = 1.0 / steps

        def rhs(x_: Array, v_: Array) -> tuple[Array, Array]:
            gamma = self.christoffel(x_)
            accel = -np.einsum("kij,i,j->k", gamma, v_, v_)
            return v_, accel

        for _ in range(steps):
            k1x, k1v = rhs(x, v)
            k2x, k2v = rhs(x + 0.5 * h * k1x, v + 0.5 * h * k1v)
            k3x, k3v = rhs(x + 0.5 * h * k2x, v + 0.5 * h * k2v)
            k4x, k4v = rhs(x + h * k3x, v + h * k3v)
            x = x + (h / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        return x

    def log_map(self, theta: Array, target: Array) -> Array:
        """Inverse of :meth:`exp_map`, solved by nonlinear least squares."""
        theta = self._as_theta(theta)
        target = self._as_theta(target)

        def residual(v: Array) -> Array:
            return self.exp_map(theta, v) - target

        start = target - theta
        solution = least_squares(residual, start, method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
        if not solution.success:
            raise GeometryError(f"log_map did not converge: {solution.message}")
        return solution.x

    # --------------------------------------------------- transport/holonomy
    def parallel_transport(self, path: Array, velocity: Array) -> Array:
        """Parallel transport of a vector along a discretised path."""
        path = np.asarray(path, dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != self.dim:
            raise GeometryError(f"path must have shape (n, {self.dim})")
        current = np.asarray(velocity, dtype=np.float64)
        for i in range(path.shape[0] - 1):
            segment = path[i + 1] - path[i]
            # RK4 on dv/dt = -Gamma(v, dx/dt) with x linear on the segment.
            h = 1.0

            def rhs(v_: Array, x_: Array) -> Array:
                gamma = self.christoffel(x_)
                return -np.einsum("kij,i,j->k", gamma, v_, segment)

            k1 = rhs(current, path[i])
            k2 = rhs(current + 0.5 * h * k1, path[i] + 0.5 * segment)
            k3 = rhs(current + 0.5 * h * k2, path[i] + 0.5 * segment)
            k4 = rhs(current + h * k3, path[i + 1])
            current = current + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return current

    def geodesic_loop(self, a: Array, b: Array, c: Array, n_points: int = 7) -> Array:
        """Closed geodesic triangle ``a -> b -> c -> a`` (excluding duplicated a)."""
        ab = self.geodesic(a, b, n_points)[:-1]
        bc = self.geodesic(b, c, n_points)[:-1]
        ca = self.geodesic(c, a, n_points)[:-1]
        return np.vstack([ab, bc, ca, a[None, :]])

    def holonomy_triangle(self, a: Array, b: Array, c: Array, n_points: int = 7) -> float:
        """Rotation angle of a tangent vector parallel-transported around a loop."""
        a = self._as_theta(a)
        b = self._as_theta(b)
        c = self._as_theta(c)
        loop = self.geodesic_loop(a, b, c, n_points=n_points)
        v = self.log_map(a, b)
        if self.norm(a, v) < 1e-12:
            raise GeometryError("degenerate loop: first two vertices coincide")
        v = v / self.norm(a, v)
        transported = self.parallel_transport(loop, v)
        return float(self._rotation_angle(a, v, transported))

    def _rotation_angle(self, base: Array, e1: Array, transported: Array) -> float:
        """Angle of a transported vector in the oriented 2-plane it defines."""
        g = self.metric(base)
        e1 = e1 / np.sqrt(e1 @ g @ e1)
        w = transported - (transported @ g @ e1) * e1
        # Build a second basis vector orthogonal to e1 (Euclidean is fine: any
        # unit vector completes the frame; the metric is used for the coefficients).
        candidates = np.eye(self.dim)
        e2 = None
        for candidate in candidates:
            w = candidate - (candidate @ g @ e1) * e1
            if np.linalg.norm(w) > 1e-8:
                e2 = w / np.sqrt(w @ g @ w)
                break
        if e2 is None:
            return 0.0
        cosine = float(transported @ g @ e1)
        sine = float(transported @ g @ e2)
        return float(np.arctan2(sine, cosine))

    # ---------------------------------------------------------- curvature
    def sectional_curvature(self, theta: Array, u: Array, v: Array, h: float | None = None) -> CurvatureReport:
        """Sectional curvature ``K(u, v)`` from the Riemann tensor.

        Uses ``K = <R(u,v)v, u> / (|u|^2 |v|^2 - <u,v>^2)`` with the Riemann
        tensor assembled from first derivatives of the Christoffel symbols.
        """
        theta = self._as_theta(theta)
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        step = self.fd_step * (h or 1.0)
        gamma0 = self.christoffel(theta)
        dgamma = np.zeros((self.dim, self.dim, self.dim, self.dim))  # dgamma[m, k, i, j] = d_m Gamma^k_ij
        for m in range(self.dim):
            hh = step * max(1.0, abs(float(theta[m])))
            tp = theta.copy()
            tm = theta.copy()
            tp[m] += hh
            tm[m] -= hh
            dgamma[m] = (self.christoffel(tp) - self.christoffel(tm)) / (2.0 * hh)
        # R^k_{i j l} v^j v^l  contracted form: R(u,v)v
        # R^k_{i j l} = d_i Gamma^k_{j l} - d_j Gamma^k_{i l} + Gamma^k_{i m} Gamma^m_{j l} - Gamma^k_{j m} Gamma^m_{i l}
        r_u_v_v = np.zeros(self.dim)
        for k in range(self.dim):
            total = 0.0
            for i in range(self.dim):
                for j in range(self.dim):
                    for l in range(self.dim):
                        riemann = (
                            dgamma[i, k, j, l]
                            - dgamma[j, k, i, l]
                            + np.einsum("m,m->", gamma0[k, i, :], gamma0[:, j, l])
                            - np.einsum("m,m->", gamma0[k, j, :], gamma0[:, i, l])
                        )
                        total += riemann * u[i] * v[j] * v[l]
            r_u_v_v[k] = total
        g = self.metric(theta)
        numerator = float(r_u_v_v @ g @ u)
        norm_u2 = float(u @ g @ u)
        norm_v2 = float(v @ g @ v)
        uv = float(u @ g @ v)
        denom = norm_u2 * norm_v2 - uv * uv
        if abs(denom) < 1e-14:
            raise GeometryError("u and v are linearly dependent; sectional curvature undefined")
        value = numerator / denom
        condition = self.condition_number(theta)
        return CurvatureReport(
            value=float(value),
            area=float(abs(denom) ** 0.5),
            holonomy_angle=float("nan"),
            method="riemann_tensor",
            condition_number=condition,
            reliable=condition < 1e8,
        )

    def curvature_from_holonomy(
        self,
        theta: Array,
        u: Array,
        v: Array,
        scale: float = 0.05,
        n_points: int = 7,
    ) -> CurvatureReport:
        """Curvature estimated by ``holonomy / area`` of a small geodesic loop.

        This is the operational definition: curvature is what a transported
        vector records after a round trip.  Robust for diagnostics where the
        metric is only known numerically.
        """
        theta = self._as_theta(theta)
        eps = float(scale) * max(self.norm(theta, np.asarray(u)), 1e-6)
        eps_v = float(scale) * max(self.norm(theta, np.asarray(v)), 1e-6)
        u_hat = np.asarray(u) / max(np.linalg.norm(u), 1e-12) * eps
        v_hat = np.asarray(v) / max(np.linalg.norm(v), 1e-12) * eps_v
        # Geodesic parallelogram: a -> b -> c -> d -> a.  Build it from four
        # segments explicitly; reusing geodesic_loop() would close the triangle
        # early and introduce a discontinuous jump.
        a = theta
        b = self.exp_map(a, u_hat)
        d = self.exp_map(a, v_hat)
        c = self.exp_map(b, v_hat)
        segments = [
            self.geodesic(a, b, n_points),
            self.geodesic(b, c, n_points),
            self.geodesic(c, d, n_points),
            self.geodesic(d, a, n_points),
        ]
        loop = np.vstack([segments[0]] + [segment[1:] for segment in segments[1:]])
        if not np.allclose(loop[-1], a, atol=1e-9):
            loop = np.vstack([loop, a[None, :]])
        tangent = self.log_map(a, b)
        if self.norm(a, tangent) < 1e-12:
            raise GeometryError("degenerate parallelogram")
        tangent = tangent / self.norm(a, tangent)
        transported = self.parallel_transport(loop, tangent)
        angle = abs(self._rotation_angle(a, tangent, transported))
        # Area of the geodesic parallelogram ~ |u_hat x v_hat| in the tangent plane.
        gram = np.array(
            [
                [u_hat @ self.metric(a) @ u_hat, u_hat @ self.metric(a) @ v_hat],
                [u_hat @ self.metric(a) @ v_hat, v_hat @ self.metric(a) @ v_hat],
            ]
        )
        area = float(np.sqrt(max(np.linalg.det(gram), 1e-24)))
        value = angle / area
        condition = self.condition_number(a)
        return CurvatureReport(
            value=float(value),
            area=area,
            holonomy_angle=float(angle),
            method="holonomy",
            condition_number=condition,
            reliable=condition < 1e8 and area > 1e-10,
        )


class SimplexPullbackManifold(RiemannianManifold):
    """Pullback of the Fisher-Rao metric through ``theta -> q(theta)``.

    ``q(theta)`` must return a strictly positive probability vector.  The metric is

        G_ij(theta) = sum_c (1 / q_c) (dq_c/dtheta_i)(dq_c/dtheta_j),

    i.e. the Fisher information of the induced concept distribution with
    respect to the chart coordinates.
    """

    def __init__(
        self,
        map_fn: Callable[[Array], Array],
        dim: int,
        floor: float = 1e-9,
        eps: float = 1e-9,
        fd_step: float = 1e-5,
    ) -> None:
        self._map_fn = map_fn
        self.floor = float(floor)
        super().__init__(metric_fn=self._metric_from_map, dim=dim, eps=eps, fd_step=fd_step)

    def distribution(self, theta: Array) -> Array:
        theta = self._as_theta(theta)
        q = np.asarray(self._map_fn(theta), dtype=np.float64)
        if q.ndim != 1:
            raise GeometryError(f"map_fn must return a 1-D distribution, got shape {q.shape}")
        if np.any(q < 0) or not np.all(np.isfinite(q)):
            raise GeometryError("map_fn returned an invalid distribution")
        q = np.clip(q / q.sum(), self.floor, None)
        return q / q.sum()

    def jacobian(self, theta: Array) -> Array:
        """``dq/dtheta`` with shape ``(n_concepts, dim)``."""
        return numerical_jacobian(self.distribution, self._as_theta(theta), step=self.fd_step)

    def _metric_from_map(self, theta: Array) -> Array:
        q = self.distribution(theta)
        jac = numerical_jacobian(self.distribution, theta, step=self.fd_step)
        return (jac / np.sqrt(q)[:, None]).T @ (jac / np.sqrt(q)[:, None])

    def fisher_information(self, theta: Array) -> Array:
        """Alias for :meth:`metric` in information-geometric notation."""
        return self.metric(theta)
