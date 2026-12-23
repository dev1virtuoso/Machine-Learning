"""Associative dynamics: natural-gradient (replicator) relaxation on the simplex.

Theory in one paragraph
-----------------------
On a statistical manifold the natural gradient of a scalar field is
``G^{-1} grad``; for the Fisher-Rao simplex ``G^{-1}v = q * (v - <q, v>)``, so a
gradient flow becomes a *replicator equation*::

    q_dot = q * (f - <q, f>),      f = -grad U(q)

For the association problem we take the potential ``U(q) = KL(q || r)`` with
``r = q_c`` the target concept anchor.  Its natural-gradient flow is

    q_dot = q * (KL(q||r) - log q + log r),

which converges to ``r`` and defines the *relaxation path* an associative
process would follow.  The Fisher-Rao geodesic is the zero-acceleration limit of
this dynamics; comparing the two gives a measurable notion of **directional
drift** that curvature alone cannot provide.

All integration is explicit RK4 with simplex renormalisation; the module is pure
NumPy and cheap enough for interactive use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import GeometryError
from .geometry.simplex import SimplexGeometry

__all__ = ["FlowResult", "NaturalGradientFlow"]


@dataclass
class FlowResult:
    """Trajectory of a natural-gradient association relaxation."""

    times: np.ndarray
    points: np.ndarray
    hit_time: float | None
    final_kl: float
    converged: bool
    target: np.ndarray

    def to_dict(self) -> dict:
        return {
            "n_steps": int(self.points.shape[0]),
            "hit_time": self.hit_time,
            "final_kl": self.final_kl,
            "converged": self.converged,
            "times": self.times.round(6).tolist(),
            "points": self.points.round(8).tolist(),
        }


class NaturalGradientFlow:
    """Natural-gradient flow of ``KL(q || target)`` on the Fisher-Rao simplex."""

    def __init__(
        self,
        geometry: SimplexGeometry | None = None,
        dt: float = 0.02,
        max_steps: int = 2000,
        tolerance: float = 1e-7,
        record_every: int = 1,
    ) -> None:
        self.geometry = geometry or SimplexGeometry()
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.tolerance = float(tolerance)
        self.record_every = max(1, int(record_every))

    # ------------------------------------------------------------- quantities
    def kl(self, q: np.ndarray, r: np.ndarray) -> float:
        q = self.geometry.q(q)
        r = self.geometry.q(r)
        return float(np.sum(q * (np.log(q) - np.log(r))))

    def velocity(self, q: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Natural-gradient descent direction of ``KL(q || target)``.

        The result is tangent to the simplex (its entries sum to zero), so no
        projection is needed.
        """
        q = self.geometry.q(q)
        target = self.geometry.q(target)
        value = self.kl(q, target)
        velocity = q * (value - np.log(q) + np.log(target))
        # Numerical clean-up: remove round-off that would push mass off-simplex.
        velocity = velocity - velocity.mean()
        return velocity

    def direction(self, q: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Unit tangent of the relaxation flow at ``q``."""
        velocity = self.velocity(q, target)
        norm = self.geometry.norm(q, velocity)
        if norm < 1e-15:
            return np.zeros_like(velocity)
        return velocity / norm

    def drift_angle(self, q_start: np.ndarray, target: np.ndarray) -> dict:
        """Angle between the relaxation flow and the Fisher-Rao geodesic.

        ``0`` means the natural-gradient path leaves exactly along the shortest
        path; larger angles mean association is dominated by typicality drift.
        """
        q_start = self.geometry.q(q_start)
        target = self.geometry.q(target)
        flow = self.direction(q_start, target)
        geodesic = self.geometry.log_map(q_start, target)
        geodesic_norm = self.geometry.norm(q_start, geodesic)
        if geodesic_norm < 1e-15:
            return {"angle_rad": 0.0, "cosine": 1.0, "flow_norm": 0.0}
        geodesic = geodesic / geodesic_norm
        cosine = float(np.clip(self.geometry.inner(q_start, flow, geodesic), -1.0, 1.0))
        return {
            "angle_rad": float(np.arccos(cosine)),
            "cosine": cosine,
            "flow_norm": float(self.geometry.norm(q_start, flow)),
        }

    # ------------------------------------------------------------- integration
    def _step(self, q: np.ndarray, target: np.ndarray, h: float) -> np.ndarray:
        k1 = self.velocity(q, target)
        k2 = self.velocity(self._retract(q + 0.5 * h * k1), target)
        k3 = self.velocity(self._retract(q + 0.5 * h * k2), target)
        k4 = self.velocity(self._retract(q + h * k3), target)
        q_next = q + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return self._retract(q_next)

    def _retract(self, q: np.ndarray) -> np.ndarray:
        q = np.clip(np.asarray(q, dtype=np.float64), self.geometry.floor, None)
        return q / q.sum()

    def integrate(self, q_start: np.ndarray, target: np.ndarray, record: bool = True) -> FlowResult:
        """Integrate until ``KL < tolerance`` or the step budget is exhausted."""
        q = self.geometry.q(q_start)
        target = self.geometry.q(target)
        times = [0.0]
        points = [q.copy()]
        initial_kl = self.kl(q, target)
        hit_time: float | None = 0.0 if initial_kl < self.tolerance else None
        if hit_time is not None:
            # Already at (or numerically indistinguishable from) the target:
            # return the degenerate trajectory instead of burning the step budget.
            return FlowResult(
                times=np.asarray([0.0]),
                points=np.asarray([q.copy()]),
                hit_time=0.0,
                final_kl=float(initial_kl),
                converged=True,
                target=target,
            )
        time = 0.0
        for step in range(1, self.max_steps + 1):
            q = self._step(q, target, self.dt)
            time = step * self.dt
            if record and step % self.record_every == 0:
                times.append(time)
                points.append(q.copy())
            kl_now = self.kl(q, target)
            if hit_time is None and kl_now < self.tolerance:
                hit_time = time
                break
        final_kl = self.kl(q, target)
        return FlowResult(
            times=np.asarray(times, dtype=np.float64),
            points=np.asarray(points, dtype=np.float64),
            hit_time=hit_time,
            final_kl=float(final_kl),
            converged=bool(hit_time is not None),
            target=target,
        )

    def relaxation_time(self, q_start: np.ndarray, target: np.ndarray, tolerance: float | None = None) -> float:
        """Time for the associative relaxation to reach the target (``inf`` if not)."""
        old = self.tolerance
        if tolerance is not None:
            self.tolerance = float(tolerance)
        try:
            result = self.integrate(q_start, target, record=False)
        finally:
            self.tolerance = old
        return float(result.hit_time) if result.hit_time is not None else float("inf")

    def path(self, q_start: np.ndarray, target: np.ndarray, n_points: int = 17) -> np.ndarray:
        """Relaxation path resampled to ``n_points`` (for comparison with geodesics)."""
        result = self.integrate(q_start, target, record=True)
        if not result.converged:
            # Extend to the last available point and pad by the target direction.
            result = self.integrate(q_start, target, record=True)
        points = result.points
        if points.shape[0] < 2:
            raise GeometryError("relaxation flow produced a degenerate path")
        if points.shape[0] == n_points:
            return points
        # Resample by arc length in Fisher-Rao distance for a comparable
        # parameterisation with the closed-form geodesic.
        distances = np.zeros(points.shape[0])
        for i in range(1, points.shape[0]):
            distances[i] = distances[i - 1] + self.geometry.distance(points[i - 1], points[i])
        if distances[-1] < 1e-12:
            return np.repeat(points[-1][None, :], n_points, axis=0)
        targets = np.linspace(0.0, distances[-1], n_points)
        out = []
        for value in targets:
            index = int(np.searchsorted(distances, value, side="right") - 1)
            index = min(max(index, 0), points.shape[0] - 2)
            span = max(distances[index + 1] - distances[index], 1e-12)
            weight = float(np.clip((value - distances[index]) / span, 0.0, 1.0))
            blended = (1.0 - weight) * points[index] + weight * points[index + 1]
            blended = np.clip(blended, self.geometry.floor, None)
            out.append(blended / blended.sum())
        return np.stack(out, axis=0)
