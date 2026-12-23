"""Association observables derived from Fisher-Rao geometry.

Each function here is a *definition* of a measurable quantity, written down once
and shared by the CLI, the API, the experiments and the docs.  Keeping them in a
pure, backend-free module means the theory can be tested independently of any
model.

Definitions
-----------
association strength   S(a, c) = exp(-d_FR(q_a, q_c) / tau)
semantic potential     Phi(q)  = -log sum_c pi_c q_c        (surprisal wrt prior pi)
directionality         D(a, c) = (Phi(q_a) - Phi(q_c)) / d_FR(q_a, q_c)
                       D > 0: the association moves towards *typical* concepts
                       (downhill in surprisal); D < 0: towards surprising ones.
path surprise          mean Phi along the geodesic, in nats
holonomy               rotation of a tangent vector transported around a
                       geodesic triangle = spherical excess (Gauss-Bonnet)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.simplex import SimplexGeometry
from ..types import HolonomyResult

__all__ = [
    "association_strength",
    "semantic_potential",
    "directionality",
    "path_surprise",
    "holonomy_report",
    "holonomy_stability",
    "DirectionalityResult",
]


def association_strength(distance: float, temperature: float = 0.25) -> float:
    """Map geodesic length to an association strength in ``(0, 1]``.

    Exponential decay is the maximum-entropy choice: it is monotone,
    dimension-free and additive (``S(a,c) = S(a,b) * S(b,c)`` on a geodesic),
    which is exactly the product rule an association *chain* should obey.
    """
    if temperature <= 0:
        raise ValueError("strength temperature must be positive")
    return float(np.exp(-max(float(distance), 0.0) / float(temperature)))


def semantic_potential(q: np.ndarray, prior: np.ndarray) -> float:
    """Surprisal of a distribution under the concept prior: ``-log <pi, q>``."""
    q = np.asarray(q, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    expectation = float(np.dot(prior, q))
    return float(-np.log(max(expectation, 1e-300)))


@dataclass
class DirectionalityResult:
    """Signed directionality of one association with its components."""

    value: float
    potential_source: float
    potential_target: float
    distance: float
    interpretation: str

    def to_dict(self) -> dict:
        return {
            "value": self.value,
            "potential_source": self.potential_source,
            "potential_target": self.potential_target,
            "distance": self.distance,
            "interpretation": self.interpretation,
        }


def directionality(
    q_source: np.ndarray,
    q_target: np.ndarray,
    prior: np.ndarray,
    distance: float | None = None,
    geometry: SimplexGeometry | None = None,
) -> DirectionalityResult:
    """Directionality observable ``(Phi_source - Phi_target) / d``.

    Riemannian distance itself is symmetric, so directionality cannot come from
    the metric alone: it comes from the *semantic potential* (the concept prior).
    This is the geometric statement of the familiar fact that associations flow
    more easily towards typical concepts than towards idiosyncratic ones.
    """
    geometry = geometry or SimplexGeometry()
    q_source = geometry.q(q_source)
    q_target = geometry.q(q_target)
    prior = np.asarray(prior, dtype=np.float64)
    prior = prior / prior.sum()
    d = geometry.distance(q_source, q_target) if distance is None else float(distance)
    phi_source = semantic_potential(q_source, prior)
    phi_target = semantic_potential(q_target, prior)
    value = (phi_source - phi_target) / max(d, 1e-12)
    if value > 1e-3:
        interpretation = "downhill (towards typical concepts)"
    elif value < -1e-3:
        interpretation = "uphill (towards surprising concepts)"
    else:
        interpretation = "neutral"
    return DirectionalityResult(
        value=float(value),
        potential_source=float(phi_source),
        potential_target=float(phi_target),
        distance=float(d),
        interpretation=interpretation,
    )


def path_surprise(path_points: np.ndarray, prior: np.ndarray) -> float:
    """Mean surprisal under the prior along a discretised association path."""
    points = np.asarray(path_points, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    prior = prior / prior.sum()
    values = [semantic_potential(q, prior) for q in points]
    return float(np.mean(values))


def holonomy_report(holonomy: HolonomyResult) -> dict:
    """Summarise a :class:`HolonomyResult` with the Gauss-Bonnet validation."""
    payload = holonomy.to_dict()
    payload["curvature_estimate"] = float(holonomy.spherical_excess_rad / max(holonomy.area, 1e-12))
    payload["theory_curvature"] = 0.25
    payload["consistent"] = bool(holonomy.gauss_bonnet_relative_error < 1e-6)
    return payload


def holonomy_stability(
    q1: np.ndarray,
    q2: np.ndarray,
    q3: np.ndarray,
    geometry: SimplexGeometry,
    concentration: float = 500.0,
    n_samples: int = 64,
    seed: int = 0,
) -> dict:
    """Bootstrap-like stability of the holonomy under distribution noise.

    The Fisher-Rao simplex has constant curvature ``K = 1/4``; this statistic
    asks how strongly *estimation noise* in the three distributions perturbs the
    measured ``angle / area`` ratio.  A large standard deviation flags that the
    recovered geometry is not trustworthy at the current sample size.
    """
    rng = np.random.default_rng(seed)
    ratios: list[float] = []
    angles: list[float] = []
    for _ in range(max(1, int(n_samples))):
        points = []
        for q in (q1, q2, q3):
            q = geometry.q(q)
            sample = rng.dirichlet(np.clip(q * concentration, 1e-6, None))
            points.append(geometry.q(sample))
        report = geometry.holonomy_triangle(*points)
        ratios.append(report.spherical_excess_rad / max(report.area, 1e-12))
        angles.append(report.spherical_excess_rad)
    return {
        "n_samples": int(n_samples),
        "concentration": float(concentration),
        "angle_mean": float(np.mean(angles)),
        "angle_std": float(np.std(angles)),
        "curvature_ratio_mean": float(np.mean(ratios)),
        "curvature_ratio_std": float(np.std(ratios)),
        "theory_curvature": 0.25,
        "anomaly": float(abs(np.mean(ratios) - 0.25) + np.std(ratios)),
    }
