"""Tests for the numerical Riemannian manifold machinery.

The three analytic model manifolds (flat plane, unit sphere via stereographic
projection, hyperbolic plane) have known sectional curvature, so they serve as
ground truth for the finite-difference connection.  Curvature tolerances are
1e-3 for the exact sectional-curvature formula and 1e-2 where a finite
difference / integration estimate is involved.
"""

from __future__ import annotations

import numpy as np
import pytest

from frad.errors import GeometryError
from frad.geometry.riemannian import (
    RiemannianManifold,
    SimplexPullbackManifold,
    numerical_jacobian,
)


def _flat_metric(theta: np.ndarray) -> np.ndarray:
    return np.eye(2)


def _sphere_metric(theta: np.ndarray) -> np.ndarray:
    # Stereographic chart of the unit sphere: K = +1.
    return 4.0 / (1.0 + float(theta @ theta)) ** 2 * np.eye(2)


def _hyperbolic_metric(theta: np.ndarray) -> np.ndarray:
    # Poincare-disc metric in the same conformal chart: K = -1.
    return 4.0 / (1.0 - float(theta @ theta)) ** 2 * np.eye(2)


def _softmax(theta: np.ndarray) -> np.ndarray:
    shifted = np.exp(theta - np.max(theta))
    return shifted / shifted.sum()


def test_flat_metric_has_zero_curvature_and_straight_geodesics() -> None:
    manifold = RiemannianManifold(_flat_metric, dim=2)
    theta = np.array([0.3, -0.2])
    u, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    report = manifold.sectional_curvature(theta, u, v)
    assert report.value == pytest.approx(0.0, abs=1e-12)
    assert report.method == "riemann_tensor"
    assert report.reliable
    assert np.allclose(manifold.christoffel(theta), 0.0, atol=1e-12)

    start = np.array([0.1, -0.2])
    end = np.array([0.9, 0.7])
    path = manifold.geodesic(start, end, n_points=9)
    straight = np.linspace(0.0, 1.0, 9)[:, None] * (end - start) + start
    assert np.max(np.abs(path - straight)) < 1e-8
    assert manifold.path_length(path) == pytest.approx(np.linalg.norm(end - start), rel=1e-10)


def test_sphere_stereographic_metric_has_unit_curvature() -> None:
    manifold = RiemannianManifold(_sphere_metric, dim=2)
    directions = ((np.array([1.0, 0.3]), np.array([0.2, 1.0])), (np.array([1.0, 0.0]), np.array([0.0, 1.0])))

    for theta in (np.array([0.0, 0.0]), np.array([0.3, -0.2]), np.array([-0.6, 0.4])):
        for u, v in directions:
            report = manifold.sectional_curvature(theta, u, v)
            assert report.value == pytest.approx(1.0, abs=1e-3)
            assert report.reliable


def test_hyperbolic_metric_has_negative_unit_curvature() -> None:
    manifold = RiemannianManifold(_hyperbolic_metric, dim=2)
    for theta in (np.array([0.0, 0.0]), np.array([0.2, -0.1]), np.array([-0.5, 0.4])):
        report = manifold.sectional_curvature(theta, np.array([1.0, 0.3]), np.array([0.2, 1.0]))
        assert report.value == pytest.approx(-1.0, abs=1e-2)


def test_exp_map_inverts_log_map_on_curved_manifolds() -> None:
    flat = RiemannianManifold(_flat_metric, dim=2)
    sphere = RiemannianManifold(_sphere_metric, dim=2)
    hyperbolic = RiemannianManifold(_hyperbolic_metric, dim=2)

    cases = (
        (flat, np.array([0.1, 0.2]), np.array([0.5, 0.3])),
        (sphere, np.array([0.2, 0.1]), np.array([0.45, 0.25])),
        (hyperbolic, np.array([0.2, 0.1]), np.array([0.35, 0.22])),
    )
    for manifold, start, target in cases:
        velocity = manifold.log_map(start, target)
        assert manifold.exp_map(start, velocity) == pytest.approx(target, rel=0.0, abs=1e-6)
        # The exponential map stays a geodesic: the log of the endpoint returns
        # the same initial velocity.
        assert manifold.log_map(start, manifold.exp_map(start, velocity)) == pytest.approx(
            velocity, rel=0.0, abs=1e-5
        )


def test_numerical_jacobian_matches_analytic_derivative() -> None:
    def function(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] ** 2, x[0] * x[1], np.sin(x[1])])

    point = np.array([2.0, 0.3])
    jacobian = numerical_jacobian(function, point)
    analytic = np.array([[2.0 * point[0], 0.0], [point[1], point[0]], [0.0, np.cos(point[1])]])
    assert np.allclose(jacobian, analytic, atol=1e-7)


def test_simplex_pullback_metric_matches_closed_form_fisher_information() -> None:
    # theta -> softmax(theta) with three chart coordinates and three classes has
    # one redundant direction, so the metric is rank 2; the eigenvalue floor
    # keeps it positive definite.
    manifold = SimplexPullbackManifold(_softmax, dim=3)
    theta = np.array([0.3, -0.2, 0.1])
    q = _softmax(theta)

    metric = manifold.metric(theta)
    assert metric.shape == (3, 3)
    assert np.allclose(metric, metric.T, atol=1e-15)
    analytic = np.diag(q) - np.outer(q, q)
    assert np.allclose(metric, analytic, atol=1e-6)
    assert np.all(np.linalg.eigvalsh(metric) > 0.0)
    assert manifold.distribution(theta) == pytest.approx(q, rel=0.0, abs=1e-12)
    assert manifold.jacobian(theta).shape == (3, 3)


def test_manifold_rejects_invalid_shapes() -> None:
    with pytest.raises(GeometryError, match="metric_fn returned shape"):
        RiemannianManifold(lambda theta: np.eye(3), dim=2).metric(np.zeros(2))
    with pytest.raises(GeometryError, match="theta must have shape"):
        RiemannianManifold(_flat_metric, dim=2).metric(np.zeros(3))
    with pytest.raises(GeometryError, match="n_points"):
        RiemannianManifold(_flat_metric, dim=2).geodesic(np.zeros(2), np.ones(2), n_points=2)
    with pytest.raises(GeometryError, match="linearly dependent"):
        RiemannianManifold(_flat_metric, dim=2).sectional_curvature(
            np.zeros(2), np.array([1.0, 0.0]), np.array([1.0, 0.0])
        )
    with pytest.raises(GeometryError, match="invalid distribution"):
        SimplexPullbackManifold(lambda theta: np.array([1.0, -0.5]), dim=2).distribution(np.zeros(2))


def test_curvature_from_holonomy_is_zero_on_flat_space() -> None:
    manifold = RiemannianManifold(_flat_metric, dim=2)
    report = manifold.curvature_from_holonomy(
        np.array([0.2, 0.1]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), scale=0.05
    )
    assert report.value == pytest.approx(0.0, abs=1e-12)
    assert report.holonomy_angle == pytest.approx(0.0, abs=1e-12)


# Regression test for the 2026-12 curvature_from_holonomy loop-assembly bug.
def test_curvature_from_holonomy_matches_sectional_curvature_on_sphere() -> None:
    manifold = RiemannianManifold(_sphere_metric, dim=2)
    report = manifold.curvature_from_holonomy(
        np.array([0.2, 0.1]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), scale=0.01
    )
    assert report.value == pytest.approx(1.0, abs=1e-2)
