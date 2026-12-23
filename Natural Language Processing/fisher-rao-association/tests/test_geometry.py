"""Tests for the exact Fisher-Rao geometry on the probability simplex.

Every identity asserted here is available in closed form through the isometric
``q -> 2 sqrt(q)`` map onto the radius-2 sphere, so the tolerances are tight
(1e-8 or better) except where a finite difference / transport estimate is
involved.
"""

from __future__ import annotations

import numpy as np
import pytest

from frad.errors import GeometryError
from frad.geometry.simplex import SimplexGeometry, simplex_floor

N_CONCEPTS = 4


@pytest.fixture()
def geom() -> SimplexGeometry:
    return SimplexGeometry(floor=1e-12, geodesic_points=17)


def _random_points(geom: SimplexGeometry, rng: np.random.Generator, n: int, alpha: float = 1.5):
    return [geom.q(rng.dirichlet(np.full(N_CONCEPTS, alpha))) for _ in range(n)]


# ---------------------------------------------------------------- distances
def test_distance_is_symmetric_nonnegative_and_vanishes_only_at_identity(geom, rng) -> None:
    q, r = _random_points(geom, rng, 2)

    assert geom.distance(q, r) > 0.0
    # Bhattacharyya distance is exactly symmetric.
    assert geom.distance(q, r) == pytest.approx(geom.distance(r, q), rel=1e-12, abs=1e-12)
    # d(q, q) = 0.
    assert geom.distance(q, q) == pytest.approx(0.0, abs=1e-8)


def test_chordal_distance_is_bounded_by_fisher_rao_distance(geom, rng) -> None:
    pairs = [(q, r) for q, r in zip(*[iter(_random_points(geom, rng, 6))] * 2, strict=False)]
    pairs.append((geom.q(np.full(N_CONCEPTS, 1.0 / N_CONCEPTS)), _random_points(geom, rng, 1)[0]))

    for q, r in pairs:
        chordal = geom.chordal_distance(q, r)
        fisher = geom.distance(q, r)
        assert chordal >= 0.0
        assert chordal <= fisher + 1e-12
        # Closed form: ||sqrt(q) - sqrt(r)||^2 = 2 - 2 * BC.
        assert chordal**2 == pytest.approx(2.0 - 2.0 * geom.bhattacharyya(q, r), rel=1e-10, abs=1e-12)


# ---------------------------------------------------------------- geodesics
def test_geodesic_interpolates_between_endpoints(geom, rng) -> None:
    q, r = _random_points(geom, rng, 2)

    assert np.allclose(geom.geodesic_at(q, r, 0.0), q, atol=1e-12, rtol=0.0)
    assert np.allclose(geom.geodesic_at(q, r, 1.0), r, atol=1e-12, rtol=0.0)
    # Every point on the path is a probability vector.
    path = geom.geodesic(q, r, num_points=17)
    assert path.shape == (17, N_CONCEPTS)
    assert np.all(path >= 0.0)
    assert np.allclose(path.sum(axis=1), 1.0, atol=1e-12)


def test_geodesic_length_equals_fisher_rao_distance(geom, rng) -> None:
    q, r = _random_points(geom, rng, 2)
    path = geom.geodesic(q, r, num_points=101)

    length = geom.geodesic_length(path)
    distance = geom.distance(q, r)
    assert length == pytest.approx(distance, rel=1e-9, abs=1e-10)


def test_exp_map_inverts_log_map(geom, rng) -> None:
    for _ in range(3):
        q, r = _random_points(geom, rng, 2)
        v = geom.log_map(q, r)
        assert geom.exp_map(q, v) == pytest.approx(r, rel=0.0, abs=1e-10)


# ------------------------------------------------------- parallel transport
def test_parallel_transport_preserves_norm(geom, rng) -> None:
    q, r = _random_points(geom, rng, 2)
    v = geom.log_map(q, r)

    transported = geom.parallel_transport(q, r, v)
    assert geom.norm(q, v) == pytest.approx(geom.norm(r, transported), rel=1e-10, abs=1e-12)
    # The result is a tangent vector (ambient entries sum to zero).
    assert np.sum(transported) == pytest.approx(0.0, abs=1e-12)


def test_parallel_transport_back_and_forth_is_identity(geom, rng) -> None:
    q, r = _random_points(geom, rng, 2)
    v = geom.log_map(q, r)

    there = geom.parallel_transport(q, r, v)
    back = geom.parallel_transport(r, q, there)
    assert geom.norm(q, back - v) < 1e-10


# --------------------------------------------------------------- curvature
def test_curvature_and_radius_follow_from_the_sphere_embedding(geom) -> None:
    assert geom.curvature == pytest.approx(0.25)
    assert geom.sectional_curvature() == pytest.approx(0.25)
    assert geom.radius == pytest.approx(2.0)
    assert geom.radius == pytest.approx(np.sqrt(1.0 / geom.curvature))


def test_triangle_area_is_four_times_spherical_excess(geom, rng) -> None:
    q1, q2, q3 = _random_points(geom, rng, 3)
    excess = geom.spherical_excess(q1, q2, q3)
    area = geom.triangle_area(q1, q2, q3)

    assert excess > 0.0
    assert area == pytest.approx(4.0 * excess, rel=1e-12)
    result = geom.holonomy_triangle(q1, q2, q3)
    assert result.area == pytest.approx(area, rel=1e-12)
    assert result.spherical_excess_rad == pytest.approx(excess, rel=1e-12)


def test_holonomy_equals_gauss_bonnet_spherical_excess(geom, rng) -> None:
    # Random Dirichlet triangles, as demanded by the theory: the transported
    # rotation angle must reproduce the spherical excess (Gauss-Bonnet) exactly.
    for _ in range(12):
        q1, q2, q3 = _random_points(geom, rng, 3)
        result = geom.holonomy_triangle(q1, q2, q3)
        assert result.spherical_excess_rad > 1e-6
        assert result.gauss_bonnet_relative_error < 1e-8
        assert abs(result.transport_angle_rad) == pytest.approx(
            result.spherical_excess_rad, rel=1e-8, abs=1e-12
        )
        assert result.orientation in (-1, 1)


def test_small_triangle_curvature_estimate_is_one_quarter(geom, rng) -> None:
    # Holonomy per unit area of a small geodetic triangle estimates the
    # sectional curvature K = 1/4 of the Fisher-Rao simplex.
    center = np.full(N_CONCEPTS, 1.0 / N_CONCEPTS)
    for _ in range(5):
        vertices = []
        for _ in range(3):
            perturbed = np.clip(center + 1e-3 * rng.normal(size=N_CONCEPTS), 0.0, None)
            vertices.append(geom.q(perturbed))
        result = geom.holonomy_triangle(*vertices)
        area = geom.triangle_area(*vertices)
        assert area > 0.0
        curvature_estimate = abs(result.transport_angle_rad) / area
        assert curvature_estimate == pytest.approx(0.25, rel=0.0, abs=1e-6)


# ------------------------------------------------------- metric bookkeeping
def test_metric_matrix_and_inner_product_are_consistent(geom, rng) -> None:
    q = _random_points(geom, rng, 1)[0]
    v, w = rng.normal(size=(2, N_CONCEPTS))
    v = geom.tangent_project(q, v)
    w = geom.tangent_project(q, w)

    matrix = geom.metric_matrix(q)
    assert np.allclose(matrix, np.diag(1.0 / q), atol=1e-15)
    assert geom.inner(q, v, w) == pytest.approx(v @ matrix @ w, rel=1e-12, abs=1e-15)
    assert np.sum(v) == pytest.approx(0.0, abs=1e-14)
    assert geom.inner(q, v, v) == pytest.approx(geom.norm(q, v) ** 2, rel=1e-12)


def test_tangent_project_is_the_metric_orthogonal_projection(geom, rng) -> None:
    # The g-orthogonal complement of the simplex tangent space is span(q), so the
    # projection onto {sum v = 0} is v - (sum v) * q: sum-zero, idempotent, and
    # the residual is parallel to q.
    q = _random_points(geom, rng, 1)[0]
    ambient = rng.normal(size=N_CONCEPTS)
    projected = geom.tangent_project(q, ambient)

    assert np.sum(projected) == pytest.approx(0.0, abs=1e-12)
    assert projected == pytest.approx(ambient - np.sum(ambient) * q, rel=0.0, abs=1e-14)
    assert geom.tangent_project(q, projected) == pytest.approx(projected, rel=0.0, abs=1e-14)
    # A residual parallel to q is g-orthogonal to every tangent vector.
    residual = ambient - projected
    assert residual == pytest.approx(np.sum(ambient) * q, rel=0.0, abs=1e-14)
    tangent = geom.tangent_project(q, rng.normal(size=N_CONCEPTS))
    assert geom.inner(q, residual, tangent) == pytest.approx(0.0, abs=1e-12)


def test_tangent_basis_is_orthonormal(geom, rng) -> None:
    q = _random_points(geom, rng, 1)[0]
    basis = geom.tangent_basis(q)
    assert basis.shape == (N_CONCEPTS, N_CONCEPTS - 1)

    gram = basis.T @ np.diag(1.0 / q) @ basis
    assert np.allclose(gram, np.eye(N_CONCEPTS - 1), atol=1e-12)
    assert np.allclose(basis.sum(axis=0), 0.0, atol=1e-12)


# ------------------------------------------------------------------ helpers
def test_simplex_floor_normalises_and_validates() -> None:
    floored = simplex_floor(np.array([0.5, 0.5]))
    assert floored.sum() == pytest.approx(1.0)
    assert np.all(floored > 0.0)

    with pytest.raises(GeometryError, match="negative"):
        simplex_floor(np.array([1.0, -0.1]))
    with pytest.raises(GeometryError, match="1-D"):
        simplex_floor(np.ones((2, 2)) / 4.0)
    with pytest.raises(GeometryError, match="NaN or inf"):
        simplex_floor(np.array([np.nan, 1.0]))
    with pytest.raises(GeometryError, match="sums to zero"):
        simplex_floor(np.zeros(3))


def test_constructor_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError, match="floor"):
        SimplexGeometry(floor=0.0)
    with pytest.raises(ValueError, match="floor"):
        SimplexGeometry(floor=0.6)
    with pytest.raises(ValueError, match="geodesic_points"):
        SimplexGeometry(geodesic_points=2)
