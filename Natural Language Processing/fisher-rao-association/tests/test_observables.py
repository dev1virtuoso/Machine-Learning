"""Tests for the backend-free association observables.

Each observable is a *definition* shared by the CLI, the HTTP service and the
experiment harness, so the tests pin the mathematical contract directly on
hand-built distributions: monotonicity of strength, the sign of directionality,
path surprise, and the Gauss-Bonnet consistency of the holonomy report.
"""

from __future__ import annotations

import numpy as np
import pytest

from frad.geometry.simplex import SimplexGeometry
from frad.manifold import observables

N_CONCEPTS = 6

#: Deliberately non-uniform concept prior (sums to one) with a typical concept.
PRIOR = np.array([0.35, 0.20, 0.15, 0.12, 0.10, 0.08])

#: A low-surprisal (typical) and a high-surprisal (flat/diffuse) target.
PEAKED = np.array([0.80, 0.05, 0.05, 0.04, 0.03, 0.03])
DIFFUSE = np.array([0.18, 0.18, 0.18, 0.16, 0.16, 0.14])
SOURCE = np.array([0.25, 0.20, 0.20, 0.15, 0.10, 0.10])

#: Three well-separated vertices of a geodesic triangle on the simplex.
TRIANGLE = (
    np.array([0.60, 0.15, 0.10, 0.07, 0.05, 0.03]),
    np.array([0.10, 0.55, 0.12, 0.09, 0.08, 0.06]),
    np.array([0.08, 0.07, 0.60, 0.10, 0.09, 0.06]),
)


@pytest.fixture()
def geometry() -> SimplexGeometry:
    return SimplexGeometry(floor=1e-12, geodesic_points=17)


# ------------------------------------------------------------------- strength
def test_strength_is_monotone_decreasing_in_distance() -> None:
    distances = np.linspace(0.0, 6.0, 25)
    strengths = np.array([observables.association_strength(d, temperature=0.25) for d in distances])

    assert strengths[0] == pytest.approx(1.0)
    assert np.all(np.diff(strengths) < 0.0)
    assert np.all(strengths > 0.0)
    assert observables.association_strength(0.25, temperature=0.25) == pytest.approx(np.exp(-1.0))
    # Negative distances are clamped to zero instead of inflating the strength.
    assert observables.association_strength(-1.0) == pytest.approx(1.0)


def test_strength_obeys_the_geodesic_product_rule() -> None:
    # S(a, b) * S(b, c) = S(a, c) on a geodesic because strength is exponential.
    first = observables.association_strength(0.4, temperature=0.5)
    second = observables.association_strength(0.7, temperature=0.5)
    assert first * second == pytest.approx(observables.association_strength(1.1, temperature=0.5))


@pytest.mark.parametrize("temperature", [0.0, -0.5])
def test_strength_rejects_non_positive_temperature(temperature: float) -> None:
    with pytest.raises(ValueError):
        observables.association_strength(1.0, temperature=temperature)


# ------------------------------------------------------------- directionality
def test_semantic_potential_is_the_prior_surprisal() -> None:
    uniform = np.full(N_CONCEPTS, 1.0 / N_CONCEPTS)
    assert observables.semantic_potential(uniform, PRIOR) == pytest.approx(-np.log(PRIOR.mean()))
    # Typical distributions are less surprising than atypical ones.
    assert observables.semantic_potential(PEAKED, PRIOR) < observables.semantic_potential(DIFFUSE, PRIOR)


def test_directionality_sign_separates_peaked_and_flat_targets() -> None:
    peaked = observables.directionality(SOURCE, PEAKED, PRIOR)
    diffuse = observables.directionality(SOURCE, DIFFUSE, PRIOR)

    assert peaked.value > 0.0
    assert "downhill" in peaked.interpretation
    assert diffuse.value < 0.0
    assert "uphill" in diffuse.interpretation
    # Components are reported so the sign is auditable.
    assert peaked.potential_source > peaked.potential_target
    assert diffuse.potential_target > diffuse.potential_source
    assert peaked.distance > 0.0


def test_directionality_honours_an_explicit_distance() -> None:
    result = observables.directionality(SOURCE, PEAKED, PRIOR, distance=0.5, geometry=SimplexGeometry())
    assert result.distance == pytest.approx(0.5)
    expected = (result.potential_source - result.potential_target) / 0.5
    assert result.value == pytest.approx(expected)


# --------------------------------------------------------------- path surprise
def test_path_surprise_is_the_mean_surprisal_along_the_path(geometry: SimplexGeometry) -> None:
    path = geometry.geodesic(SOURCE, PEAKED)
    expected = float(np.mean([observables.semantic_potential(point, PRIOR) for point in path]))

    assert observables.path_surprise(path, PRIOR) == pytest.approx(expected)

    uniform_path = np.tile(np.full(N_CONCEPTS, 1.0 / N_CONCEPTS), (5, 1))
    assert observables.path_surprise(uniform_path, PRIOR) == pytest.approx(-np.log(1.0 / N_CONCEPTS))


# -------------------------------------------------------------------- holonomy
def test_holonomy_report_matches_gauss_bonnet(geometry: SimplexGeometry) -> None:
    report = geometry.holonomy_triangle(*TRIANGLE, concept_ids=("a", "b", "c"))
    summary = observables.holonomy_report(report)

    assert summary["theory_curvature"] == pytest.approx(0.25)
    assert summary["curvature_estimate"] == pytest.approx(0.25, rel=1e-6)
    assert summary["consistent"] is True
    assert report.gauss_bonnet_relative_error < 1e-6
    # The numerical transport angle and the closed-form spherical excess agree.
    assert summary["transport_angle_rad"] == pytest.approx(summary["spherical_excess_rad"], abs=1e-9)
    # Gauss-Bonnet on the radius-2 Fisher-Rao sphere: area = R^2 * E = 4 * E.
    assert summary["area"] == pytest.approx(4.0 * summary["spherical_excess_rad"])
    assert summary["transport_angle_deg"] == pytest.approx(np.degrees(summary["transport_angle_rad"]))


def test_holonomy_stability_returns_finite_statistics(geometry: SimplexGeometry) -> None:
    stats = observables.holonomy_stability(*TRIANGLE, geometry=geometry, concentration=500.0, n_samples=12)

    assert stats["n_samples"] == 12
    assert stats["theory_curvature"] == pytest.approx(0.25)
    for key in ("angle_mean", "angle_std", "curvature_ratio_mean", "curvature_ratio_std", "anomaly"):
        assert np.isfinite(stats[key])
    assert stats["angle_std"] >= 0.0
    assert stats["anomaly"] >= 0.0
    # Estimation noise is small at this concentration, so curvature stays at 1/4.
    assert stats["curvature_ratio_mean"] == pytest.approx(0.25, rel=1e-3)
