"""Integration tests for the natural-gradient (replicator) association flow.

The flow is the dynamical half of the theory: :class:`NaturalGradientFlow`
descends ``KL(q || r)`` in the Fisher-Rao metric, so it must

* stay on the probability simplex (zero-mean velocity),
* converge to the target anchor,
* have a finite relaxation time, and
* leave the simplex along a direction that can be compared with the exact
  geodesic (a well-defined angle in ``[0, pi]``).

Everything here is pure NumPy, so these tests are fast and deterministic.
"""

from __future__ import annotations

import numpy as np
import pytest

from frad.dynamics import NaturalGradientFlow
from frad.geometry.simplex import SimplexGeometry

N_CONCEPTS = 5

#: Uniform start and a non-degenerate target anchor (interior of the simplex).
START = np.full(N_CONCEPTS, 1.0 / N_CONCEPTS)
TARGET = np.array([0.55, 0.20, 0.10, 0.09, 0.06])


@pytest.fixture()
def flow() -> NaturalGradientFlow:
    return NaturalGradientFlow(
        geometry=SimplexGeometry(floor=1e-12),
        dt=0.02,
        max_steps=2000,
        tolerance=1e-7,
    )


# ------------------------------------------------------------------ quantities
def test_kl_is_nonnegative_and_zero_only_for_identical_distributions(flow: NaturalGradientFlow) -> None:
    q = np.array([0.70, 0.10, 0.08, 0.07, 0.05])
    r = START

    assert flow.kl(q, r) >= 0.0
    assert flow.kl(r, q) >= 0.0
    assert flow.kl(q, q) == pytest.approx(0.0, abs=1e-12)
    # KL is directed: the two orientations give genuinely different values here.
    assert flow.kl(q, r) != pytest.approx(flow.kl(r, q), rel=1e-6)


def test_velocity_is_tangent_to_the_simplex(flow: NaturalGradientFlow, rng: np.random.Generator) -> None:
    target = flow.geometry.q(TARGET)
    for _ in range(5):
        q = flow.geometry.q(rng.dirichlet(np.ones(N_CONCEPTS)))
        velocity = flow.velocity(q, target)

        assert velocity.shape == (N_CONCEPTS,)
        assert np.all(np.isfinite(velocity))
        # Tangency: <1, v> = 0 is equivalent to sum(v) = 0 in ambient coordinates.
        assert abs(float(np.sum(velocity))) < 1e-12
        assert flow.geometry.norm(q, velocity) >= 0.0


def test_velocity_vanishes_at_the_target(flow: NaturalGradientFlow) -> None:
    target = flow.geometry.q(TARGET)
    velocity = flow.velocity(target, target)

    assert np.max(np.abs(velocity)) < 1e-10


# --------------------------------------------------------------- integration
def test_flow_converges_to_the_target(flow: NaturalGradientFlow) -> None:
    result = flow.integrate(START, TARGET)

    assert result.converged is True
    assert result.hit_time is not None
    assert np.isfinite(result.hit_time) and result.hit_time > 0.0
    assert result.final_kl < 1e-6
    # The final point is numerically the target anchor, not merely close in KL.
    assert flow.kl(result.points[-1], flow.geometry.q(TARGET)) < 1e-6
    assert flow.geometry.distance(result.points[-1], flow.geometry.q(TARGET)) < 5e-3
    # Trajectory bookkeeping: one point per recorded time, starting at t = 0.
    assert result.points.shape == (result.times.shape[0], N_CONCEPTS)
    assert result.times[0] == pytest.approx(0.0)
    assert np.allclose(result.points.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(result.points > 0.0)


def test_relaxation_time_is_finite_and_shrinks_with_tolerance(flow: NaturalGradientFlow) -> None:
    loose = flow.relaxation_time(START, TARGET, tolerance=1e-2)
    tight = flow.relaxation_time(START, TARGET, tolerance=1e-7)

    assert np.isfinite(loose)
    assert np.isfinite(tight)
    assert 0.0 < loose <= tight


def test_drift_angle_is_a_geometric_angle(flow: NaturalGradientFlow) -> None:
    report = flow.drift_angle(START, TARGET)

    assert 0.0 <= report["angle_rad"] <= np.pi
    assert -1.0 <= report["cosine"] <= 1.0
    assert np.isfinite(report["flow_norm"])

    # At the target the flow is stationary, so the geodesic comparison is vacuous.
    stationary = flow.drift_angle(TARGET, TARGET)
    assert stationary["angle_rad"] == pytest.approx(0.0, abs=1e-9)


def test_path_shape_starts_at_q0_and_ends_at_target(flow: NaturalGradientFlow) -> None:
    path = flow.path(START, TARGET, n_points=17)

    assert path.shape == (17, N_CONCEPTS)
    assert np.all(np.isfinite(path))
    assert np.all(path >= 0.0)
    assert np.allclose(path.sum(axis=1), 1.0, atol=1e-12)
    # The resampled relaxation path starts exactly at q0 (a property the geodesic
    # comparison relies on).
    assert np.allclose(path[0], START, atol=1e-12)
    assert flow.kl(path[-1], flow.geometry.q(TARGET)) < 1e-5


def test_integrating_a_stationary_start_is_immediate() -> None:
    # A short step budget keeps the test fast; the contract is that a start
    # already at the target reports hit_time == 0 and zero residual KL.
    short_flow = NaturalGradientFlow(geometry=SimplexGeometry(floor=1e-12), dt=0.02, max_steps=200)
    result = short_flow.integrate(TARGET, TARGET)

    assert result.converged is True
    assert result.hit_time == pytest.approx(0.0)
    assert result.final_kl < 1e-12
