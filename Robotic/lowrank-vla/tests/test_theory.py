"""The theorems' numerical content: rank bounds, floors and monotonicity."""

from __future__ import annotations

import numpy as np

from lowrank_vla.theory.allocation import error_surface, minimal_rl, predicted_floor
from lowrank_vla.theory.bounds import (
    approx_error,
    canonical_operator,
    irreducible_part,
    lora_floor,
    projection_fit,
    rank_lower_bound,
    spectrum_report,
    whiten,
)


def _problem(n=7, m=6, d=20, seed=0):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(n, d))
    M[:, m:] *= 0.15  # make part of the map lie outside the canonical subspace
    Wc = rng.normal(size=(m, d))
    return M, Wc


def test_lower_bound_is_respected():
    M, Wc = _problem()
    for rp in range(0, 5):
        for rl in range(0, 5):
            assert approx_error(M, Wc, rp, rl) >= rank_lower_bound(M, rp, rl) - 1e-8


def test_error_decreases_with_both_ranks():
    M, Wc = _problem()
    for rp in range(0, 5):
        vals = [approx_error(M, Wc, rp, rl) for rl in range(0, 6)]
        assert all(b <= a + 1e-9 for a, b in zip(vals, vals[1:], strict=False))
    for rl in range(0, 5):
        vals = [approx_error(M, Wc, rp, rl) for rp in range(0, 6)]
        assert all(b <= a + 1e-9 for a, b in zip(vals, vals[1:], strict=False))


def test_full_rank_projection_makes_lora_irreducible():
    M, Wc = _problem()
    m = Wc.shape[0]
    # with r_p = m the projection is unconstrained on row(Wc)
    assert abs(approx_error(M, Wc, m, 0) - irreducible_part(M, Wc)) < 1e-6
    assert lora_floor(M, Wc, 0) == approx_error(M, Wc, m, 0)


def test_rank_budget_is_a_hard_constraint():
    """Theorem 1: every cell respects the sum-of-ranks lower bound."""
    M, Wc = _problem(seed=3)
    for rp in range(0, 5):
        for rl in range(0, 5):
            assert approx_error(M, Wc, rp, rl) >= rank_lower_bound(M, rp, rl) - 1e-8


def test_canonical_operator_reproduces_map_on_row_space():
    M, Wc = _problem()
    N = canonical_operator(M, Wc)
    from lowrank_vla.theory.bounds import row_projector

    Q = row_projector(Wc)
    assert np.allclose(N @ Wc, M @ Q, atol=1e-8)


def test_whitening_preserves_data_weighted_error():
    M, Wc = _problem()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, Wc.shape[1]))
    Sigma = X.T @ X / len(X)
    Mw, Wcw = whiten(M, Wc, Sigma)
    rp = 2
    P = projection_fit(Mw, Wcw, rp)
    # error of the *same* P measured in the original coordinates, then whitened
    E = M - P @ Wc
    direct = float(np.sum((E @ np.linalg.cholesky(Sigma + 1e-8 * np.eye(Sigma.shape[0]))) ** 2))
    assert abs(direct - approx_error(Mw, Wcw, rp, 0)) / max(direct, 1e-9) < 1e-6


def test_spectrum_report_shapes():
    M, Wc = _problem()
    rep = spectrum_report(M, Wc)
    assert rep["dim_action"] == 7
    assert rep["dim_canonical"] == 6
    assert 0.0 <= rep["energy_perp_frac"] <= 1.0
    assert len(rep["sigma_M"]) == 7


def test_error_surface_and_minimal_rl():
    M, Wc = _problem()
    rps, rls = [0, 2, 4], [0, 2, 4, 8]
    surf = error_surface(M, Wc, rps, rls)
    assert surf.shape == (3, 4)
    assert minimal_rl(surf[0], rls, tol=1e9) == 0
    assert minimal_rl(surf[0], rls, tol=-1.0) is None
    floor = predicted_floor(M, Wc, rls)
    assert np.all(np.diff(floor) <= 1e-9)
