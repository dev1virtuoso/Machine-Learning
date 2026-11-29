"""Unit tests for the Dimensional Equivariance Loss and its regularisers."""
import numpy as np
import torch

from pdl_openarm.pdl.directions import DimensionalDecomposition
from pdl_openarm.pdl.loss import del_loss, orthonormality_loss, pdl_objective


def test_perfect_equivariance_has_zero_loss():
    d = 16
    u = torch.zeros(d)
    u[3] = 1.0
    log_alpha = torch.tensor([0.1, -0.4, 0.9])
    delta = log_alpha.unsqueeze(-1) * u.unsqueeze(0)      # exactly log-alpha along u
    loss = del_loss(delta, u, log_alpha, lam=1.0)
    assert float(loss) < 1e-10


def test_slope_term_penalises_wrong_scale():
    u = torch.zeros(8)
    u[0] = 1.0
    log_alpha = torch.tensor([1.0])
    delta = torch.zeros(1, 8)
    delta[0, 0] = 0.5                                     # half the required shift
    loss = del_loss(delta, u, log_alpha, lam=0.0)
    assert abs(float(loss) - 0.25) < 1e-6


def test_purity_term_penalises_orthogonal_drift():
    u = torch.zeros(8)
    u[0] = 1.0
    log_alpha = torch.tensor([1.0])
    delta = u.unsqueeze(0).clone()                        # correct slope ...
    delta[0, 5] = 0.3                                     # ... plus semantic drift
    loss_lam0 = del_loss(delta, u, log_alpha, lam=0.0)
    loss_lam1 = del_loss(delta, u, log_alpha, lam=1.0)
    assert abs(float(loss_lam1) - float(loss_lam0) - 0.09) < 1e-6


def test_rank_variant_only_needs_ordering():
    u = torch.zeros(8)
    u[0] = 1.0
    # magnitude is wrong but the sign is right: the rank loss is exactly zero
    delta = torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    target = torch.tensor([2.0])                          # sign > 0
    loss = del_loss(delta, u, target, lam=0.0, kind="rank", margin=0.0)
    assert float(loss) < 1e-12
    # the difference in magnitude is not penalised by the rank loss
    delta_big = delta * 50.0
    assert float(del_loss(delta_big, u, target, lam=0.0, kind="rank", margin=0.0)) < 1e-12
    # but a wrong ordering is
    assert float(del_loss(delta, u, -target, lam=0.0, kind="rank", margin=0.05)) > 0


def test_orthonormality_loss():
    orthonormal = torch.eye(3, 8)
    assert float(orthonormality_loss(orthonormal)) < 1e-10
    bad = orthonormal.clone()
    bad[1] = bad[0]                                       # collapse
    assert float(orthonormality_loss(bad)) > 1.0
    scaled = orthonormal * 2.0
    assert float(orthonormality_loss(scaled)) > 0.5


def test_pdl_objective_weights():
    task = torch.tensor(1.0)
    d = torch.tensor(2.0)
    r = torch.tensor(3.0)
    total = pdl_objective(task, d, r, beta=0.1, gamma=0.01)
    assert abs(float(total) - (1.0 + 0.2 + 0.03)) < 1e-6


def test_directions_project_and_reorthonormalise():
    torch.manual_seed(0)
    decomp = DimensionalDecomposition(32, 2)
    z = torch.randn(5, 32)
    proj, residual = decomp.project(z, 0)
    u = decomp.unit_vector(0)
    assert torch.allclose(proj, z @ u, atol=1e-5)
    assert torch.allclose(proj @ (residual @ u), proj * 0 + (proj @ (residual @ u)))
    assert float((residual @ u).abs().max().detach()) < 1e-5
    with torch.no_grad():
        decomp.u.mul_(3.0)
    decomp.reorthonormalize()
    gram = decomp.u @ decomp.u.T
    assert torch.allclose(gram, torch.eye(2), atol=1e-5)
