"""Dimensional Equivariance Loss and its regularisers (report Section 4.3)."""
from __future__ import annotations

import torch


def del_loss(
    delta_z: torch.Tensor,
    u: torch.Tensor,
    log_alpha: torch.Tensor,
    lam: float = 1.0,
    kind: str = "exact",
    margin: float = 0.05,
) -> torch.Tensor:
    """Dimensional Equivariance Loss on a batch of representation differences.

    Parameters
    ----------
    delta_z   : ``(B, D)`` difference ``z' - z`` of paired observations
    u         : ``(D,)`` the (unit-normalised) dimension direction of the pair
    log_alpha : ``(B,)`` known log force ratio ``ln alpha``
    lam       : weight of the purity term (orthogonal residual)
    kind      : ``"exact"`` (Tier-1 pairs) or ``"rank"`` (Tier-3, ordering only)

    The first term drives the *slope* along ``u`` to 1 (a multiplicative change
    of the force becomes an additive shift of ``ln alpha``); the second keeps
    every orthogonal direction invariant, which is what keeps the dimension
    coordinate orthogonal to semantics.
    """
    hinge = squared_hinge(delta_z @ u, log_alpha, margin) if kind == "rank" else (
        delta_z @ u - log_alpha
    ) ** 2
    proj = delta_z @ u
    residual = delta_z - proj.unsqueeze(-1) * u.unsqueeze(0)
    purity = residual.pow(2).sum(dim=-1)
    return (hinge + lam * purity).mean()


def squared_hinge(projection: torch.Tensor, target: torch.Tensor, margin: float) -> torch.Tensor:
    """Rank-based variant: only the sign of ``target`` is trusted."""
    return torch.relu(margin - projection * torch.sign(target)) ** 2


def orthonormality_loss(u: torch.Tensor) -> torch.Tensor:
    """Unit-norm and mutual-orthogonality penalties (report Section 4.2)."""
    norms = u.norm(dim=-1)
    unit = (norms - 1.0).pow(2).sum()
    gram = u @ u.T
    off = gram - torch.diag_embed(torch.diagonal(gram))
    return unit + off.pow(2).sum()


def pdl_objective(
    task_loss: torch.Tensor,
    del_term: torch.Tensor | None,
    reg_term: torch.Tensor | None,
    beta: float = 0.1,
    gamma: float = 0.01,
) -> torch.Tensor:
    """``L = L_task + beta * L_DEL + gamma * L_reg`` (report Section 4.3)."""
    total = task_loss
    if del_term is not None and beta > 0:
        total = total + beta * del_term
    if reg_term is not None and gamma > 0:
        total = total + gamma * reg_term
    return total


def dimensional_decodability(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Coefficient of determination ``R^2`` (differentiable, for monitoring)."""
    ss_res = (targets - scores).pow(2).sum()
    ss_tot = (targets - targets.mean()).pow(2).sum().clamp_min(1e-8)
    return 1.0 - ss_res / ss_tot
