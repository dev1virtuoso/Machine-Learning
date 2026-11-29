"""Synthetic identifiability check (report Section 6.6, "testing strategy").

Generate latents with a *known* dimension direction::

    z = z_c + s u* + eps,     s = ln q,   z_c perp u*,   eps perp u*

run the Dimensional Equivariance Loss on paired samples and verify that the
learned direction recovers ``u*`` within an angular tolerance.  This is the unit
test that catches implementation errors in the projection and residual terms of
DEL before any expensive simulation is run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pdl_openarm.pdl.directions import DimensionalDecomposition
from pdl_openarm.pdl.loss import del_loss, orthonormality_loss


@dataclass
class SyntheticRecovery:
    latent_dim: int
    n_pairs: int
    sigma_epsilon: float
    sigma_s: float
    steps: int
    lr: float
    seed: int
    angle_deg: float = float("nan")
    final_loss: float = float("nan")
    r2: float = float("nan")
    history: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "latent_dim": self.latent_dim,
            "n_pairs": self.n_pairs,
            "sigma_epsilon": self.sigma_epsilon,
            "sigma_s": self.sigma_s,
            "steps": self.steps,
            "angle_deg": self.angle_deg,
            "final_loss": self.final_loss,
            "r2": self.r2,
            "recovered": self.angle_deg < 5.0,
        }


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-12)


def make_synthetic_pairs(
    latent_dim: int = 64,
    n_pairs: int = 4000,
    sigma_epsilon: float = 0.3,
    sigma_s: float = 1.0,
    seed: int = 0,
):
    """Build exact dimensional pairs with a known direction.

    Both members of a pair share the *same* semantic context ``z_c`` and differ
    only in the log-magnitude ``s`` and in independent residual noise, which is
    exactly the Tier-1 pair model of report Section 3.3.

    Returns ``(delta_z, log_alpha, u_star, z, s)``.
    """
    rng = np.random.default_rng(seed)
    u_star = _unit(rng.normal(size=latent_dim))
    basis, _ = np.linalg.qr(np.column_stack([u_star, rng.normal(size=(latent_dim, latent_dim - 1))]))
    complement = basis[:, 1:]                                   # (D, D-1), perp u_star

    # shared semantic context per pair, living in the orthogonal complement
    z_c = rng.normal(size=(n_pairs, latent_dim - 1)) @ complement.T
    s_a = rng.normal(scale=sigma_s, size=n_pairs)
    delta_s = np.abs(rng.normal(scale=sigma_s, size=n_pairs)) + 1e-3
    s_b = s_a + delta_s

    def draw():
        eps = rng.normal(scale=sigma_epsilon, size=(n_pairs, latent_dim))
        return eps - np.outer(eps @ u_star, u_star)

    z_a = z_c + np.outer(s_a, u_star) + draw()
    z_b = z_c + np.outer(s_b, u_star) + draw()
    delta_z = z_b - z_a
    z = np.concatenate([z_a, z_b], axis=0)
    s = np.concatenate([s_a, s_b])
    return delta_z, delta_s, u_star, z, s


def run_synthetic_recovery(
    latent_dim: int = 64,
    n_pairs: int = 4000,
    sigma_epsilon: float = 0.3,
    sigma_s: float = 1.0,
    steps: int = 400,
    lr: float = 0.05,
    lam: float = 1.0,
    beta: float = 1.0,
    seed: int = 0,
    verbose: bool = False,
) -> SyntheticRecovery:
    """Optimise ``u`` with DEL on synthetic pairs and measure the angle to ``u*``."""
    import torch

    delta, log_alpha, u_star, z, s = make_synthetic_pairs(
        latent_dim, n_pairs, sigma_epsilon, sigma_s, seed
    )
    torch.manual_seed(seed)
    decomp = DimensionalDecomposition(latent_dim, 1, seed=seed)
    with torch.no_grad():
        decomp.u.zero_()
        decomp.u[0, 0] = 1.0          # start orthogonal to u*: the hardest case
    opt = torch.optim.Adam([decomp.u], lr=lr)
    dz = torch.from_numpy(delta).float()
    la = torch.from_numpy(log_alpha).float()
    history: list[float] = []
    for step in range(steps):
        opt.zero_grad()
        unit = decomp.unit_vector(0)
        loss = beta * del_loss(dz, unit, la, lam=lam) + 0.01 * orthonormality_loss(decomp.u)
        loss.backward()
        opt.step()
        if step % 10 == 0:
            history.append(float(loss.detach()))
    with torch.no_grad():
        learned = decomp.numpy_directions()[0]
    cos = float(abs(np.dot(_unit(learned), u_star)))
    angle = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    # decodability of s from u^T z (population R^2, Proposition 2)
    proj = z @ _unit(learned)
    r2 = float(1.0 - np.var(s - (proj * np.sign(np.dot(_unit(learned), u_star)))) /
               max(np.var(s), 1e-12))
    rec = SyntheticRecovery(
        latent_dim=latent_dim,
        n_pairs=n_pairs,
        sigma_epsilon=sigma_epsilon,
        sigma_s=sigma_s,
        steps=steps,
        lr=lr,
        seed=seed,
        angle_deg=angle,
        final_loss=history[-1] if history else float("nan"),
        r2=r2,
        history=history,
    )
    if verbose:
        print(f"[synthetic] angle to u*: {angle:.2f} deg, R2 {r2:.3f}, loss {rec.final_loss:.4f}")
    return rec


def noise_sweep(sigmas: tuple[float, ...] = (0.05, 0.1, 0.3, 0.6, 1.0), **kwargs) -> list[dict]:
    """Recovery error as a function of the residual noise ``sigma_epsilon``."""
    return [run_synthetic_recovery(sigma_epsilon=s, **kwargs).to_dict() for s in sigmas]
