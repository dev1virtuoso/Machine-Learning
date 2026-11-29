"""Dimension directions: the only PDL-specific module.

``DimensionalDecomposition`` maintains an orthonormal set ``{u_i}`` of
dimension directions (report Section 4.2).  The projection ``u_i^T z`` is the
log-magnitude coordinate of quantity ``i``; the orthogonal residual
``(I - sum u_i u_i^T) z`` is the semantic/context content that PDL keeps
invariant to the quantity.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class DimensionalDecomposition(nn.Module):
    def __init__(self, latent_dim: int, n_dimensions: int = 1, seed: int = 0):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_dimensions = int(n_dimensions)
        matrix = torch.empty(self.n_dimensions, self.latent_dim)
        nn.init.normal_(matrix, mean=0.0, std=1.0 / np.sqrt(self.latent_dim))
        # Gram-Schmidt so that the initial set is orthonormal
        q, _ = torch.linalg.qr(matrix.T)
        self.u = nn.Parameter(q.T.contiguous().clone())

    # -- geometry ----------------------------------------------------------
    @torch.no_grad()
    def reorthonormalize(self) -> None:
        """Modified Gram-Schmidt (Algorithm 1, line 19), device agnostic.

        QR is avoided here because some backends (MPS) do not implement it for
        the shapes involved; the loop is O(m^2 D) and runs every K steps.
        """
        u = self.u.clone()
        for i in range(self.n_dimensions):
            v = u[i]
            for j in range(i):
                v = v - torch.dot(v, u[j]) * u[j]
            u[i] = v / v.norm().clamp_min(1e-8)
        self.u.copy_(u)

    def unit_vector(self, index: int = 0) -> torch.Tensor:
        return self.u[index] / self.u[index].norm().clamp_min(1e-8)

    def project(self, z: torch.Tensor, index: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(u_i^T z, (I - u_i u_i^T) z)`` for a batch of latents."""
        u = self.unit_vector(index).to(z.dtype)
        proj = z @ u
        residual = z - proj.unsqueeze(-1) * u.unsqueeze(0)
        return proj, residual

    def projections(self, z: torch.Tensor) -> torch.Tensor:
        u = self.u / self.u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return z @ u.T

    def numpy_directions(self) -> np.ndarray:
        with torch.no_grad():
            u = self.u / self.u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return u.cpu().numpy()

    # -- initialisation -----------------------------------------------------
    @torch.no_grad()
    def initialize_from_differences(self, deltas: np.ndarray) -> None:
        """Principal-direction initialisation (report Section 4.2, option 2)."""
        deltas = np.asarray(deltas, dtype=np.float64)
        if deltas.ndim == 1:
            deltas = deltas[None, :]
        if len(deltas) < self.n_dimensions:
            return
        _, _, vt = np.linalg.svd(deltas, full_matrices=False)
        basis = vt[: self.n_dimensions]
        q, _ = np.linalg.qr(basis.T)
        self.u.copy_(torch.from_numpy(q.T).to(self.u.dtype))

    @torch.no_grad()
    def initialize_from_probe(self, weights: np.ndarray) -> None:
        """Probe-initialised directions (report Section 4.2, option 3).

        ``weights`` may be a raw ridge solution with a trailing intercept; the
        intercept is dropped and the vector is trimmed/padded to the latent dim.
        """
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size == self.latent_dim + 1:
            w = w[:-1]
        if w.size != self.latent_dim:
            raise ValueError(
                f"probe weights have {w.size} entries, expected {self.latent_dim} (+ intercept)"
            )
        u0 = w / max(np.linalg.norm(w), 1e-8)
        matrix = torch.zeros(self.n_dimensions, self.latent_dim, dtype=self.u.dtype)
        matrix[0] = torch.from_numpy(u0).to(self.u.dtype)
        if self.n_dimensions > 1:
            rng = np.random.default_rng(0)
            for i in range(1, self.n_dimensions):
                vec = rng.normal(size=self.latent_dim)
                vec -= vec @ u0 * u0
                vec /= max(np.linalg.norm(vec), 1e-8)
                matrix[i] = torch.from_numpy(vec).to(self.u.dtype)
        self.u.copy_(matrix)

    def extra_repr(self) -> str:
        return f"latent_dim={self.latent_dim}, n_dimensions={self.n_dimensions}"
