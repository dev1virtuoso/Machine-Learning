"""The ICL -> LoRA control translation layer.

Given a context of demonstration pairs ``(h_i, a_i)`` and a frozen linear action
head ``W0``, the translator solves the implicit ridge regression problem

    min_dW  ||A - H (W0 + dW)^T||_F^2 + lambda ||dW||_F^2

and then projects the solution onto the rank-``r`` LoRA manifold.  The
projection used by default is *reduced-rank regression* (RRR), which is the
statistically correct projection because it accounts for the metric induced by
the demonstration covariance:

    S      = H^T H + lambda I
    G      = (A - H W0^T)^T H
    M      = G S^{-1/2}
    M_r    = SVD_r(M)
    dW_r   = M_r S^{-1/2}

For ``lambda = 0`` this is the exact least-squares optimum among all rank-``r``
weight deltas.  ``spectral`` (truncating ``dW_full`` directly) is offered as an
ablation and is *not* equivalent: it ignores the demonstration covariance
metric.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch

from .lora import LinearActionHead, LoRAFactors, factorize_delta, spectral_truncate
from .utils import stable_rank

SUPPORTED_METHODS = ("rrr", "spectral", "one_step", "preconditioned", "full", "none")


@dataclass
class AdaptationResult:
    """Outcome of one analytic adaptation step."""

    factors: LoRAFactors
    delta: torch.Tensor
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return self.factors.rank


def _as_2d(tensor: torch.Tensor, name: str, expected_cols: int | None = None) -> torch.Tensor:
    if tensor.dim() != 2:
        raise ValueError(f"{name} must be 2-D, got shape {tuple(tensor.shape)}")
    if expected_cols is not None and tensor.shape[1] != expected_cols:
        raise ValueError(
            f"{name} has {tensor.shape[1]} columns, expected {expected_cols}"
        )
    return tensor


class ICLToLoRATranslator:
    """Analytic solver that turns demonstrations into LoRA factors.

    Args:
        head: frozen ``LinearActionHead`` whose weight is the prior ``W0``.
        rank: LoRA rank used when ``adapt`` does not override it.
        ridge: Tikhonov regulariser for the implicit regression.
        method: one of :data:`SUPPORTED_METHODS`.
        solver_dtype: dtype used for the linear algebra (float64 by default).
        one_step_lr: step size for the ``one_step`` / ``preconditioned`` modes.
    """

    def __init__(
        self,
        head: LinearActionHead,
        *,
        rank: int = 2,
        ridge: float = 1e-6,
        method: str = "rrr",
        solver_dtype: torch.dtype = torch.float64,
        one_step_lr: float = 1.0,
    ):
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {SUPPORTED_METHODS}")
        if rank < 0:
            raise ValueError("rank must be non-negative")
        if ridge < 0:
            raise ValueError("ridge must be non-negative")
        self.head = head
        self.rank = int(rank)
        self.ridge = float(ridge)
        self.method = method
        self.solver_dtype = solver_dtype
        self.one_step_lr = float(one_step_lr)

    # ------------------------------------------------------------------
    # Core linear algebra
    # ------------------------------------------------------------------

    def solve_ridge(
        self,
        context_features: torch.Tensor,
        context_actions: torch.Tensor,
        *,
        ridge: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(delta_full, S, G)`` in solver dtype.

        ``delta_full`` is the unconstrained ridge solution ``G S^{-1}``.
        Shapes: ``H (N, d_in)``, ``A (N, d_out)``, ``S (d_in, d_in)``,
        ``G (d_out, d_in)``, ``delta_full (d_out, d_in)``.
        """
        h = _as_2d(context_features, "context_features", self.head.d_in)
        a = _as_2d(context_actions, "context_actions", self.head.d_out)
        if h.shape[0] != a.shape[0]:
            raise ValueError("context features and actions must have the same length")
        if h.shape[0] == 0:
            raise ValueError("cannot adapt from an empty context")

        lam = self.ridge if ridge is None else float(ridge)
        if lam < 0:
            raise ValueError("ridge must be non-negative")

        h = h.to(self.solver_dtype)
        a = a.to(self.solver_dtype)
        w0 = self.head.weight.detach().to(self.solver_dtype)

        residual = a - h @ w0.T
        s = h.T @ h
        if lam > 0:
            s = s + lam * torch.eye(s.shape[0], dtype=self.solver_dtype, device=s.device)
        g = residual.T @ h

        # delta = G S^{-1} = solve(S, G^T)^T, which is more stable than inv(S).
        delta_full = torch.linalg.solve(s, g.T).T
        return delta_full, s, g

    @staticmethod
    def _inverse_sqrt(s: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        evals, evecs = torch.linalg.eigh(s)
        evals = evals.clamp_min(eps)
        return (evecs * evals.rsqrt()) @ evecs.T

    def _project(
        self,
        delta_full: torch.Tensor,
        s: torch.Tensor,
        g: torch.Tensor,
        *,
        rank: int,
        method: str,
        one_step_lr: float,
    ) -> torch.Tensor:
        r = min(int(rank), min(delta_full.shape))
        if method == "none" or r == 0:
            return torch.zeros_like(delta_full)
        if method == "full":
            return delta_full
        if method == "spectral":
            return spectral_truncate(delta_full, r)
        if method == "one_step":
            return spectral_truncate(one_step_lr * g, r)
        if method == "preconditioned":
            return spectral_truncate(one_step_lr * delta_full, r)
        if method == "rrr":
            s_inv_sqrt = self._inverse_sqrt(s)
            m = g @ s_inv_sqrt
            u, sv, vh = torch.linalg.svd(m, full_matrices=False)
            m_r = (u[:, :r] * sv[:r]) @ vh[:r, :]
            return m_r @ s_inv_sqrt
        raise ValueError(f"unknown method {method!r}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def adapt(
        self,
        context_features: torch.Tensor,
        context_actions: torch.Tensor,
        *,
        rank: int | None = None,
        method: str | None = None,
        ridge: float | None = None,
        one_step_lr: float | None = None,
        return_diagnostics: bool = True,
    ) -> AdaptationResult:
        """Solve and project one adaptation problem.

        No gradients are taken.  The entire cost is a few small matrix products,
        one Cholesky/eigendecomposition and one SVD.
        """
        method = self.method if method is None else method
        rank = self.rank if rank is None else int(rank)
        one_step_lr = self.one_step_lr if one_step_lr is None else float(one_step_lr)
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"unknown method {method!r}")

        t_start = time.perf_counter()
        t0 = time.perf_counter()
        delta_full, s, g = self.solve_ridge(context_features, context_actions, ridge=ridge)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        delta = self._project(
            delta_full,
            s,
            g,
            rank=rank,
            method=method,
            one_step_lr=one_step_lr,
        )
        project_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        factor_rank = 0 if method == "none" else min(rank, min(delta.shape))
        factors = factorize_delta(delta, factor_rank)
        factorize_ms = (time.perf_counter() - t2) * 1000.0

        delta = delta.to(self.head.weight.dtype)
        factors = factors.to(self.head.weight.device, self.head.weight.dtype)

        diagnostics: dict[str, Any] = {}
        if return_diagnostics:
            h = context_features.to(self.solver_dtype)
            a = context_actions.to(self.solver_dtype)
            w0 = self.head.weight.detach().to(self.solver_dtype)
            before = h @ w0.T
            after = h @ (w0 + delta.to(self.solver_dtype)).T
            mse_before = torch.mean((before - a) ** 2).item()
            mse_after = torch.mean((after - a) ** 2).item()
            full_norm2 = float((delta_full**2).sum().clamp_min(1e-300))
            captured = float((delta.to(self.solver_dtype) ** 2).sum()) / full_norm2
            evals = torch.linalg.eigvalsh(s).clamp_min(1e-30)
            diagnostics = {
                "method": method,
                "rank": int(factor_rank),
                "d_in": int(self.head.d_in),
                "d_out": int(self.head.d_out),
                "n_context": int(context_features.shape[0]),
                "ridge": float(self.ridge if ridge is None else ridge),
                "one_step_lr": float(one_step_lr),
                "train_mse_before": mse_before,
                "train_mse_after": mse_after,
                "delta_fro": float(torch.linalg.matrix_norm(delta, ord="fro")),
                "delta_spectral": float(torch.linalg.matrix_norm(delta, ord=2)),
                "delta_stable_rank": stable_rank(delta),
                "full_delta_fro": float(torch.linalg.matrix_norm(delta_full, ord="fro")),
                "captured_energy": captured,
                "condition_number": float(evals.max() / evals.min()),
                "factorization_error": float(
                    torch.linalg.matrix_norm(factors.delta() - delta, ord="fro")
                ),
                "solve_ms": solve_ms,
                "project_ms": project_ms,
                "factorize_ms": factorize_ms,
                "total_ms": (time.perf_counter() - t_start) * 1000.0,
                "adapter_bytes": factors.footprint_bytes(),
            }
        return AdaptationResult(factors=factors, delta=delta, diagnostics=diagnostics)

    def predict(
        self,
        query_features: torch.Tensor,
        result: AdaptationResult | None = None,
        *,
        factors: LoRAFactors | None = None,
    ) -> torch.Tensor:
        """Action prediction with the adapted head (one linear forward)."""
        if query_features.shape[-1] != self.head.d_in:
            raise ValueError("query feature dimension does not match head")
        delta = torch.zeros_like(self.head.weight)
        if result is not None:
            delta = result.delta
        elif factors is not None:
            delta = factors.delta().to(self.head.weight.device, self.head.weight.dtype)
        weight = (self.head.weight + delta).to(query_features.dtype)
        return query_features @ weight.T

    @staticmethod
    def explain(result: AdaptationResult) -> str:
        """Human-readable report for a single adaptation."""
        d = result.diagnostics
        if not d:
            return "no diagnostics available"
        lines = [
            f"method={d['method']} rank={d['rank']} context={d['n_context']} ridge={d['ridge']:.2e}",
            f"  demo MSE    {d['train_mse_before']:.6f} -> {d['train_mse_after']:.6f}",
            f"  ||delta||F  {d['delta_fro']:.6f}   captured={d['captured_energy']:.3f}",
            f"  stable rank {d['delta_stable_rank']:.3f}   cond(S)={d['condition_number']:.2e}",
            f"  factor err  {d['factorization_error']:.2e}",
            f"  latency     solve {d['solve_ms']:.3f} ms | project {d['project_ms']:.3f} ms | total {d['total_ms']:.3f} ms",
            f"  adapter     {d['adapter_bytes']} bytes",
        ]
        return "\n".join(lines)
