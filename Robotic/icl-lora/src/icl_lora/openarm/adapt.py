"""Bridge between the NumPy OpenArm world and the analytic translation layer.

Adaptation is the only part of the system that needs PyTorch: the translator in
:mod:`icl_lora.translation` operates on ``LinearActionHead`` modules.  Everything
else -- the simulator, the controller, the deployment runtime -- is NumPy.  This
module therefore:

* converts a NumPy base head and demonstration arrays into Torch tensors,
* runs the analytic translator (``rrr`` / ``spectral`` / ``full`` / ``none``),
* converts the resulting rank-``r`` factors back to NumPy for evaluation and
  checkpoints,
* fits the standard gradient-descent LoRA baseline on the same data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .tasks import ControlTask

try:  # torch is optional at import time: deployment never needs it
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError(
            "PyTorch is required for adaptation; install with `pip install 'icl-lora-control[train]'`"
        )


@dataclass
class AdaptedHead:
    """The outcome of one adaptation: base head, delta, factors, diagnostics."""

    w0: np.ndarray
    delta: np.ndarray
    factors: tuple[np.ndarray, np.ndarray]
    method: str
    rank: int
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def effective(self) -> np.ndarray:
        return self.w0 + self.delta

    @property
    def rank_effective(self) -> int:
        return int(np.linalg.matrix_rank(self.delta, tol=1e-10))

    @property
    def adapter_bytes(self) -> int:
        a, b = self.factors
        return int(a.nbytes + b.nbytes)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.asarray(features, dtype=float) @ self.effective.T


def _torch_head(w0: np.ndarray):
    from ..lora import LinearActionHead

    n_actions, n_features = w0.shape
    return LinearActionHead(
        n_features,
        n_actions,
        weight=torch.as_tensor(np.asarray(w0, dtype=np.float64)),
        dtype=torch.float64,
    )


def adapt_head(
    w0: np.ndarray,
    features: np.ndarray,
    actions: np.ndarray,
    *,
    method: str = "rrr",
    rank: int = 2,
    ridge: float = 1e-6,
) -> AdaptedHead:
    """Run the analytic translator and return NumPy factors.

    Args:
        w0: base head ``(n_actions, n_features)``.
        features: demonstration features ``(N, n_features)``.
        actions: demonstration actions ``(N, n_actions)``.
        method: translator method (``rrr``, ``spectral``, ``full``, ``none``,
            ``one_step``, ``preconditioned``).
        rank: LoRA rank for the projection.
        ridge: Tikhonov regulariser of the implicit ridge regression.
    """
    _require_torch()
    from ..translation import ICLToLoRATranslator

    w0 = np.asarray(w0, dtype=float)
    h = np.asarray(features, dtype=float)
    a = np.asarray(actions, dtype=float)
    if h.shape[0] != a.shape[0]:
        raise ValueError("features and actions must have the same length")
    head = _torch_head(w0)
    translator = ICLToLoRATranslator(head, rank=rank, ridge=ridge, method=method)
    result = translator.adapt(
        torch.as_tensor(h, dtype=torch.float64),
        torch.as_tensor(a, dtype=torch.float64),
    )
    factors = (result.factors.A.detach().cpu().numpy(), result.factors.B.detach().cpu().numpy())
    return AdaptedHead(
        w0=w0.copy(),
        delta=result.delta.detach().cpu().numpy().astype(float),
        factors=factors,
        method=method,
        rank=int(result.rank),
        diagnostics=dict(result.diagnostics),
    )


def fit_gd_lora_head(
    w0: np.ndarray,
    features: np.ndarray,
    actions: np.ndarray,
    *,
    rank: int = 2,
    steps: int = 400,
    seed: int = 0,
) -> AdaptedHead:
    """The standard practice baseline: Adam on LoRA factors (with lr selection)."""
    _require_torch()
    from ..baselines import fit_gd_lora

    head = _torch_head(w0)
    fit = fit_gd_lora(
        head,
        torch.as_tensor(features, dtype=torch.float64),
        torch.as_tensor(actions, dtype=torch.float64),
        rank=rank,
        steps=steps,
        seed=seed,
        verbose=False,
    )
    delta = fit.factors.delta().detach().cpu().numpy().astype(float)
    return AdaptedHead(
        w0=np.asarray(w0, dtype=float).copy(),
        delta=delta,
        factors=(
            fit.factors.A.detach().cpu().numpy().astype(float),
            fit.factors.B.detach().cpu().numpy().astype(float),
        ),
        method="gd_lora",
        rank=int(fit.factors.rank),
        diagnostics={
            "train_mse_after": float(fit.train_mse),
            "best_lr": float(fit.best_lr),
            "steps": int(fit.steps),
            "total_ms": float(fit.time_ms),
            "adapter_bytes": int(fit.factors.footprint_bytes()),
        },
    )


def zero_adaptation(w0: np.ndarray, *, rank: int = 0) -> AdaptedHead:
    """The zero-shot baseline (no adaptation)."""
    w0 = np.asarray(w0, dtype=float)
    return AdaptedHead(
        w0=w0.copy(),
        delta=np.zeros_like(w0),
        factors=(np.zeros((0, w0.shape[1])), np.zeros((w0.shape[0], 0))),
        method="zero",
        rank=0,
        diagnostics={"train_mse_after": float("nan")},
    )


def feature_config_for(task: ControlTask):
    """Deployment feature configuration matching a task definition."""
    from ..deploy.checkpoint import FeatureConfig

    return FeatureConfig(
        kind=task.kind.value,
        error_scale=task.error_scale.copy(),
        velocity_scale=task.velocity_scale.copy(),
        include_bias=True,
    )


def head_to_checkpoint(
    adapted: AdaptedHead,
    task: ControlTask,
    *,
    spec,
    metrics: dict | None = None,
    provenance: dict | None = None,
):
    """Build (but do not write) a deployment checkpoint from an adaptation."""
    from ..deploy.checkpoint import AdapterCheckpoint

    return AdapterCheckpoint(
        head_w0=adapted.w0,
        delta=adapted.delta,
        feature=feature_config_for(task),
        meta={
            "task": {
                "key": task.key,
                "instruction": task.instruction,
                "kind": task.kind.value,
                "split": task.split,
                "gain": task.gain.tolist(),
                "feedforward": task.feedforward.tolist(),
                "bias": task.bias.tolist(),
                "n_actions": task.n_actions,
            },
            "metrics": metrics or {},
            "method": adapted.method,
            "rank": adapted.rank,
            "diagnostics": {
                key: value
                for key, value in adapted.diagnostics.items()
                if isinstance(value, (int, float, str))
            },
            "robot": {
                "spec_key": spec.key,
                "version": spec.version,
                "side": spec.side,
                "joint_names": list(spec.joint_names),
                "n_joints": spec.n_joints,
            },
            "provenance": provenance or {},
        },
    )
