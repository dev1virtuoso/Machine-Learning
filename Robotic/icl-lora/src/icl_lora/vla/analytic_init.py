"""Closed-form reduced-rank-regression initialisation of LoRA factors.

Phase 1 showed that, for a frozen **linear** action head, the analytic update
``Delta* = G S^-1`` projected by reduced-rank regression reproduces gradient
descent exactly.  For a deep flow-matching action expert that identity no longer
holds.  This module reuses the *same closed-form projection* as a **one-shot
initialiser** of the LoRA factors, before any gradient step:

For every target linear layer ``l`` with input activations ``H_l (N, d_in)``:

1. run the frozen model once on a flow-matching demo batch;
2. take one backward pass and read the gradient of the loss w.r.t. the layer
   output, ``dL/dY_l (N, d_out)``;
3. set the *desired output change* to the descent direction
   ``R_l = -eta * dL/dY_l``;
4. solve the project's reduced-rank regression problem::

       S_l   = H_l^T H_l + lambda I
       G_l   = R_l^T H_l
       M_l   = G_l S_l^{-1/2}
       M_r   = SVD_r(M_l)
       Delta_l = eta * M_r S_l^{-1/2}

   (the ``eta`` factor is applied after the SVD, so the grid search is cheap);
5. factorise ``Delta_l`` exactly into ``B A`` via :func:`icl_lora.lora.factorize_delta`.

The step scale ``eta`` is selected by a small grid search on the *demonstration*
flow-matching loss only (never held-out data).  ``eta = 0`` is always in the
grid, so the analytic initialiser can never make the demo loss worse than the
zero initialisation by construction; that selection bias is reported explicitly
in the study.

Modes
-----
``gradient_all``   the one-backward layer-local mode above, applied to every
                   linear layer of the action expert.
``output_only``    **forward-only, no backward**: only the final action readout
                   is initialised, from the direct velocity residual
                   ``R = v_target - y_pred`` of a single forward pass.

The gradient mode still uses exactly one backward pass, so it is *not*
gradient-free; the claim is only that it replaces *iterative* training for the
initialisation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .lora_all import LoRALinear, lora_wrappers, set_lora_deltas, zero_lora
from .model import VLAModel, make_flow_batch

DEFAULT_ETA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0)


# ---------------------------------------------------------------------------
# The closed form (identical to icl_lora.translation's RRR projection)
# ---------------------------------------------------------------------------


def inverse_sqrt(matrix: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Symmetric inverse square root via an eigendecomposition."""
    evals, evecs = torch.linalg.eigh(matrix)
    evals = evals.clamp_min(eps)
    return (evecs * evals.rsqrt()) @ evecs.T


def rrr_solve(
    features: torch.Tensor,
    targets: torch.Tensor,
    rank: int,
    ridge: float = 0.0,
) -> dict[str, Any]:
    """Solve the rank-``rank`` reduced-rank regression problem in closed form.

    This is the project's Phase-1 formula applied to ``H = features`` and
    ``R = targets``::

        S = H^T H + lambda I
        G = R^T H
        M = G S^{-1/2}
        Delta_r = SVD_r(M) S^{-1/2}

    Args:
        features: ``(N, d_in)`` layer inputs (``H``).
        targets: ``(N, d_out)`` desired output changes (``R``).
        rank: target LoRA rank.
        ridge: Tikhonov regulariser ``lambda``.

    Returns:
        Dict with ``delta (d_out, d_in)``, ``full_delta`` (unconstrained ridge
        solution), ``singular_values``, ``effective_rank`` and
        ``captured_energy = ||delta||_F^2 / ||full_delta||_F^2``.
    """
    if features.dim() != 2 or targets.dim() != 2:
        raise ValueError("features and targets must be 2-D")
    if features.shape[0] != targets.shape[0]:
        raise ValueError("features and targets must have the same number of rows")
    if ridge < 0:
        raise ValueError("ridge must be non-negative")
    h = features.detach().to(torch.float64)
    r = targets.detach().to(torch.float64)
    _n, d_in = h.shape
    d_out = r.shape[1]

    s = h.T @ h + ridge * torch.eye(d_in, dtype=torch.float64)
    g = r.T @ h
    s_inv = torch.linalg.solve(s, torch.eye(d_in, dtype=torch.float64))
    full_delta = g @ s_inv
    m = g @ inverse_sqrt(s)
    u, sv, vh = torch.linalg.svd(m, full_matrices=False)
    effective_rank = max(0, min(int(rank), min(d_out, d_in), int(sv.numel())))
    if effective_rank == 0:
        delta = torch.zeros(d_out, d_in, dtype=torch.float64)
    else:
        m_r = (u[:, :effective_rank] * sv[:effective_rank]) @ vh[:effective_rank, :]
        delta = m_r @ inverse_sqrt(s)
    full_norm2 = float((full_delta**2).sum().clamp_min(1e-300))
    delta_norm2 = float((delta**2).sum())
    return {
        "delta": delta,
        "full_delta": full_delta,
        "singular_values": sv[:effective_rank],
        "effective_rank": effective_rank,
        "captured_energy": delta_norm2 / full_norm2 if full_norm2 > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Hook-based activation / gradient capture
# ---------------------------------------------------------------------------


@dataclass
class LayerProblem:
    """One layer's local regression problem ``H @ Delta^T ~= R``."""

    name: str
    features: torch.Tensor  # (N, d_in)
    targets: torch.Tensor  # (N, d_out)
    mode: str = "gradient"


def _flatten_activations(tensor: torch.Tensor, expected_last: int) -> torch.Tensor:
    if tensor.shape[-1] != expected_last:
        raise ValueError(f"expected last dim {expected_last}, got {tuple(tensor.shape)}")
    return tensor.reshape(-1, expected_last)


def capture_gradient_problems(
    model: VLAModel,
    wrappers: dict[str, LoRALinear],
    obs: torch.Tensor,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    *,
    n_times: int = 2,
    seed: int = 0,
) -> dict[str, LayerProblem]:
    """Capture ``H_l`` and the descent direction ``-dL/dY_l`` for every wrapper.

    Exactly one backward pass is taken through the frozen model.  The
    observations are marked ``requires_grad`` only so that PyTorch builds the
    activation graph; no model parameter receives a gradient.

    Args:
        model: frozen VLA.
        wrappers: injected LoRA wrappers (their deltas should be zero).
        obs, tokens, actions: demonstration chunk batch.
        n_times: independent flow times/noises per action chunk.
        seed: seed of the flow-time/noise draw.
    """
    model.eval()
    batch = make_flow_batch(
        actions, generator=torch.Generator().manual_seed(int(seed)), n_times=int(n_times)
    )
    obs_in = obs.repeat(int(n_times), 1, 1, 1).requires_grad_(True)
    tokens_in = tokens.repeat(int(n_times), 1)

    captured: dict[str, dict[str, torch.Tensor | None]] = {
        name: {"input": None, "grad": None} for name in wrappers
    }
    hooks = []
    for name, wrapper in wrappers.items():
        def forward_hook(module, inputs, output, *, name=name):
            captured[name]["input"] = inputs[0].detach()
            if isinstance(output, torch.Tensor) and output.requires_grad:
                output.register_hook(lambda grad, name=name: captured[name].update(grad=grad.detach()))

        hooks.append(wrapper.register_forward_hook(forward_hook))
    try:
        pred = model(obs_in, tokens_in, batch["x_t"], batch["t"])
        loss = F.mse_loss(pred, batch["velocity"])
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()

    problems: dict[str, LayerProblem] = {}
    for name, wrapper in wrappers.items():
        item = captured[name]
        if item["input"] is None or item["grad"] is None:
            continue
        features = _flatten_activations(item["input"], wrapper.in_features).to(torch.float32)
        grad = _flatten_activations(item["grad"], wrapper.out_features).to(torch.float32)
        problems[name] = LayerProblem(name=name, features=features, targets=-grad, mode="gradient")
    return problems


def capture_output_residual(
    model: VLAModel,
    wrappers: dict[str, LoRALinear],
    output_name: str,
    obs: torch.Tensor,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    *,
    n_times: int = 1,
    seed: int = 0,
) -> LayerProblem:
    """Forward-only capture of the final action-readout residual (no backward).

    The readout is the last linear layer of the action expert.  Its target is the
    direct velocity residual ``v_target - y_pred`` of the same forward pass.
    """
    if output_name not in wrappers:
        raise KeyError(f"no LoRA wrapper named {output_name!r}")
    wrapper = wrappers[output_name]
    model.eval()
    batch = make_flow_batch(
        actions, generator=torch.Generator().manual_seed(int(seed)), n_times=int(n_times)
    )
    obs_in = obs.repeat(int(n_times), 1, 1, 1)
    tokens_in = tokens.repeat(int(n_times), 1)
    captured: dict[str, torch.Tensor] = {}

    def forward_hook(module, inputs, output):
        captured["input"] = inputs[0].detach()
        captured["output"] = output.detach()

    hook = wrapper.register_forward_hook(forward_hook)
    try:
        with torch.no_grad():
            model(obs_in, tokens_in, batch["x_t"], batch["t"])
    finally:
        hook.remove()
    features = _flatten_activations(captured["input"], wrapper.in_features)
    predicted = _flatten_activations(captured["output"], wrapper.out_features)
    residual = _flatten_activations(batch["velocity"], wrapper.out_features) - predicted
    return LayerProblem(name=output_name, features=features, targets=residual, mode="output")


# ---------------------------------------------------------------------------
# Public initialiser
# ---------------------------------------------------------------------------


@dataclass
class AnalyticInitResult:
    """Outcome of one analytic initialisation."""

    mode: str
    eta: float
    eta_losses: dict[str, float]
    probe_loss_before: float
    probe_loss_after: float
    layer_diagnostics: list[dict[str, Any]]
    uses_backward: bool
    n_times: int
    wall_clock_s: float
    deltas: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def improved(self) -> bool:
        return self.probe_loss_after < self.probe_loss_before

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly summary (the dense deltas are omitted)."""
        return {
            "mode": self.mode,
            "eta": self.eta,
            "eta_losses": self.eta_losses,
            "probe_loss_before": self.probe_loss_before,
            "probe_loss_after": self.probe_loss_after,
            "improved": self.improved,
            "uses_backward": self.uses_backward,
            "n_times": self.n_times,
            "wall_clock_s": self.wall_clock_s,
            "layers": self.layer_diagnostics,
            "total_applied_delta_norm": float(
                sum(float(torch.linalg.matrix_norm(d, ord="fro")) ** 2 for d in self.deltas.values())
                ** 0.5
            ),
        }


class AnalyticInitializer:
    """Closed-form LoRA initialiser for a frozen :class:`VLAModel`.

    Args:
        model: frozen VLA whose action expert carries the LoRA wrappers.
        wrappers: mapping from dotted module name to :class:`LoRALinear`.
        rank: LoRA rank (defaults to each wrapper's rank).
        ridge: RRR ridge ``lambda``.
        eta_grid: candidate step scales, tuned on the demonstration loss only.
        probe_seed: seed for the fixed flow-matching probe batch used both for
            tuning and for reporting the probe loss.
        n_times: flow-time draws per demonstration chunk in the setup pass.
        output_name: final action-readout wrapper name (gradient + forward modes).
        verbose: print progress.
    """

    def __init__(
        self,
        model: VLAModel,
        wrappers: dict[str, LoRALinear],
        *,
        rank: int | None = None,
        ridge: float = 1e-4,
        eta_grid: Sequence[float] = DEFAULT_ETA_GRID,
        probe_seed: int = 0,
        n_times: int = 2,
        output_name: str | None = None,
        verbose: bool = False,
    ):
        if rank is not None and rank <= 0:
            raise ValueError("rank must be positive")
        self.model = model
        self.wrappers = wrappers
        self.rank = rank
        self.ridge = float(ridge)
        self.eta_grid = tuple(float(e) for e in eta_grid)
        if 0.0 not in self.eta_grid:
            self.eta_grid = (0.0,) + self.eta_grid
        self.probe_seed = int(probe_seed)
        self.n_times = int(n_times)
        self.output_name = output_name or self._detect_output_name()
        self.verbose = verbose

    def _detect_output_name(self) -> str:
        candidates = [
            name
            for name in self.wrappers
            if name == "action_expert.out" or name == "out" or name.endswith(".action_expert.out")
        ]
        if len(candidates) != 1:
            # Fall back to the unique linear layer whose output width matches the
            # action dimension (the final readout of the action expert).
            candidates = [
                name
                for name, wrapper in self.wrappers.items()
                if wrapper.out_features == int(self.model.config.action_dim)
            ]
        if len(candidates) != 1:
            raise ValueError(
                "cannot auto-detect the action-readout wrapper; pass output_name=..."
            )
        return candidates[0]

    def _rank_for(self, name: str) -> int:
        if self.rank is None:
            return self.wrappers[name].rank
        return min(int(self.rank), self.wrappers[name].rank)

    def _probe_batch(self, demo: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.probe_seed)
        return make_flow_batch(demo["action"], generator=generator, n_times=1)

    def _probe_loss(
        self, demo: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> float:
        self.model.eval()
        with torch.no_grad():
            pred = self.model(demo["obs"], demo["tokens"], batch["x_t"], batch["t"])
            return float(F.mse_loss(pred, batch["velocity"]))

    # -- public API --------------------------------------------------------
    def fit(
        self,
        demo: dict[str, torch.Tensor],
        mode: str = "gradient_all",
    ) -> AnalyticInitResult:
        """Fit the initialiser on a demonstration chunk batch and apply it.

        Args:
            demo: dict with ``obs (B,3,S,S)``, ``tokens (B,L)`` and
                ``action (B,H,A)`` tensors.
            mode: ``"gradient_all"`` (one backward, every layer) or
                ``"output_only"`` (forward-only final readout).
        """
        if mode not in ("gradient_all", "output_only"):
            raise ValueError(f"unknown mode {mode!r}")
        start = time.perf_counter()
        zero_lora(self.model)
        probe_batch = self._probe_batch(demo)
        loss_before = self._probe_loss(demo, probe_batch)

        if mode == "gradient_all":
            problems = capture_gradient_problems(
                self.model,
                self.wrappers,
                demo["obs"],
                demo["tokens"],
                demo["action"],
                n_times=self.n_times,
                seed=self.probe_seed + 1,
            )
        else:
            problems = {
                self.output_name: capture_output_residual(
                    self.model,
                    self.wrappers,
                    self.output_name,
                    demo["obs"],
                    demo["tokens"],
                    demo["action"],
                    n_times=1,
                    seed=self.probe_seed + 1,
                )
            }
        if self.verbose:
            print(f"[analytic-init] mode={mode} captured {len(problems)} layer problems")

        solutions: dict[str, dict[str, Any]] = {}
        for name in problems:
            problem = problems[name]
            rank = self._rank_for(name)
            sol = rrr_solve(
                problem.features,
                problem.targets,
                rank=rank,
                ridge=self.ridge,
            )
            sol.update(
                {
                    "name": name,
                    "d_in": int(problem.features.shape[1]),
                    "d_out": int(problem.targets.shape[1]),
                    "n_rows": int(problem.features.shape[0]),
                    "mode": problem.mode,
                }
            )
            solutions[name] = sol

        # Grid search on the demonstration flow-matching loss only.  The RRR
        # solution is linear in eta, so we solve once and rescale.
        eta_losses: dict[str, float] = {}
        best_eta: float | None = None
        best_loss = float("inf")
        for eta in self.eta_grid:
            deltas = {name: solutions[name]["delta"] * eta for name in solutions}
            set_lora_deltas(self.model, deltas)
            loss = self._probe_loss(demo, probe_batch)
            eta_losses[f"{eta:g}"] = loss
            if loss < best_loss - 1e-12 or (abs(loss - best_loss) <= 1e-12 and best_eta is not None and eta < best_eta):
                best_loss = loss
                best_eta = eta
        assert best_eta is not None
        applied = {name: solutions[name]["delta"] * best_eta for name in solutions}
        set_lora_deltas(self.model, applied)
        loss_after = self._probe_loss(demo, probe_batch)
        if abs(loss_after - best_loss) > 1e-9:  # pragma: no cover - defensive
            loss_after = self._probe_loss(demo, probe_batch)

        diagnostics = []
        for name, sol in solutions.items():
            diagnostics.append(
                {
                    "name": name,
                    "mode": sol["mode"],
                    "d_in": sol["d_in"],
                    "d_out": sol["d_out"],
                    "rank": sol["effective_rank"],
                    "n_rows": sol["n_rows"],
                    "singular_values": [float(v) for v in sol["singular_values"]],
                    "captured_energy": float(sol["captured_energy"]),
                    "full_delta_fro": float(torch.linalg.matrix_norm(sol["full_delta"], ord="fro")),
                    "rrr_delta_fro": float(torch.linalg.matrix_norm(sol["delta"], ord="fro")),
                    "applied_delta_fro": float(
                        torch.linalg.matrix_norm(applied[name], ord="fro")
                    ),
                }
            )
        result = AnalyticInitResult(
            mode=mode,
            eta=float(best_eta),
            eta_losses=eta_losses,
            probe_loss_before=float(loss_before),
            probe_loss_after=float(loss_after),
            layer_diagnostics=diagnostics,
            uses_backward=bool(mode == "gradient_all"),
            n_times=self.n_times,
            wall_clock_s=time.perf_counter() - start,
            deltas=applied,
        )
        if self.verbose:
            mean_energy = sum(d["captured_energy"] for d in diagnostics) / max(1, len(diagnostics))
            print(
                f"[analytic-init] eta={best_eta:g}  probe {loss_before:.5f} -> {loss_after:.5f}  "
                f"layers={len(diagnostics)}  mean captured energy={mean_energy:.3f}  "
                f"{result.wall_clock_s:.2f}s"
            )
        return result


def layer_energy_table(result: AnalyticInitResult) -> list[dict[str, Any]]:
    """Compact per-layer table (name, shape, rank, captured energy)."""
    return [
        {
            "layer": d["name"],
            "shape": f"{d['d_out']}x{d['d_in']}",
            "rank_used": d["rank"],
            "captured_energy": round(float(d["captured_energy"]), 4),
            "applied_delta_fro": round(float(d["applied_delta_fro"]), 5),
        }
        for d in result.layer_diagnostics
    ]
