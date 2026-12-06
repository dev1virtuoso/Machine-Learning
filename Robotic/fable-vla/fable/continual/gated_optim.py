"""Gated Adam: Adam in weight space with an admission-controlled, rank-projected step.

``GatedAdam`` differs from a stock optimiser in three ways, all of which the
certificate needs:

1. **The step is materialised before it is applied.**  For every adapted layer the
   optimiser computes the exact dense update ``dW`` that Adam *would* apply, so the
   forgetting ledger can evaluate ``W + dW`` for every previous task.
2. **The step can be rank-truncated on the fly.**  ``dW`` is truncated to the
   largest rank of a ladder that fits the budget, which is how FABLE "chooses the
   rank" of an update.
3. **A rejected step is a no-op.**  Parameters *and* Adam moments are left untouched,
   so a skipped update does not poison the next one.  The accumulated adapter is
   always projected back onto the current rank cap, so the rank controller can shrink
   the adapter at any time without re-initialisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..models.lora import AdapterStack, truncate_rank_torch

__all__ = ["GateDecision", "StepOutcome", "GatedAdam"]


@dataclass
class GateDecision:
    """Answer to "may I apply this update?"."""

    accepted: bool
    utilisation: float = 0.0
    worst_task: int = -1
    reason: str = "ok"
    estimates: Dict[int, float] = field(default_factory=dict)


@dataclass
class StepOutcome:
    """What actually happened during one optimiser step."""

    accepted: bool
    rank: int
    utilisation: float
    reason: str
    anchor: bool = False
    deltas: Dict[str, np.ndarray] = field(default_factory=dict)
    grad_norm: float = 0.0
    skipped: int = 0
    scale: float = 1.0


class GatedAdam:
    """Adam over the adapters' dense deltas with a pluggable admission gate."""

    def __init__(
        self,
        adapters: AdapterStack,
        lr: float = 1e-2,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        rank_ladder: Optional[Sequence[int]] = None,
        gate: Optional[Callable[[Dict[str, np.ndarray]], GateDecision]] = None,
        clip_grad: float = 0.0,
        strictly_capped: bool = True,
        projector: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]] = None,
    ) -> None:
        self.adapters = adapters
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.rank_ladder = list(rank_ladder) if rank_ladder else None
        self.gate = gate
        self.clip_grad = float(clip_grad)
        self.strictly_capped = bool(strictly_capped)
        self.projector = projector
        self.t = 0
        self._m: Dict[str, torch.Tensor] = {}
        self._v: Dict[str, torch.Tensor] = {}
        self.n_skipped = 0
        self.n_accepted = 0
        self._last_grad_norm = 0.0

    # -- basics --------------------------------------------------------------------------
    def zero_grad(self) -> None:
        for layer in self.adapters.layers.values():
            layer.delta.grad = None

    def set_gate(self, gate: Optional[Callable[[Dict[str, np.ndarray]], GateDecision]]) -> None:
        self.gate = gate

    def set_projector(
        self, projector: Optional[Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]]
    ) -> None:
        self.projector = projector

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    @property
    def last_grad_norm(self) -> float:
        return self._last_grad_norm

    # -- step ----------------------------------------------------------------------------
    def _proposal(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Compute Adam's step for every layer without mutating parameters or state."""
        t = self.t + 1
        bc1 = 1.0 - self.beta1**t
        bc2 = 1.0 - self.beta2**t
        proposals: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        norms = []
        for name, layer in self.adapters.items():
            p = layer.delta
            g = p.grad
            if g is None:
                continue
            norms.append(float(g.detach().norm()))
            m = self._m.get(name)
            v = self._v.get(name)
            if m is None:
                m = torch.zeros_like(p)
                v = torch.zeros_like(p)
            g = g.detach()
            m_new = self.beta1 * m + (1.0 - self.beta1) * g
            v_new = self.beta2 * v + (1.0 - self.beta2) * g * g
            m_hat = m_new / bc1
            v_hat = v_new / bc2
            step = -self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)
            if self.weight_decay:
                step = step - self.lr * self.weight_decay * p.detach()
            proposals[name] = (step, m_new, v_new)
        total = float(np.sqrt(sum(n * n for n in norms))) if norms else 0.0
        self._last_grad_norm = total
        if self.clip_grad > 0 and total > self.clip_grad and total > 0:
            scale = self.clip_grad / total
            proposals = {
                name: (step * scale, m, v) for name, (step, m, v) in proposals.items()
            }
            self._last_grad_norm = total * scale
        return proposals

    def _candidate_deltas(
        self,
        proposals: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        rank: int,
        scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Exact ``dW`` that would be applied at truncation rank ``rank`` and step scale."""
        out: Dict[str, torch.Tensor] = {}
        for name, layer in self.adapters.items():
            if name not in proposals:
                out[name] = torch.zeros_like(layer.delta)
                continue
            step, _, _ = proposals[name]
            cur = layer.delta.detach()
            if rank > 0:
                step = truncate_rank_torch(step, rank)
            if scale != 1.0:
                step = step * scale
            cand = cur + step
            if self.strictly_capped:
                cand = truncate_rank_torch(cand, layer.rank_cap)
            out[name] = cand - cur
        return out

    def _plans(self) -> List[Tuple[int, float, bool]]:
        """Admission plans, tried in order: the full step at each rank, then a bisection.

        The rank ladder is the coarse half of the decision ("which rank may I update?").
        If no rank admits a full step, the optimiser performs a *trust-region line
        search* on the step size at the lowest rank: it bisects the scale in ``(0, 1]``
        and commits the largest step that still fits every forgetting budget.  This is
        what keeps the learner plastic when the budget is tight -- a fixed
        ``{1, 0.5, 0.25, 0.1}`` grid wastes budget on steps that are either too large
        (rejected) or far smaller than necessary.
        """
        ladder = list(self.rank_ladder or [0])
        plans: List[Tuple[int, float, bool]] = [(r, 1.0, False) for r in ladder]
        if self.projector is not None:
            # second pass: same ranks, but the update is first pushed into the safe
            # subspace, which is where a full-size step can be admissible again.
            plans += [(r, 1.0, True) for r in ladder]
        return plans

    def _bisect_scale(
        self,
        proposals: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        rank: int,
    ) -> Optional[Tuple[Dict[str, torch.Tensor], float, "GateDecision"]]:
        """Largest admissible step scale at ``rank`` (6 bisection steps, ~1/64 grid)."""
        if self.gate is None:
            return None

        def admissible(scale: float):
            cand = self._candidate_deltas(proposals, rank, scale)
            if self.projector is not None:
                cand = self.projector(cand)
            np_cand = {k: v.detach().float().cpu().numpy().astype(np.float64) for k, v in cand.items()}
            decision = self.gate(np_cand)
            return (cand, decision) if decision.accepted else (None, decision)

        best = None
        lo, hi = 0.0, 1.0
        last_decision = None
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            cand, decision = admissible(mid)
            last_decision = decision
            if cand is not None:
                best = (cand, mid, decision)
                lo = mid
            else:
                hi = mid
        if best is None:
            return None
        return best

    def step(self) -> StepOutcome:
        proposals = self._proposal()
        if not proposals:
            return StepOutcome(accepted=False, rank=0, utilisation=0.0, reason="no_grad", skipped=self.n_skipped)

        # Which truncation ranks to try.  With a gate, walk the ladder from high to
        # low and let the gate accept the largest rank that fits the budget.
        if self.gate is None:
            plans = [(0, 1.0, False)]  # 0 -> only the accumulated rank cap applies
        else:
            plans = self._plans()

        decision = GateDecision(accepted=True, reason="ungated")
        chosen_rank = 0
        chosen_scale = 1.0
        chosen: Optional[Dict[str, torch.Tensor]] = None
        for rank, scale, projected in plans:
            cand = self._candidate_deltas(proposals, rank, scale)
            if projected and self.projector is not None:
                cand = self.projector(cand)
            if self.gate is None:
                chosen, chosen_rank, chosen_scale = cand, rank, scale
                break
            np_cand = {k: v.detach().float().cpu().numpy().astype(np.float64) for k, v in cand.items()}
            decision = self.gate(np_cand)
            if decision.accepted:
                chosen, chosen_rank, chosen_scale = cand, rank, scale
                break
        if chosen is None and self.gate is not None and plans:
            # trust-region line search at the most conservative rank
            better = self._bisect_scale(proposals, plans[-1][0])
            if better is not None:
                chosen, chosen_scale, decision = better
                chosen_rank = plans[-1][0]
        if chosen is None:
            # nothing fit the budget: skip the update entirely
            self.n_skipped += 1
            return StepOutcome(
                accepted=False,
                rank=0,
                utilisation=decision.utilisation,
                reason=decision.reason,
                skipped=self.n_skipped,
            )

        # commit
        with torch.no_grad():
            for name, layer in self.adapters.items():
                if name in chosen:
                    layer.delta.add_(chosen[name])
            for name, (_, m_new, v_new) in proposals.items():
                self._m[name] = m_new.detach()
                self._v[name] = v_new.detach()
        self.t += 1
        self.n_accepted += 1
        deltas_np = {k: v.detach().float().cpu().numpy().astype(np.float64) for k, v in chosen.items()}
        return StepOutcome(
            accepted=True,
            rank=chosen_rank,
            utilisation=decision.utilisation,
            reason=decision.reason,
            deltas=deltas_np,
            grad_norm=self._last_grad_norm,
            skipped=self.n_skipped,
            scale=chosen_scale,
        )

    # -- state ---------------------------------------------------------------------------
    def state_dict(self) -> Dict[str, object]:
        return {
            "t": self.t,
            "m": {k: v.cpu() for k, v in self._m.items()},
            "v": {k: v.cpu() for k, v in self._v.items()},
            "n_skipped": self.n_skipped,
            "n_accepted": self.n_accepted,
        }
