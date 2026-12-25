"""L.E.P.A.U.T.E. — real-geometry ``nn.Module`` layer.

This module is the learnable counterpart of :mod:`real_geometry`.  It provides
the twelve building blocks that model geometry beyond a single global group:
partial/local symmetry, controllable soft equivariance, continuous-time flow,
graded Clifford representations, manifold normalisation and deployment pruning:

============================  =============================================
class                         capability
============================  =============================================
``CliffordFeatureLift``        scalar feature map -> Cl(3,0) multivectors
``CliffordPool``               grade-aware, chirality-preserving invariants
``CliffordEquivariantBlock``   conv + lift + geometric product + pool
``CliffordEquivariantNet``     small equivariant classifier (prunable chains)
``LieBatchNorm``               manifold batch normalisation (SO(3) / SPD)
``SoftEquivarianceGate``       per-position learned alpha in [0, 1]
``TunableSoftEquivariance``    truncated commutant weight projection + alpha
``MoLieGroupGate``             rotation / translation / scale expert gating
``LieGroupoidConv2d``          partial (arrow defined) message passing
``FlowEquivariantRNN``         local-frame flow-equivariant recurrence
``MotionEquivariantConvLSTM``  gauge-symmetric conv LSTM
``SteerableNeuralODE``         equivariant RK4 integration on (pose, features)
============================  =============================================

All modules are batch-first, float32 by default, and keep the same public
semantics as the contract: they are *equivariant by construction* wherever the
contract requires it (flow / groupoid / conv-LSTM / neural ODE), and the
soft-equivariance machinery exposes an explicit ``alpha`` in ``[0, 1]`` with a
monotonically improving commutation error as ``alpha -> 1``.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import real_geometry as rg

__all__ = [
    "CliffordFeatureLift",
    "CliffordPool",
    "CliffordEquivariantBlock",
    "CliffordEquivariantNet",
    "LieBatchNorm",
    "SoftEquivarianceGate",
    "TunableSoftEquivariance",
    "MoLieGroupGate",
    "LieGroupoidConv2d",
    "FlowEquivariantRNN",
    "MotionEquivariantConvLSTM",
    "SteerableNeuralODE",
    "DEFAULT_GROUP_SIZE",
    "so2_block_generator",
]

#: default channel group size used by the equivariant pruning utilities.
DEFAULT_GROUP_SIZE = 4


# ===========================================================================
# Small helpers
# ===========================================================================

def so2_block_generator(n: int) -> np.ndarray:
    """Block-diagonal SO(2) generator ``diag(J, J, ...)`` for an ``n``-dim space.

    Its exact commutant is the algebra of block-diagonal complex-linear maps
    (``2x2`` blocks ``[[a, -b], [b, a]]``); this is the default reference group
    action for :class:`TunableSoftEquivariance` (channel-pair rotations).
    """
    n = int(max(1, n))
    g = np.zeros((n, n), dtype=np.float64)
    for i in range(0, n - 1, 2):
        g[i, i + 1] = -1.0
        g[i + 1, i] = 1.0
    return g


def _logit(p: float) -> float:
    p = float(min(max(p, 1e-6), 1.0 - 1e-6))
    return math.log(p / (1.0 - p))


def _check_multivector(a: torch.Tensor) -> None:
    if a.shape[-1] != 8:
        raise ValueError(
            f"expected Cl(3,0) multivectors with last dim 8, got {tuple(a.shape)}"
        )


# ===========================================================================
# 4. Clifford Cl(3,0) nets
# ===========================================================================

class CliffordFeatureLift(nn.Module):
    """Lift a scalar feature map into graded Cl(3,0) multivectors.

    ``(B, C, H, W) -> (B, Cout, H, W, 8)`` — one 3x3 convolution predicts the
    eight components ``[1, e1, e2, e3, e12, e13, e23, e123]`` per spatial
    position.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: Optional[int] = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if int(out_channels) < 1:
            raise ValueError("out_channels must be >= 1")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        if padding is None:
            padding = int(kernel_size) // 2
        self.conv = nn.Conv2d(
            self.in_channels,
            self.out_channels * 8,
            kernel_size=int(kernel_size),
            padding=int(padding),
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
        y = self.conv(x)
        b, _, h, w = y.shape
        # (B, Cout*8, H, W) -> (B, Cout, H, W, 8)
        return (
            y.view(b, self.out_channels, 8, h, w)
            .permute(0, 1, 3, 4, 2)
            .contiguous()
        )


class CliffordPool(nn.Module):
    """Grade-aware, chirality-preserving pooling of Cl(3,0) multivectors.

    Keeps the mean of **every** grade (a mean-field pooling of the vector grade
    only would destroy handedness) and returns the rotation invariants
    ``[|g0|, |g1|, |g2|, |g3|, chirality]``.

    Shapes:

    * ``(B, C, ..., 8)`` -> ``(B, 5 * C)`` (all dims between channel and grade),
    * ``(N, 8)``         -> ``(5,)``.
    """

    def __init__(self, native: Optional[bool] = None) -> None:
        super().__init__()
        #: ``native=False`` forces the pure-torch path (ONNX / export safety).
        self.native = native

    def _grade_norm(self, a: torch.Tensor, k: int) -> torch.Tensor:
        return rg.clifford_grade_norm(a, k, native=self.native)

    def forward(self, a: torch.Tensor, dims: Optional[Sequence[int]] = None) -> torch.Tensor:
        _check_multivector(a)
        if dims is None:
            if a.dim() >= 3:
                dims = tuple(range(2, a.dim() - 1))
            else:
                dims = (0,)
        dims = tuple(int(d) for d in dims)

        if a.dim() >= 3:
            batched = a
            if dims:
                pooled = batched.mean(dim=dims)
                chir = batched[..., 7].mean(dim=dims)
            else:
                pooled = batched
                chir = batched[..., 7]
            parts = [self._grade_norm(pooled, k) for k in range(4)]
            parts.append(chir)
            invariants = torch.stack(parts, dim=-1)  # (B, C, 5)
            return invariants.reshape(a.shape[0], -1)

        # single-sample batch (N, 8)
        reduce_dims = dims or (0,)
        pooled = a.mean(dim=tuple(reduce_dims))
        chir = a[..., 7].mean(dim=tuple(reduce_dims))
        parts = [self._grade_norm(pooled, k) for k in range(4)]
        parts.append(chir)
        return torch.stack(parts, dim=-1)

    @staticmethod
    def chirality(a: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """Signed mean pseudoscalar along ``dim`` (handedness signature)."""
        return rg.clifford_chirality(a, dim=dim)


class CliffordEquivariantBlock(nn.Module):
    """Conv + Clifford lift + geometric product + invariant pool.

    ``x (B, C, H, W) -> (B, out_channels)``: the features are lifted to
    multivectors, mixed with a Clifford-bilinear convolution (left
    multiplication by a learned multivector field), multiplied geometrically
    and pooled into rotation invariants, which a linear layer projects to
    ``out_channels``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int = 8,
        kernel_size: int = 3,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.lift = CliffordFeatureLift(
            self.in_channels, self.hidden_channels, kernel_size=kernel_size, bias=bias
        )
        self.mix = nn.Conv2d(
            self.hidden_channels * 8,
            self.hidden_channels * 8,
            kernel_size=1,
            bias=True,
        )
        self.pool = CliffordPool()
        self.proj = nn.Linear(5 * self.hidden_channels, self.out_channels)
        self.product_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mv = self.lift(x)  # (B, Hc, H, W, 8)
        b, hc, h, w = mv.shape[:4]
        flat = mv.permute(0, 1, 4, 2, 3).reshape(b, hc * 8, h, w)
        mixed = (
            self.mix(flat)
            .view(b, hc, 8, h, w)
            .permute(0, 1, 3, 4, 2)
            .contiguous()
        )
        product = rg.clifford_product(mv, mixed) * self.product_scale
        invariants = self.pool(product)
        return self.proj(invariants)


class CliffordEquivariantNet(nn.Module):
    """Small Clifford-equivariant classifier with 1:1 conv/BN pruning chains.

    The ``features`` sequential implements the exact
    ``Conv2d -> BatchNorm2d -> Conv2d/Linear`` layout expected by
    :func:`real_geometry.structured_prune_equivariant`; the Clifford head lifts
    the globally pooled vector into multivectors, takes a geometric product and
    pools the graded invariants before the classifier.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        width: int = 32,
        hidden: int = 16,
        clifford_hidden: Optional[int] = None,
        group_size: int = DEFAULT_GROUP_SIZE,
    ) -> None:
        super().__init__()
        group_size = max(1, int(group_size))
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.width = int(width)
        self.hidden = int(hidden)
        self.group_size = group_size

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, self.width, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.width),
            nn.GELU(),
            nn.Conv2d(self.width, self.width, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.width),
            nn.GELU(),
            nn.Conv2d(self.width, self.width, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.width),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.width, self.hidden),
        )
        clifford_hidden = clifford_hidden or max(2, self.hidden // 4)
        self.clifford_block = CliffordEquivariantBlock(
            self.hidden, self.hidden, hidden_channels=clifford_hidden
        )
        self.head = nn.Linear(self.hidden, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = z.view(z.shape[0], -1, 1, 1)
        features = self.clifford_block(z)
        return self.head(features)


# ===========================================================================
# 6a. LieBN — manifold batch normalisation
# ===========================================================================

class LieBatchNorm(nn.Module):
    """Batch normalisation on the rotation manifold (or on SPD matrices).

    ``kind="so3"``: input ``(B, 3, 3)`` rotations.  In ``train()`` mode the
    batch is normalised with :func:`real_geometry.liebn_normalize_so3` (zero
    tangent mean / unit tangent variance around the batch Karcher mean) and the
    running geodesic mean / per-axis variance are updated with ``momentum``.
    In ``eval()`` mode the frozen statistics are used
    (:func:`real_geometry.liebn_apply_so3`).

    ``kind="spd"``: input ``(B, 3, 3)`` symmetric positive-definite matrices;
    log-Euclidean whitening with running statistics.
    """

    def __init__(
        self,
        kind: str = "so3",
        eps: float = 1e-6,
        momentum: float = 0.1,
        native: Optional[bool] = None,
    ) -> None:
        super().__init__()
        if kind not in ("so3", "spd"):
            raise ValueError(f"unknown LieBatchNorm kind {kind!r}")
        self.kind = kind
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.native = native
        self.register_buffer("running_mean", torch.eye(3))
        self.register_buffer("running_var", torch.ones(3))
        self.register_buffer("running_log_mean", torch.zeros(3, 3))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _spd_sym(c: torch.Tensor) -> torch.Tensor:
        return 0.5 * (c + c.transpose(-1, -2))

    @classmethod
    def _spd_log(cls, c: torch.Tensor) -> torch.Tensor:
        vals, vecs = torch.linalg.eigh(cls._spd_sym(c))
        vals = torch.clamp(vals, min=1e-12)
        return (vecs * torch.log(vals).unsqueeze(-2)) @ vecs.transpose(-1, -2)

    @classmethod
    def _spd_exp(cls, s: torch.Tensor) -> torch.Tensor:
        vals, vecs = torch.linalg.eigh(cls._spd_sym(s))
        return (vecs * torch.exp(vals).unsqueeze(-2)) @ vecs.transpose(-1, -2)

    @torch.no_grad()
    def _update_so3(self, mean: torch.Tensor, var: torch.Tensor) -> None:
        mean = mean.to(device=self.running_mean.device, dtype=self.running_mean.dtype)
        var = var.to(device=self.running_var.device, dtype=self.running_var.dtype)
        if int(self.num_batches_tracked) == 0:
            self.running_mean.copy_(mean)
            self.running_var.copy_(var)
        else:
            m = float(self.momentum)
            delta = rg.so3_log(
                self.running_mean.transpose(-1, -2) @ mean, native=False
            )
            self.running_mean.copy_(
                self.running_mean @ rg.so3_exp(delta, native=False)
            )
            self.running_var.mul_(1.0 - m).add_(var, alpha=m)
        self.num_batches_tracked += 1

    @torch.no_grad()
    def _update_spd(self, log_mean: torch.Tensor) -> None:
        log_mean = log_mean.to(
            device=self.running_log_mean.device, dtype=self.running_log_mean.dtype
        )
        if int(self.num_batches_tracked) == 0:
            self.running_log_mean.copy_(log_mean)
            self.running_var.fill_(1.0)
        else:
            m = float(self.momentum)
            self.running_log_mean.mul_(1.0 - m).add_(log_mean, alpha=m)
        self.num_batches_tracked += 1

    # -- forward ---------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 2 or x.shape[-2:] != (3, 3):
            raise ValueError(f"expected (..., 3, 3), got {tuple(x.shape)}")
        single = x.dim() == 2
        if single:
            x = x.unsqueeze(0)
        dtype = x.dtype
        if self.kind == "so3":
            if self.training:
                out, mean, var = rg.liebn_normalize_so3(
                    x, eps=self.eps, native=self.native
                )
                self._update_so3(mean.detach(), var.detach())
            else:
                out = rg.liebn_apply_so3(
                    x,
                    self.running_mean.to(dtype=dtype, device=x.device),
                    self.running_var.to(dtype=dtype, device=x.device),
                    eps=self.eps,
                    native=self.native,
                )
        else:  # spd
            log_c = self._spd_log(x)
            if self.training:
                log_mean = log_c.mean(dim=0)
                out = self._spd_exp(log_c - log_mean.unsqueeze(0))
                self._update_spd(log_mean.detach())
            else:
                out = self._spd_exp(
                    log_c - self.running_log_mean.to(dtype=dtype, device=x.device)
                )
        return out.squeeze(0) if single else out

    def extra_repr(self) -> str:
        return f"kind={self.kind}, eps={self.eps}, momentum={self.momentum}"


# ===========================================================================
# 2. Tunable soft equivariance
# ===========================================================================

class SoftEquivarianceGate(nn.Module):
    """Per-position learned blend between raw and equivariant features.

    ``out = (1 - alpha) * raw + alpha * equivariant`` with
    ``alpha in [0, 1]`` predicted by a 1x1 conv gate for every spatial
    position.  ``alpha = 1`` is strict equivariance, ``alpha = 0`` disables it.
    """

    def __init__(
        self,
        channels: int,
        init_alpha: float = 0.5,
        hidden_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        channels = int(channels)
        hidden_channels = int(hidden_channels or max(1, channels // 4))
        self.channels = channels
        self.init_alpha = float(min(max(init_alpha, 0.0), 1.0))
        self.gate = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, _logit(self.init_alpha))

    def alpha_map(self, raw: torch.Tensor) -> torch.Tensor:
        """Per-position gate values ``(B, 1, H, W)`` in ``[0, 1]``."""
        if raw.dim() != 4:
            raise ValueError(f"expected (B, C, H, W), got {tuple(raw.shape)}")
        return torch.sigmoid(self.gate(raw))

    def forward(self, raw: torch.Tensor, equivariant: torch.Tensor) -> torch.Tensor:
        if raw.shape != equivariant.shape:
            raise ValueError(
                "raw and equivariant features must have the same shape: "
                f"{tuple(raw.shape)} vs {tuple(equivariant.shape)}"
            )
        alpha = self.alpha_map(raw)
        return (1.0 - alpha) * raw + alpha * equivariant

    @torch.no_grad()
    def set_fixed_alpha(self, alpha: float) -> None:
        """Force a constant gate value (useful for analysis / tests)."""
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, _logit(alpha))


class TunableSoftEquivariance(nn.Module):
    """Architecture-agnostic soft-equivariance weight projection.

    ``project_(module)`` / ``apply_to(module)`` project every eligible *square*
    2-D parameter onto the (truncated) commutant of the reference generator
    with :func:`real_geometry.project_weights_onto_equivariant_subspace`
    (truncation threshold ``b``), then write the convex blend

    ``W(alpha) = (1 - alpha) * W_raw + alpha * W_projected``

    back into the module.  ``alpha = 0`` keeps the raw architecture, ``alpha = 1``
    is strict equivariance; :meth:`set_alpha` re-blends and
    :meth:`measure_commutation_error` reports the (monotonically decreasing)
    commutation residual ``||W G - G W||_F / ||W||_F``.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        threshold: float = 0.1,
        generators=None,
    ) -> None:
        super().__init__()
        self.alpha = float(min(max(alpha, 0.0), 1.0))
        self.threshold = float(max(threshold, 0.0))
        self.generators = generators
        self._records: List[dict] = []
        self._targets: List[nn.Module] = []
        self.last_apply_report: Dict[str, object] = {}

    # -- generators ------------------------------------------------------
    def generator_for(self, n: int) -> np.ndarray:
        n = int(n)
        if self.generators is not None:
            if isinstance(self.generators, dict):
                if n in self.generators:
                    g = np.asarray(self.generators[n], dtype=np.float64)
                    if g.shape == (n, n):
                        return g
            else:
                g = np.asarray(self.generators, dtype=np.float64)
                if g.shape == (n, n):
                    return g
                gens = list(self.generators)
                if len(gens) == 1:
                    g = np.asarray(gens[0], dtype=np.float64)
                    if g.shape == (n, n):
                        return g
        return so2_block_generator(n)

    @staticmethod
    def _eligible(param: nn.Parameter) -> Optional[int]:
        if param.dim() != 2:
            return None
        r, c = int(param.shape[0]), int(param.shape[1])
        if r != c:
            return None
        return r

    # -- projection ------------------------------------------------------
    @torch.no_grad()
    def project_(self, module: nn.Module) -> Dict[str, object]:
        """Project eligible weights and write the current ``alpha`` blend."""
        records: List[dict] = []
        skipped = 0
        for name, param in module.named_parameters():
            n = self._eligible(param)
            if n is None:
                skipped += 1
                continue
            generator = self.generator_for(n)
            weight = param.detach().double().cpu().numpy()
            projected, residual = rg.project_weights_onto_equivariant_subspace(
                weight, generator, threshold=self.threshold
            )
            records.append(
                {
                    "module": module,
                    "name": name,
                    "raw": param.detach().clone(),
                    "projected": torch.as_tensor(
                        projected, dtype=param.dtype, device=param.device
                    ),
                    "generator": generator,
                    "residual": float(residual),
                }
            )
        self._records.extend(records)
        if module not in self._targets:
            self._targets.append(module)
        self._write_blend()
        mean_residual = (
            float(np.mean([r["residual"] for r in records])) if records else 0.0
        )
        self.last_apply_report = {
            "projected": len(records),
            "skipped": int(skipped),
            "mean_projection_residual": mean_residual,
            "alpha": float(self.alpha),
            "threshold": float(self.threshold),
            "commutation_error": self.measure_commutation_error(),
        }
        return dict(self.last_apply_report)

    def apply_to(self, module: nn.Module) -> Dict[str, object]:
        """Alias of :meth:`project_` (``project_`` nomenclature per contract)."""
        return self.project_(module)

    @torch.no_grad()
    def _write_blend(self) -> None:
        a = float(self.alpha)
        for rec in self._records:
            params = dict(rec["module"].named_parameters())
            param = params.get(rec["name"])
            if param is None:
                continue
            raw = rec["raw"].to(device=param.device, dtype=param.dtype)
            projected = rec["projected"].to(device=param.device, dtype=param.dtype)
            param.data.copy_((1.0 - a) * raw + a * projected)

    # -- blending / diagnostics -----------------------------------------
    def set_alpha(self, alpha: float) -> float:
        """Set the blend factor in ``[0, 1]`` and re-project all targets."""
        self.alpha = float(min(max(float(alpha), 0.0), 1.0))
        self._write_blend()
        return self.alpha

    @torch.no_grad()
    def measure_commutation_error(self, module: Optional[nn.Module] = None) -> float:
        """Relative ``||W G - G W||_F / ||W||_F`` of the current weights."""
        records = list(self._records)
        if module is not None:
            records = [r for r in records if r["module"] is module]
        if not records:
            return 0.0
        numerator = 0.0
        denominator = 0.0
        for rec in records:
            params = dict(rec["module"].named_parameters())
            param = params.get(rec["name"])
            if param is None:
                continue
            weight = param.detach().double().cpu().numpy()
            generator = np.asarray(rec["generator"], dtype=np.float64)
            commutator = weight @ generator - generator @ weight
            numerator += float(np.sum(commutator * commutator))
            denominator += float(np.sum(weight * weight))
        if denominator <= 0.0:
            return 0.0
        return float(math.sqrt(numerator) / (math.sqrt(denominator) + 1e-12))

    def extra_repr(self) -> str:
        return f"alpha={self.alpha}, threshold={self.threshold}"


# ===========================================================================
# 1. MoLieGroupGate — mixture of geometric experts
# ===========================================================================

class MoLieGroupGate(nn.Module):
    """Per-position mixture of rotation / translation / scale experts.

    The three experts are the three geometric actions of the similarity group
    (``SO(2)`` channel-pair rotation, translation via a depthwise shift,
    uniform scale); a 1x1 conv predicts softmax gates for every spatial
    position and the fused output has the same shape as the input.
    """

    EXPERT_NAMES: Tuple[str, str, str] = ("rotation", "translation", "scale")

    def __init__(self, channels: int, num_experts: int = 3) -> None:
        super().__init__()
        if int(num_experts) != 3:
            raise ValueError("MoLieGroupGate implements exactly 3 geometric experts")
        self.channels = int(channels)
        self.num_experts = 3
        self.trans_conv = nn.Conv2d(
            self.channels, self.channels, 3, padding=1, groups=self.channels
        )
        self.scale_conv = nn.Conv2d(self.channels, self.channels, 1)
        self.gate_conv = nn.Conv2d(self.channels, self.num_experts, 1)
        nn.init.zeros_(self.trans_conv.weight)
        nn.init.zeros_(self.trans_conv.bias)
        nn.init.zeros_(self.scale_conv.weight)
        nn.init.zeros_(self.scale_conv.bias)

    def _rotate_channels(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if c < 2:
            return x
        even = c - (c % 2)
        pairs = x[:, :even].reshape(b, even // 2, 2, h, w)
        first, second = pairs[:, :, 0], pairs[:, :, 1]
        rotated = torch.stack([-second, first], dim=2).reshape(b, even, h, w)
        if even == c:
            return rotated
        return torch.cat([rotated, x[:, even:]], dim=1)

    def gates(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax mixture gates ``(B, 3, H, W)`` summing to 1 per position."""
        return torch.softmax(self.gate_conv(x), dim=1)

    def forward(self, x: torch.Tensor, return_gates: bool = False):
        if x.dim() != 4:
            raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
        rotation = self._rotate_channels(x)
        translation = x + self.trans_conv(x)
        scale = x * (1.0 + self.scale_conv(x))
        experts = torch.stack([rotation, translation, scale], dim=1)
        gate = self.gates(x).unsqueeze(2)  # (B, 3, 1, H, W)
        out = (experts * gate).sum(dim=1)
        if return_gates:
            return out, gate.squeeze(2)
        return out


# ===========================================================================
# 1. LieGroupoidConv2d — arrow-defined partial message passing
# ===========================================================================

class LieGroupoidConv2d(nn.Module):
    """Groupoid-equivariant convolution over a finite object set.

    ``forward(x, groupoid, arrow_index_pairs=None)`` with ``x`` shaped
    ``(..., N, C)`` (``N`` groupoid objects, the last ``vec_dim`` channels are
    a geometric vector field) aggregates messages **only along admissible
    arrows** of :class:`real_geometry.LieGroupoid`:

    * local (pointwise) path: ``vec_scale * x_v`` + a linear map on the scalar
      channels (so all-zero admissibility gives a pure pointwise transform and
      zero cross-object leakage),
    * message path: ``msg_vec_scale * adm * R_g x_v[src]`` for the vector part
      and ``scalar_msg(x_s[src])`` for the scalar part, where ``R_g`` is the
      arrow rotation.  Rotating the feature field and the arrow frames by a
      global ``Q`` rotates the output vector part by ``Q`` exactly.
    """

    def __init__(
        self,
        channels: int,
        vec_dim: int = 3,
        bias: bool = False,
    ) -> None:
        super().__init__()
        channels = int(channels)
        vec_dim = int(max(0, min(vec_dim, channels)))
        self.channels = channels
        self.vec_dim = vec_dim
        scalar_dim = channels - vec_dim
        self.vec_scale = nn.Parameter(torch.ones(()))
        self.msg_vec_scale = nn.Parameter(torch.ones(()))
        self.vec_bias = nn.Parameter(torch.zeros(vec_dim)) if bias else None
        if scalar_dim > 0:
            self.scalar_local: Optional[nn.Linear] = nn.Linear(
                scalar_dim, scalar_dim, bias=bias
            )
            self.scalar_msg: Optional[nn.Linear] = nn.Linear(
                scalar_dim, scalar_dim, bias=False
            )
        else:
            self.scalar_local = None
            self.scalar_msg = None

    @staticmethod
    def _selected_arrows(
        groupoid: rg.LieGroupoid,
        arrow_index_pairs: Optional[Iterable],
        arrow_weights: Optional[Iterable],
    ) -> Tuple[List[int], List[int], List[np.ndarray], List[float]]:
        wanted = None
        if arrow_index_pairs is not None:
            wanted = set()
            for pair in arrow_index_pairs:
                if len(pair) < 2:
                    raise ValueError("arrow_index_pairs entries must be (src, dst)")
                wanted.add((int(pair[0]), int(pair[1])))
        weights: Optional[List[float]] = None
        if arrow_weights is not None:
            weights = [float(w) for w in arrow_weights]

        srcs: List[int] = []
        dsts: List[int] = []
        rotations: List[np.ndarray] = []
        admittances: List[float] = []
        for arrow in groupoid.arrows:
            if wanted is not None and (arrow.src, arrow.dst) not in wanted:
                continue
            g = np.asarray(arrow.g, dtype=np.float64)
            weight = float(arrow.admissibility)
            weight *= float(groupoid.objects[arrow.src].weight)
            weight *= float(groupoid.objects[arrow.dst].weight)
            if weights is not None:
                index = len(admittances)
                weight *= weights[index] if index < len(weights) else 1.0
            if weight <= 0.0:
                continue
            srcs.append(int(arrow.src))
            dsts.append(int(arrow.dst))
            rotations.append(g[:3, :3])
            admittances.append(weight)
        return srcs, dsts, rotations, admittances

    def forward(
        self,
        x: torch.Tensor,
        groupoid: rg.LieGroupoid,
        arrow_index_pairs: Optional[Iterable] = None,
        arrow_weights: Optional[Iterable] = None,
    ) -> torch.Tensor:
        if x.dim() < 2:
            raise ValueError(f"expected (..., N, C), got {tuple(x.shape)}")
        n_objects = x.shape[-2]
        if n_objects != len(groupoid.objects):
            raise ValueError(
                f"x has {n_objects} objects but the groupoid has "
                f"{len(groupoid.objects)}"
            )
        vector = x[..., : self.vec_dim]
        out = torch.empty_like(x)
        out[..., : self.vec_dim] = self.vec_scale * vector
        if self.vec_bias is not None:
            out[..., : self.vec_dim] = out[..., : self.vec_dim] + self.vec_bias
        if self.scalar_local is not None:
            out[..., self.vec_dim :] = self.scalar_local(x[..., self.vec_dim :])

        srcs, dsts, rotations, weights = self._selected_arrows(
            groupoid, arrow_index_pairs, arrow_weights
        )
        if srcs and self.vec_dim > 0:
            src_index = torch.as_tensor(srcs, dtype=torch.long, device=x.device)
            dst_index = torch.as_tensor(dsts, dtype=torch.long, device=x.device)
            rot = torch.as_tensor(
                np.stack(rotations), dtype=x.dtype, device=x.device
            )  # (A, 3, 3)
            adm = torch.as_tensor(weights, dtype=x.dtype, device=x.device)
            view_shape = [1] * (x.dim() - 2) + [len(srcs), 1]
            src_vec = vector[..., src_index, :]  # (..., A, 3)
            transported = torch.einsum("aij,...aj->...ai", rot, src_vec)
            transported = transported * adm.view(view_shape)
            msg_vec = torch.zeros_like(vector)
            msg_vec.index_add_(-2, dst_index, transported)
            out[..., : self.vec_dim] = out[..., : self.vec_dim] + (
                self.msg_vec_scale * msg_vec
            )
        if srcs and self.scalar_local is not None:
            src_index = torch.as_tensor(srcs, dtype=torch.long, device=x.device)
            dst_index = torch.as_tensor(dsts, dtype=torch.long, device=x.device)
            adm = torch.as_tensor(weights, dtype=x.dtype, device=x.device)
            view_shape = [1] * (x.dim() - 2) + [len(srcs), 1]
            src_scalar = x[..., src_index, self.vec_dim :]
            msg_scalar = torch.zeros_like(x[..., self.vec_dim :])
            msg_scalar.index_add_(
                -2, dst_index, src_scalar * adm.view(view_shape)
            )
            out[..., self.vec_dim :] = out[..., self.vec_dim :] + self.scalar_msg(
                msg_scalar
            )
        return out


# ===========================================================================
# 3. Flow-equivariant recurrent / temporal nets
# ===========================================================================

class FlowEquivariantRNN(nn.Module):
    """Flow-equivariant recurrence on one-parameter subgroups.

    At every step the network predicts a twist ``xi_t`` in the **local (body)
    frame** from the features only and propagates
    ``T_{t+1} = T_t * exp(xi_t * dt)``.  Because the flow is left-invariant, a
    global transform ``g`` of the initial pose transforms the whole predicted
    trajectory by ``g`` exactly (to ``1e-5`` in float32); repeated steps of
    ``dt`` compose to a single step of ``N * dt`` (velocity generalisation).
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        twist_dim: int = 6,
        dt: float = 1.0 / 30.0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.twist_dim = int(twist_dim)
        self.dt = float(dt)
        self.feature_proj = nn.Linear(self.feature_dim, self.hidden_dim)
        self.cell = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.twist_head = nn.Linear(self.hidden_dim, self.twist_dim)
        nn.init.normal_(self.twist_head.weight, std=0.01)
        nn.init.zeros_(self.twist_head.bias)
        self.last_twists: Optional[torch.Tensor] = None
        self.last_hidden: Optional[torch.Tensor] = None

    def forward(
        self,
        T0: torch.Tensor,
        features: torch.Tensor,
        dt: Optional[float] = None,
        h0: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = self.dt if dt is None else float(dt)
        if T0.dim() != 3 or T0.shape[-2:] != (4, 4):
            raise ValueError(f"expected T0 (B, 4, 4), got {tuple(T0.shape)}")
        if features.dim() == 2:
            features = features.unsqueeze(1)
        if features.dim() != 3:
            raise ValueError(
                f"expected features (B, N, F) or (B, F), got {tuple(features.shape)}"
            )
        batch = features.shape[0]
        if batch != T0.shape[0]:
            raise ValueError("batch mismatch between T0 and features")
        hidden = (
            torch.zeros(
                batch,
                self.hidden_dim,
                dtype=features.dtype,
                device=features.device,
            )
            if h0 is None
            else h0
        )
        poses: List[torch.Tensor] = []
        twists: List[torch.Tensor] = []
        pose = T0
        for step in range(features.shape[1]):
            hidden = self.cell(self.feature_proj(features[:, step]), hidden)
            twist = self.twist_head(hidden)  # local / body-frame twist
            pose = rg.flow_propagate(pose, twist, dt)
            poses.append(pose)
            twists.append(twist)
        self.last_twists = torch.stack(twists, dim=1)
        self.last_hidden = hidden
        return torch.stack(poses, dim=1)


class MotionEquivariantConvLSTM(nn.Module):
    """Gauge-symmetric convolutional LSTM predicting a local twist field.

    The first ``vec_dim`` input channels are a geometric vector field, the rest
    are gauge-invariant scalars.  All gates are built from invariant quantities
    (scalars and vector norms); the vector cell state is only ever combined
    with *scalar* coefficients, so a global rotation ``Q`` of the input vector
    channels rotates the predicted twist field ``[rho, phi]`` by ``Q``
    component-wise.  A norm-bounded cell update keeps constant-motion inputs
    numerically stable.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 16,
        vec_dim: int = 3,
        kernel_size: int = 3,
        dt: float = 1.0 / 30.0,
    ) -> None:
        super().__init__()
        in_channels = int(in_channels)
        vec_dim = int(max(0, min(int(vec_dim), in_channels)))
        self.in_channels = in_channels
        self.vec_dim = vec_dim
        self.scalar_dim = in_channels - vec_dim
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2
        self.dt = float(dt)

        gate_in = self.scalar_dim + (1 if vec_dim > 0 else 0)
        gate_state = self.hidden_channels + (1 if vec_dim > 0 else 0)
        self.gate_x = nn.Conv2d(
            gate_in, 3 * self.hidden_channels, self.kernel_size, padding=self.padding
        )
        self.gate_h = nn.Conv2d(
            gate_state,
            3 * self.hidden_channels,
            self.kernel_size,
            padding=self.padding,
        )
        self.cand_x = (
            nn.Conv2d(
                self.scalar_dim,
                self.hidden_channels,
                self.kernel_size,
                padding=self.padding,
            )
            if self.scalar_dim > 0
            else None
        )
        self.cand_h = nn.Conv2d(
            self.hidden_channels,
            self.hidden_channels,
            self.kernel_size,
            padding=self.padding,
        )
        if vec_dim > 0:
            self.vec_x_kernel = nn.Parameter(
                torch.randn(1, 1, self.kernel_size, self.kernel_size) * 0.1
            )
            self.vec_h_kernel = nn.Parameter(
                torch.randn(1, 1, self.kernel_size, self.kernel_size) * 0.1
            )
            twist_in = self.hidden_channels + 1
            self.twist_rho = nn.Conv2d(twist_in, 1, 1)
            self.twist_phi = nn.Conv2d(twist_in, 1, 1)
            nn.init.normal_(self.twist_rho.weight, std=0.02)
            nn.init.zeros_(self.twist_rho.bias)
            nn.init.normal_(self.twist_phi.weight, std=0.02)
            nn.init.zeros_(self.twist_phi.bias)
        else:
            self.vec_x_kernel = None
            self.vec_h_kernel = None
            self.twist_rho = None
            self.twist_phi = None
        self.last_state = None

    def _vec_conv(self, field: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        channels = field.shape[1]
        weight = kernel.expand(channels, 1, kernel.shape[-2], kernel.shape[-1])
        return F.conv2d(field, weight, padding=self.padding, groups=channels)

    @staticmethod
    def _vector_norm(field: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.sum(field * field, dim=1, keepdim=True) + 1e-8)

    def forward(
        self,
        x_seq: torch.Tensor,
        h0: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        c0: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_state: bool = False,
    ):
        if x_seq.dim() != 5:
            raise ValueError(f"expected (B, T, C, H, W), got {tuple(x_seq.shape)}")
        if x_seq.shape[2] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels, got {x_seq.shape[2]}"
            )
        batch, steps, _, height, width = x_seq.shape
        device, dtype = x_seq.device, x_seq.dtype
        scalar_state = torch.zeros(
            batch, self.hidden_channels, height, width, device=device, dtype=dtype
        )
        scalar_cell = torch.zeros_like(scalar_state)
        vector_state = torch.zeros(
            batch, self.vec_dim, height, width, device=device, dtype=dtype
        )
        vector_cell = torch.zeros_like(vector_state)
        if h0 is not None:
            scalar_state, vector_state = h0
        if c0 is not None:
            scalar_cell, vector_cell = c0

        twists: List[torch.Tensor] = []
        for step in range(steps):
            frame = x_seq[:, step]
            frame_vec = frame[:, : self.vec_dim]
            frame_scalar = frame[:, self.vec_dim :]
            gate_parts = [frame_scalar]
            if self.vec_dim > 0:
                gate_parts.append(self._vector_norm(frame_vec))
                state_parts = [
                    scalar_state,
                    self._vector_norm(vector_state),
                ]
            else:
                state_parts = [scalar_state]
            gates = torch.sigmoid(
                self.gate_x(torch.cat(gate_parts, dim=1))
                + self.gate_h(torch.cat(state_parts, dim=1))
            )
            input_gate, forget_gate, output_gate = gates.chunk(3, dim=1)
            candidate = self.cand_h(scalar_state)
            if self.cand_x is not None:
                candidate = candidate + self.cand_x(frame_scalar)
            scalar_cell = forget_gate * scalar_cell + input_gate * torch.tanh(
                candidate
            )
            scalar_state = output_gate * torch.tanh(scalar_cell)

            if self.vec_dim > 0:
                candidate_vec = self._vec_conv(
                    frame_vec, self.vec_x_kernel
                ) + self._vec_conv(vector_state, self.vec_h_kernel)
                input_gate_v = input_gate.mean(dim=1, keepdim=True)
                forget_gate_v = forget_gate.mean(dim=1, keepdim=True)
                output_gate_v = output_gate.mean(dim=1, keepdim=True)
                vector_cell = (
                    forget_gate_v * vector_cell
                    + input_gate_v * candidate_vec
                )
                norm = torch.sqrt(
                    torch.sum(vector_cell * vector_cell, dim=1, keepdim=True) + 1e-6
                )
                vector_state = output_gate_v * vector_cell / (1.0 + norm)

            if self.vec_dim > 0:
                twist_features = torch.cat(
                    [scalar_state, self._vector_norm(vector_state)], dim=1
                )
                rho = self.twist_rho(twist_features) * vector_state
                phi = self.twist_phi(twist_features) * vector_state
                twists.append(torch.cat([rho, phi], dim=1))
            else:
                twists.append(
                    torch.zeros(
                        batch, 6, height, width, device=device, dtype=dtype
                    )
                )

        self.last_state = (scalar_state, vector_state, scalar_cell, vector_cell)
        out = torch.stack(twists, dim=1)
        if return_state:
            return out, self.last_state
        return out


class SteerableNeuralODE(nn.Module):
    """Equivariant RK4 integration on ``(pose, features)``.

    The vector field depends on the features only, so every RK4 stage applied to
    the pose is a body-frame flow step ``T <- T * exp(V)``: a global transform
    ``g`` of the initial pose transforms the entire trajectory by ``g``
    exactly, and zero integration time returns the initial state unchanged.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        twist_dim: int = 6,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.twist_dim = int(twist_dim)
        self.feature_drift = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.feature_dim),
        )
        self.twist_field = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.twist_dim),
        )
        for branch in (self.feature_drift, self.twist_field):
            nn.init.normal_(branch[-1].weight, std=0.01)
            nn.init.zeros_(branch[-1].bias)

    def integrate(
        self,
        T0: torch.Tensor,
        features: torch.Tensor,
        t0: float = 0.0,
        t1: float = 1.0,
        steps: int = 8,
    ) -> torch.Tensor:
        if T0.dim() != 3 or T0.shape[-2:] != (4, 4):
            raise ValueError(f"expected T0 (B, 4, 4), got {tuple(T0.shape)}")
        if features.dim() != 2 or features.shape[0] != T0.shape[0]:
            raise ValueError("features must be (B, F) matching T0")
        steps = int(steps)
        if steps <= 0 or abs(float(t1) - float(t0)) < 1e-12:
            return T0.unsqueeze(1)
        dt = (float(t1) - float(t0)) / float(steps)
        pose = T0
        feat = features
        trajectory: List[torch.Tensor] = [T0.unsqueeze(1)]
        for _ in range(steps):
            drift1 = self.feature_drift(feat)
            k1 = self.twist_field(feat)
            feat2 = feat + 0.5 * dt * drift1
            drift2 = self.feature_drift(feat2)
            k2 = self.twist_field(feat2)
            feat3 = feat + 0.5 * dt * drift2
            drift3 = self.feature_drift(feat3)
            k3 = self.twist_field(feat3)
            feat4 = feat + dt * drift3
            drift4 = self.feature_drift(feat4)
            k4 = self.twist_field(feat4)
            increment = dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            pose = rg.flow_propagate(pose, increment, 1.0)
            feat = feat + dt * (drift1 + 2.0 * drift2 + 2.0 * drift3 + drift4) / 6.0
            trajectory.append(pose.unsqueeze(1))
        return torch.cat(trajectory, dim=1)

    def forward(
        self,
        T0: torch.Tensor,
        features: torch.Tensor,
        t0: float = 0.0,
        t1: float = 1.0,
        steps: int = 8,
    ) -> torch.Tensor:
        return self.integrate(T0, features, t0=t0, t1=t1, steps=steps)
