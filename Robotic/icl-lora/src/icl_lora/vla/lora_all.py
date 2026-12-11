"""LoRA over **all** linear layers, with pluggable initialisation strategies.

The Phase-1 translator only touches a final linear action head.  For a real VLA
the useful object is a rank-``r`` update on every ``nn.Linear`` of the action
expert, so this module implements a generic injector::

    wrappers = inject_lora(model.action_expert, rank=8, target="action_expert")

and the wrapped layer computes::

    y = W0 x + (B A) x * (alpha / r)

where ``W0`` is frozen and ``A (r, d_in)`` / ``B (d_out, r)`` are the only
trainable parameters.  Supported initialisations:

``zero``      ``B = 0`` (standard LoRA), ``A`` small Gaussian.
``gaussian``  ``A`` and ``B`` Gaussian with a controllable scale
              (``||B A||_F = gaussian_scale`` up to the layer's weight scale).
``analytic``  leave the factors at zero and set them later from a dense delta
              via :meth:`LoRALinear.set_delta` (exact SVD factorisation).
``keep``      re-draw random factors without touching an existing delta (used
              when re-scaling a Gaussian initialisation during tuning).

Everything is model-agnostic: :func:`inject_lora` takes any ``nn.Module`` and
replaces the targeted ``nn.Linear`` children in place, returning the wrappers
keyed by their dotted module names.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..lora import factorize_delta

INIT_STRATEGIES = ("zero", "gaussian", "analytic", "keep")


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus trainable low-rank factors ``B A``.

    Attributes:
        base: the original (frozen) linear layer.
        lora_A: down-projection ``(rank, in_features)``.
        lora_B: up-projection ``(out_features, rank)``.
        scaling: multiplier applied to ``B A`` (``alpha / rank`` when ``alpha``
            is given, otherwise ``1``).
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        *,
        alpha: float | None = None,
        dropout: float = 0.0,
        init: str = "zero",
        gaussian_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        if not isinstance(base, nn.Linear):
            raise TypeError(f"base must be nn.Linear, got {type(base).__name__}")
        self.base = base
        self._base_requires_grad = bool(base.weight.requires_grad)
        self.base.requires_grad_(False)
        self.rank = int(rank)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.scaling = float(alpha) / self.rank if alpha is not None else 1.0
        self.dropout_p = float(dropout)
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, self.rank))
        self.reset_parameters(init, gaussian_scale=gaussian_scale, generator=generator)
        self.merged = False

    # -- initialisation ----------------------------------------------------
    def reset_parameters(
        self,
        init: str,
        *,
        gaussian_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> None:
        """(Re-)initialise the factors according to ``init``."""
        if init not in INIT_STRATEGIES:
            raise ValueError(f"unknown init {init!r}; choose from {INIT_STRATEGIES}")
        with torch.no_grad():
            self.lora_A.normal_(mean=0.0, std=1.0 / max(1, self.in_features) ** 0.5, generator=generator)
            if init in ("zero", "analytic", "keep"):
                self.lora_B.zero_()
                return
            # Gaussian: draw B, then rescale so ||B A||_F equals the requested
            # fraction of the frozen weight's Frobenius norm.  This gives the
            # scale grid a well-defined meaning independent of layer size.
            self.lora_B.normal_(mean=0.0, std=1.0, generator=generator)
            delta = self.scaling * (self.lora_B @ self.lora_A)
            weight_norm = torch.linalg.matrix_norm(self.base.weight.detach(), ord="fro").clamp_min(1e-8)
            delta_norm = torch.linalg.matrix_norm(delta, ord="fro").clamp_min(1e-8)
            self.lora_B.mul_(float(gaussian_scale) * float(weight_norm) / float(delta_norm))

    # -- geometry ----------------------------------------------------------
    def delta(self) -> torch.Tensor:
        """Dense weight delta ``(out, in)`` including the LoRA scaling."""
        return (self.lora_B @ self.lora_A) * self.scaling

    def delta_norm(self) -> float:
        return float(torch.linalg.matrix_norm(self.delta(), ord="fro").detach())

    def set_delta(self, delta: torch.Tensor) -> float:
        """Set the factors so that ``B A * scaling == delta`` exactly (up to rank).

        The factorisation is the balanced SVD of ``delta / scaling``; if
        ``delta`` has rank larger than ``self.rank`` the best rank-``r``
        approximation is used (the analytic solver already projects to rank r,
        so this is exact in practice).  Returns the relative factorisation
        error ``||B A * scaling - delta||_F / ||delta||_F``.
        """
        if tuple(delta.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"delta shape {tuple(delta.shape)} != {(self.out_features, self.in_features)}"
            )
        with torch.no_grad():
            target = (delta.detach().to(torch.float32) / self.scaling)
            factors = factorize_delta(target, rank=self.rank)
            r_eff = min(factors.rank, self.rank)
            self.lora_A.zero_()
            self.lora_B.zero_()
            if r_eff > 0:
                self.lora_A[:r_eff].copy_(factors.A[:r_eff].to(self.lora_A.dtype))
                self.lora_B[:, :r_eff].copy_(factors.B[:, :r_eff].to(self.lora_B.dtype))
            reconstructed = (factors.B @ factors.A) * self.scaling
            denom = float(torch.linalg.matrix_norm(delta.detach(), ord="fro").clamp_min(1e-12))
            return float(torch.linalg.matrix_norm(reconstructed - delta.detach(), ord="fro")) / denom

    # -- merging -----------------------------------------------------------
    @torch.no_grad()
    def merge(self) -> None:
        """Fold the low-rank delta into the frozen weight (idempotent)."""
        if self.merged:
            return
        self.base.weight.add_(self.delta().to(self.base.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Undo :meth:`merge` (idempotent)."""
        if not self.merged:
            return
        self.base.weight.sub_(self.delta().to(self.base.weight.dtype))
        self.merged = False

    # -- forward -----------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        update = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        if self.dropout_p > 0.0 and self.training:
            update = F.dropout(update, p=self.dropout_p)
        return out + update * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, scaling={self.scaling:.3g}, merged={self.merged}"
        )


# ---------------------------------------------------------------------------
# Injection / removal
# ---------------------------------------------------------------------------


def _resolve(root: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parent = root
    parts = dotted.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _target_names(module: nn.Module, target: str, names: Sequence[str] | None) -> list[str]:
    all_names = [name for name, child in module.named_modules() if isinstance(child, nn.Linear)]
    if target == "all_linear":
        return all_names
    if target == "action_expert":
        selected = [name for name in all_names if name.startswith("action_expert.")]
        return selected or all_names
    if target == "names":
        if names is None:
            raise ValueError('target="names" requires explicit names=...')
        flat: list[str] = []
        for name in names:
            if name not in all_names:
                # Allow callers to pass names relative to the model root even if
                # the injector root is the action expert: match the suffix.
                matches = [candidate for candidate in all_names if candidate.endswith(name)]
                if len(matches) != 1:
                    raise KeyError(f"cannot resolve linear module name {name!r}")
                flat.append(matches[0])
            else:
                flat.append(name)
        return flat
    raise ValueError(f"unknown target {target!r}; choose all_linear/action_expert/names")


def inject_lora(
    module: nn.Module,
    rank: int,
    target: str = "all_linear",
    *,
    names: Sequence[str] | None = None,
    alpha: float | None = None,
    init: str = "zero",
    gaussian_scale: float = 1.0,
    dropout: float = 0.0,
    seed: int = 0,
) -> dict[str, LoRALinear]:
    """Replace every targeted ``nn.Linear`` with a :class:`LoRALinear` wrapper.

    Args:
        module: root module to modify in place.
        rank: LoRA rank.
        target: ``"all_linear"`` (every linear under ``module``),
            ``"action_expert"`` (linears whose name starts with
            ``action_expert.``, falling back to all linears) or ``"names"``
            with an explicit list.
        names: explicit dotted names when ``target="names"``.
        alpha: LoRA alpha; the delta is scaled by ``alpha / rank``.  ``None``
            means a scaling of 1.
        init: one of :data:`INIT_STRATEGIES`.
        gaussian_scale: relative Frobenius norm for the Gaussian init.
        dropout: dropout applied to the low-rank update during training.
        seed: seed for the deterministic Gaussian draw.

    Returns:
        Mapping from dotted module name to the injected wrapper.
    """
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    selected = _target_names(module, target, names)
    if not selected:
        raise ValueError("no nn.Linear modules matched the LoRA target")
    wrappers: dict[str, LoRALinear] = {}
    for dotted in selected:
        parent, attr = _resolve(module, dotted)
        base = getattr(parent, attr)
        wrapper = LoRALinear(
            base,
            rank,
            alpha=alpha,
            dropout=dropout,
            init=init,
            gaussian_scale=gaussian_scale,
            generator=generator,
        )
        setattr(parent, attr, wrapper)
        wrappers[dotted] = wrapper
    return wrappers


def lora_wrappers(module: nn.Module) -> dict[str, LoRALinear]:
    """All :class:`LoRALinear` wrappers under ``module``, keyed by dotted name."""
    return {
        name: child
        for name, child in module.named_modules()
        if isinstance(child, LoRALinear)
    }


def remove_lora(module: nn.Module) -> None:
    """Restore the original ``nn.Linear`` modules (unmerging if necessary)."""

    def _recurse(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            dotted = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                child.unmerge()
                child.base.requires_grad_(child._base_requires_grad)
                setattr(parent, name, child.base)
            else:
                _recurse(child, dotted)

    _recurse(module)


def merge_lora(module: nn.Module) -> None:
    """Merge every wrapper's delta into its base weight."""
    for wrapper in lora_wrappers(module).values():
        wrapper.merge()


def unmerge_lora(module: nn.Module) -> None:
    """Undo every merge."""
    for wrapper in lora_wrappers(module).values():
        wrapper.unmerge()


def merged(module: nn.Module) -> bool:
    """True if every wrapper is merged."""
    wrappers = lora_wrappers(module)
    return bool(wrappers) and all(w.merged for w in wrappers.values())


# ---------------------------------------------------------------------------
# Counting and delta manipulation
# ---------------------------------------------------------------------------


def lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    """Trainable LoRA factor parameters of every wrapper under ``module``."""
    params: list[nn.Parameter] = []
    for wrapper in lora_wrappers(module).values():
        params.extend([wrapper.lora_A, wrapper.lora_B])
    return params


def count_lora_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in lora_parameters(module))


def count_total_parameters(module: nn.Module) -> int:
    """All parameters of the module tree, including frozen bases and adapters."""
    return sum(p.numel() for p in module.parameters())


def lora_fraction(module: nn.Module) -> tuple[int, int, float]:
    """Return ``(lora_params, total_params, fraction)`` for the module tree."""
    lora = count_lora_parameters(module)
    total = count_total_parameters(module)
    return lora, total, (float(lora) / total if total else 0.0)


def set_lora_deltas(module: nn.Module, deltas: dict[str, torch.Tensor]) -> dict[str, float]:
    """Apply dense deltas to the named wrappers, returning per-layer factor errors."""
    wrappers = lora_wrappers(module)
    errors: dict[str, float] = {}
    for name, delta in deltas.items():
        if name not in wrappers:
            raise KeyError(f"no LoRA wrapper named {name!r}")
        errors[name] = wrappers[name].set_delta(delta)
    return errors


def zero_lora(module: nn.Module) -> None:
    """Set all LoRA deltas to exactly zero (training can then start from zero)."""
    with torch.no_grad():
        for wrapper in lora_wrappers(module).values():
            wrapper.lora_B.zero_()


def initial_delta_norms(module: nn.Module) -> dict[str, float]:
    """Per-layer and total Frobenius norm of the initial delta."""
    per_layer = {name: w.delta_norm() for name, w in lora_wrappers(module).items()}
    total = float(sum(value**2 for value in per_layer.values()) ** 0.5)
    per_layer["__total__"] = total
    return per_layer


def describe_lora(module: nn.Module) -> dict[str, Any]:
    """Compact, JSON-friendly description of the injected adapters."""
    lora, total, fraction = lora_fraction(module)
    wrappers = lora_wrappers(module)
    return {
        "n_wrappers": len(wrappers),
        "n_lora_parameters": lora,
        "n_total_parameters": total,
        "fraction": fraction,
        "rank": sorted({w.rank for w in wrappers.values()}),
        "layers": {
            name: {
                "in_features": w.in_features,
                "out_features": w.out_features,
                "rank": w.rank,
                "delta_norm": w.delta_norm(),
            }
            for name, w in wrappers.items()
        },
    }
