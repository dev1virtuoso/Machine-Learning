"""Dense, explicit delta adapters for the last linear layer of a VLA action head.

What the adapter claims
-----------------------
FABLE adapts **one linear layer** -- the final linear readout of the action head --
as a dense additive update::

    W_eff = W_base + D,        D in R^{m x d},   rank(D) <= rank_cap

The adapter object exposes ``D`` itself (not a factorisation ``B A``) because the
forgetting certificate is an identity on ``D`` and on the frozen input features
``h`` of that layer.  A real HC/FABLE deployment therefore needs exactly three
things from a policy: an explicit dense delta per adapted layer, the features the
head consumed (``capture_features``), and an immutable :class:`AdapterVersion`
snapshot (``export_adapter``).  This module provides them for any backbone.

Where a backbone already carries a *factorised* LoRA, we deliberately replace the
target module with :class:`DenseDeltaLinear` (or, when the existing adapter is
already rank-capped in weight space, alias its dense ``delta`` parameter).  The
reachable function set is identical -- both are rank-``r`` additive updates to the
same weight -- but only the dense form lets the gate reason about the exact applied
change before it is committed.  That is a design choice, not a numerical claim.

Tensor layout (fixed for the whole subpackage)
----------------------------------------------
* ``base.weight``: ``(m, d)``, ``m = chunk_size * action_dim`` (flattened actions,
  chunk-major), ``d = feature_dim`` (4096 on a 3B VLA).  ``nn.Linear`` semantics.
* ``delta``: ``(m, d)`` float32, the *only* trainable tensor of the adapter.
* head input ``h``: ``(n, d)`` float32 -- the tensor the head actually consumed.
* flattened targets ``y``: ``(n, m)`` with ``y.reshape(n, chunk_size, action_dim)``
  being the chunk in chunk-major order (see :func:`flatten_action_targets`).
* :class:`~fable.deploy.api.AdapterVersion.state`: ``{layer_name: D}`` dense
  ``(m, d)`` float32 numpy arrays; ``W_eff = W_base + D``.

What is *not* claimed
---------------------
* No real 3B checkpoint was run in this module: :mod:`fable.deploy.policy.hf`,
  :mod:`openvla` and :mod:`lerobot` are adapters over *injected* backbones.
* Latency numbers for :class:`~fable.deploy.policy.toy.ToyVLAPolicy` are not VLA
  latency; the toy policy exists so that the control/runtime plumbing can be
  measured on any CPU.
* The rank truncation here is an Eckart-Young projection of ``D``; it is not a
  certificate and does not by itself bound forgetting.

The protocols (``VLAPolicy``, ``ActionSpace``, ...) live in
:mod:`fable.deploy.api`; this module only implements them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from fnmatch import fnmatch
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..api import (
    AdapterConflict,
    AdapterVersion,
    ControlMode,
    RobotCommand,
    RobotState,
    adapter_fingerprint,
)
from ...models.lora import truncate_rank_torch

__all__ = [
    "DenseDeltaLinear",
    "as_dense_delta",
    "as_adapter_container",
    "AdapterContainer",
    "AdapterTrainer",
    "TrainStepResult",
    "EEFDeltaActionSpace",
    "JointPositionActionSpace",
    "make_action_space",
    "find_action_head",
    "replace_module",
    "module_path_of",
    "flatten_action_targets",
    "unflatten_action_targets",
    "DEFAULT_ACTION_HEAD_PATTERNS",
]


# Head-name globs used by the generic policies.  Order does not matter: the finder
# returns the last matching submodule in registration order.
DEFAULT_ACTION_HEAD_PATTERNS: tuple[str, ...] = (
    "action_out_proj",
    "*action_out_proj",
    "action_head",
    "*action_head",
    "*action_head*.proj",
    "lm_head",
)


# --------------------------------------------------------------------------------------
# Dense delta layer
# --------------------------------------------------------------------------------------
class DenseDeltaLinear(nn.Module):
    """Frozen :class:`torch.nn.Linear` plus a trainable dense delta ``D``.

    ``forward(x) == F.linear(x, base.weight + delta, base.bias)`` exactly, so with
    ``delta == 0`` the module is bit-identical to the frozen base layer and any
    checkpoint can be loaded through it unchanged.

    ``delta`` may be passed in as an existing :class:`nn.Parameter` (shared by
    reference) so that the layer can *alias* an adapter that already lives inside a
    backbone (e.g. :class:`fable.models.lora.ProjectedLoRA`, whose ``delta`` is
    already a dense parameter).  Aliasing is how :meth:`as_dense_delta` bridges the
    research model without forking it.
    """

    def __init__(
        self,
        base: nn.Linear,
        name: str = "adapter",
        *,
        delta: nn.Parameter | None = None,
        rank_cap: int | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"DenseDeltaLinear needs an nn.Linear base, got {type(base).__name__}")
        if base.weight.ndim != 2:
            raise ValueError(f"base.weight must be 2-D, got {tuple(base.weight.shape)}")
        self.name = str(name)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        shape = tuple(base.weight.shape)
        if delta is None:
            self.delta = nn.Parameter(torch.zeros(shape, dtype=base.weight.dtype, device=base.weight.device))
        else:
            if not isinstance(delta, nn.Parameter):
                raise TypeError("delta must be an nn.Parameter (share it by reference, do not copy)")
            if tuple(delta.shape) != shape:
                raise ValueError(f"delta shape {tuple(delta.shape)} != base.weight shape {shape}")
            self.delta = delta
        self.out_features = int(shape[0])
        self.in_features = int(shape[1])
        self.rank_cap = int(rank_cap) if rank_cap is not None else None

    # -- dense views ---------------------------------------------------------------------
    @property
    def effective_weight(self) -> torch.Tensor:
        return self.base.weight + self.delta

    def effective_numpy(self) -> np.ndarray:
        return self.effective_weight.detach().float().cpu().numpy().astype(np.float64)

    def delta_numpy(self) -> np.ndarray:
        return self.delta.detach().float().cpu().numpy().astype(np.float64)

    def base_numpy(self) -> np.ndarray:
        return self.base.weight.detach().float().cpu().numpy().astype(np.float64)

    def delta_rank(self) -> int:
        if float(self.delta.detach().abs().sum()) == 0.0:
            return 0
        s = torch.linalg.svdvals(self.delta.detach().float())
        return int((s > s[0] * 1e-5).sum())

    # -- forward -------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.base.weight + self.delta, self.base.bias)

    # -- mutation ------------------------------------------------------------------------
    @torch.no_grad()
    def set_delta(self, value: np.ndarray) -> "DenseDeltaLinear":
        arr = np.asarray(value, dtype=np.float32)
        if arr.shape != (self.out_features, self.in_features):
            raise ValueError(
                f"{self.name}: delta shape {arr.shape} != {(self.out_features, self.in_features)}"
            )
        self.delta.copy_(torch.from_numpy(np.ascontiguousarray(arr)).to(self.delta.device, self.delta.dtype))
        return self

    @torch.no_grad()
    def reset(self) -> "DenseDeltaLinear":
        self.delta.zero_()
        return self

    @torch.no_grad()
    def project(self, rank: int) -> int:
        """Eckart-Young truncate ``D`` to ``rank`` in place; returns the applied rank."""
        cap = int(rank if self.rank_cap is None else min(int(rank), self.rank_cap))
        if cap <= 0:
            self.delta.zero_()
            return 0
        self.delta.copy_(truncate_rank_torch(self.delta.detach(), cap))
        return cap

    # -- misc ----------------------------------------------------------------------------
    def n_parameters(self) -> int:
        return int(self.delta.numel())

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        cap = "" if self.rank_cap is None else f", rank_cap={self.rank_cap}"
        return f"in={self.in_features}, out={self.out_features}{cap}"


def as_dense_delta(module: Any, name: str | None = None, *, share: bool = True) -> DenseDeltaLinear:
    """Wrap a layer as :class:`DenseDeltaLinear`.

    Accepted inputs:

    * :class:`DenseDeltaLinear` -- returned unchanged;
    * ``nn.Linear`` -- wrapped with a fresh zero delta;
    * any module exposing ``.base`` (an ``nn.Linear``) and ``.delta`` (an
      :class:`nn.Parameter`) -- e.g. :class:`fable.models.lora.ProjectedLoRA`.
      With ``share=True`` (default) the *same* delta parameter is registered in the
      wrapper, so mutating either view mutates the live model.  That is the
      supported bridge from the research backbone to the deployment adapter.
    """
    if isinstance(module, DenseDeltaLinear):
        if name is not None and module.name != name:
            module.name = str(name)
        return module
    if isinstance(module, nn.Linear):
        return DenseDeltaLinear(module, name=name or "adapter")
    base = getattr(module, "base", None)
    delta = getattr(module, "delta", None)
    if isinstance(base, nn.Linear) and isinstance(delta, nn.Parameter):
        if share:
            return DenseDeltaLinear(base, name=name or getattr(module, "name", "adapter"), delta=delta)
        wrapper = DenseDeltaLinear(base, name=name or getattr(module, "name", "adapter"))
        wrapper.set_delta(delta.detach().float().cpu().numpy())
        return wrapper
    raise TypeError(
        "cannot view module as a dense delta layer: expected DenseDeltaLinear, "
        f"nn.Linear, or a module with .base (nn.Linear) + .delta (Parameter); got {type(module).__name__}"
    )


# --------------------------------------------------------------------------------------
# Adapter container (named collection + immutable export/load)
# --------------------------------------------------------------------------------------
class AdapterContainer:
    """Ordered ``name -> DenseDeltaLinear`` collection with snapshot semantics.

    The container is the unit the gate, the certificate and the telemetry see:
    ``export`` produces an immutable :class:`AdapterVersion` carrying dense float32
    deltas, ``load`` validates and installs one, and ``state_dict`` bridges to
    torch checkpointing.
    """

    def __init__(self, layers: Mapping[str, Any] | None = None, name: str = "adapter") -> None:
        self.name = str(name)
        self._layers: dict[str, DenseDeltaLinear] = {}
        for layer_name, layer in (layers or {}).items():
            self.add(layer_name, layer)

    # -- construction --------------------------------------------------------------------
    def add(self, layer_name: str, layer: Any) -> DenseDeltaLinear:
        if layer_name in self._layers:
            raise KeyError(f"adapter layer {layer_name!r} already registered")
        wrapped = as_dense_delta(layer, name=layer_name)
        self._layers[str(layer_name)] = wrapped
        return wrapped

    # -- mapping protocol ----------------------------------------------------------------
    def __getitem__(self, layer_name: str) -> DenseDeltaLinear:
        return self._layers[layer_name]

    def __contains__(self, layer_name: object) -> bool:
        return layer_name in self._layers

    def __iter__(self) -> Iterator[str]:
        return iter(self._layers)

    def __len__(self) -> int:
        return len(self._layers)

    def names(self) -> list[str]:
        return list(self._layers.keys())

    def items(self):
        return self._layers.items()

    def values(self):
        return self._layers.values()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"AdapterContainer(name={self.name!r}, layers={self.names()})"

    # -- dense views ---------------------------------------------------------------------
    def deltas(self) -> dict[str, np.ndarray]:
        """Live dense deltas (float64 numpy, matching ProjectedLoRA.delta_numpy)."""
        return {n: layer.delta_numpy() for n, layer in self._layers.items()}

    def effective_weights(self) -> dict[str, np.ndarray]:
        return {n: layer.effective_numpy() for n, layer in self._layers.items()}

    def base_weights(self) -> dict[str, np.ndarray]:
        return {n: layer.base_numpy() for n, layer in self._layers.items()}

    def n_parameters(self) -> int:
        return int(sum(layer.n_parameters() for layer in self._layers.values()))

    def nbytes(self) -> int:
        return int(sum(layer.delta.numel() * layer.delta.element_size() for layer in self._layers.values()))

    def memory_mb(self, dtype_bytes: int = 4) -> float:
        return self.n_parameters() * dtype_bytes / (1024.0**2)

    def parameters(self) -> Iterator[nn.Parameter]:
        for layer in self._layers.values():
            yield layer.delta

    def fingerprint(self) -> str:
        return adapter_fingerprint(
            {n: layer.delta_numpy().astype(np.float32) for n, layer in self._layers.items()}
        )

    def device(self) -> torch.device:
        for layer in self._layers.values():
            return layer.delta.device
        return torch.device("cpu")

    # -- rank control --------------------------------------------------------------------
    def project(self, rank: int) -> dict[str, int]:
        """Truncate every layer's delta to ``rank``; returns the applied ranks."""
        return {n: layer.project(rank) for n, layer in self._layers.items()}

    def delta_ranks(self) -> dict[str, int]:
        return {n: layer.delta_rank() for n, layer in self._layers.items()}

    # -- immutable snapshots -------------------------------------------------------------
    def export(
        self,
        version: int,
        task_index: int,
        now_ns: int,
        certificate_id: str = "",
        *,
        parent_version: int = -1,
        meta: Mapping[str, Any] | None = None,
    ) -> AdapterVersion:
        """Snapshot the live deltas as a dense float32 :class:`AdapterVersion`."""
        state = {
            n: np.ascontiguousarray(layer.delta_numpy(), dtype=np.float32)
            for n, layer in self._layers.items()
        }
        return AdapterVersion(
            version=int(version),
            task_index=int(task_index),
            created_ns=int(now_ns),
            state=state,
            certificate_id=str(certificate_id),
            parent_version=int(parent_version),
            meta=dict(meta or {}),
        )

    def load(self, adapter: AdapterVersion, *, strict: bool = True) -> "AdapterContainer":
        """Install an :class:`AdapterVersion` after name/shape/fingerprint checks.

        Raises :class:`~fable.deploy.api.AdapterConflict` on a structural mismatch
        (layer names or delta shape) and ``ValueError`` if the stored fingerprint
        does not match the stored state (corrupted / hand-edited snapshot).
        """
        if not isinstance(adapter, AdapterVersion):
            raise TypeError(f"load() expects an AdapterVersion, got {type(adapter).__name__}")
        state = {k: np.asarray(v) for k, v in adapter.state.items()}
        if strict:
            missing = sorted(set(self._layers) - set(state))
            extra = sorted(set(state) - set(self._layers))
            if missing or extra:
                raise AdapterConflict(
                    f"adapter {adapter.version} layer mismatch: missing={missing}, unexpected={extra}"
                )
        computed = adapter_fingerprint(state)
        if adapter.fingerprint and adapter.fingerprint != computed:
            raise ValueError(
                f"adapter {adapter.version} fingerprint {adapter.fingerprint} != content hash {computed}"
            )
        targets: dict[str, np.ndarray] = {}
        for layer_name, value in state.items():
            layer = self._layers.get(layer_name)
            if layer is None:
                continue
            arr = np.asarray(value, dtype=np.float32)
            if arr.shape != (layer.out_features, layer.in_features):
                raise AdapterConflict(
                    f"layer {layer_name!r}: adapter shape {arr.shape} != "
                    f"{(layer.out_features, layer.in_features)}"
                )
            targets[layer_name] = arr
        # Validate everything before mutating anything.
        for layer_name, arr in targets.items():
            self._layers[layer_name].set_delta(arr)
        return self

    # -- torch bridging ------------------------------------------------------------------
    def state_dict(self) -> dict[str, torch.Tensor]:
        return {n: layer.delta.detach().cpu().clone() for n, layer in self._layers.items()}

    def load_state_dict(self, state: Mapping[str, torch.Tensor], strict: bool = True) -> "AdapterContainer":
        if strict:
            missing = sorted(set(self._layers) - set(state))
            extra = sorted(set(state) - set(self._layers))
            if missing or extra:
                raise AdapterConflict(f"state_dict layer mismatch: missing={missing}, unexpected={extra}")
        for layer_name, value in state.items():
            layer = self._layers.get(layer_name)
            if layer is None:
                continue
            tensor = value.detach().to(layer.delta.device, torch.float32)
            if tuple(tensor.shape) != tuple(layer.delta.shape):
                raise AdapterConflict(
                    f"layer {layer_name!r}: state_dict shape {tuple(tensor.shape)} != "
                    f"{tuple(layer.delta.shape)}"
                )
            with torch.no_grad():
                layer.delta.copy_(tensor)
        return self


def as_adapter_container(obj: Any) -> AdapterContainer:
    """Coerce a container, a :class:`fable.models.lora.AdapterStack`, or a mapping.

    The research backbone (:class:`fable.models.minivla.MiniVLA`) stores its adapter
    stack as an ``AdapterStack`` of :class:`~fable.models.lora.ProjectedLoRA`.  Each
    of those already owns a **dense** delta parameter, so the container aliases it
    (``share=True``) and stays live with the model: no forking, no copy.
    """
    if isinstance(obj, AdapterContainer):
        return obj
    if obj is None:
        raise TypeError("no adapter container: policy does not expose `.adapters`")
    if isinstance(obj, Mapping):
        return AdapterContainer(obj)
    items = getattr(obj, "items", None)
    names = getattr(obj, "names", None)
    if callable(items) and callable(names):
        return AdapterContainer({name: layer for name, layer in obj.items()})
    raise TypeError(f"cannot coerce {type(obj).__name__} to an AdapterContainer")


# --------------------------------------------------------------------------------------
# Proposal / commit / reject trainer
# --------------------------------------------------------------------------------------
@dataclass
class TrainStepResult:
    """A *proposed* adapter step; the live adapter is untouched until ``commit``.

    ``deltas`` are the absolute proposed dense deltas (``current + increment``) in
    float32 numpy, ready to be installed with :meth:`AdapterContainer.load` or
    inspected by the gate.  ``increment`` is ``deltas - current``.
    """

    loss: float
    grad_norm: float
    deltas: dict[str, np.ndarray]
    increment: dict[str, np.ndarray]
    step_scale: float
    n: int

    def to_metadata(self) -> dict[str, Any]:
        return {
            "loss": float(self.loss),
            "grad_norm": float(self.grad_norm),
            "step_scale": float(self.step_scale),
            "n": int(self.n),
            "layers": sorted(self.deltas),
            "delta_norms": {k: float(np.linalg.norm(v)) for k, v in self.deltas.items()},
        }


class AdapterTrainer:
    """AdamW over the adapter deltas with explicit proposal / commit / reject.

    A step is a *proposal*: the optimiser is run on a private copy of the deltas and
    the live adapter is never mutated.  The gate can then accept the proposal
    (``commit``), discard it (``reject``) or ask for a smaller step by re-running
    ``step(..., step_scale=...)``.  This is what makes per-step admission control
    possible on a real policy instead of only at task boundaries.

    The proposal covers exactly **one** adapted layer (the theory-exact readout the
    certificate is an identity for); ``layer_names`` selects it when the policy also
    adapts other layers (e.g. MiniVLA with ``lora_scope="head"``).

    ``expected_target_dim``, when given, asserts the target width on every step.
    For a *chunked* action head ``m == chunk_size * action_dim`` and the target row is
    the flattened chunk in **chunk-major** order (``y.reshape(n, chunk_size, action_dim)``;
    :func:`flatten_action_targets` builds it).  A single-step head (e.g. a LeRobot
    ``action_out_proj``) has ``m == action_dim``; :meth:`from_policy` sets the
    assertion from the adapted layer's ``out_features``, which is authoritative.

    Flattening order for targets: ``y`` is ``(n, chunk_size * action_dim)`` in
    **chunk-major** order, i.e. ``y.reshape(n, chunk_size, action_dim)``; use
    :func:`flatten_action_targets` to build it from a ``(n, chunk, action_dim)``
    array.
    """

    def __init__(
        self,
        container: AdapterContainer | Any,
        *,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        max_grad_norm: float = 1.0,
        expected_target_dim: int | None = None,
        layer_names: Sequence[str] | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.container = as_adapter_container(container)
        names = list(layer_names) if layer_names is not None else self.container.names()
        if not names:
            raise ValueError("AdapterTrainer needs at least one adapted layer")
        unknown = [n for n in names if n not in self.container]
        if unknown:
            raise KeyError(f"unknown adapter layers: {unknown}; container has {self.container.names()}")
        if len(names) != 1:
            raise ValueError(
                "AdapterTrainer proposes one adapted layer at a time (the certificate is an "
                f"identity on a single readout); got layer_names={names}. Pass "
                "layer_names=[<the theory-exact layer>]."
            )
        widths = {self.container[n].in_features for n in names}
        if len(widths) != 1:
            raise ValueError(
                "AdapterTrainer needs adapted layers that share one input width (a single "
                f"feature matrix feeds them); got widths {sorted(widths)}. Pass layer_names to "
                "train one layer at a time."
            )
        self._names = names
        self.feature_dim = int(widths.pop())
        self.expected_target_dim = int(expected_target_dim) if expected_target_dim is not None else None
        self.max_grad_norm = float(max_grad_norm)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        dev = torch.device(device) if device is not None else self.container.device()
        self.device = dev
        self._params: dict[str, nn.Parameter] = {}
        for name in names:
            live = self.container[name].delta.detach()
            self._params[name] = nn.Parameter(live.clone().to(dev))
        self.optimizer = torch.optim.AdamW(
            list(self._params.values()), lr=self.lr, weight_decay=self.weight_decay, betas=betas, eps=eps
        )
        self._pending: TrainStepResult | None = None
        self._optimizer_snapshot: dict[str, Any] | None = None
        self.n_steps = 0
        self.n_committed = 0
        self.n_rejected = 0

    # -- construction from a policy ------------------------------------------------------
    @classmethod
    def from_policy(
        cls,
        policy: Any,
        *,
        lr: float = 1e-3,
        device: str | torch.device | None = None,
    ) -> "AdapterTrainer":
        """Build a trainer over the policy's dense-delta adapter container.

        Reads ``policy.adapters`` (an :class:`AdapterContainer`, ``AdapterStack`` or
        mapping), ``policy.chunk_size``/``policy.action_dim`` (for the target-width
        assertion) and, when present, ``policy.trainable_layer_names``.
        """
        container = as_adapter_container(getattr(policy, "adapters", None))
        layer_names = getattr(policy, "trainable_layer_names", None)
        if callable(layer_names):  # a property of a protocol object
            layer_names = layer_names()
        names = list(layer_names) if layer_names is not None else container.names()
        expected: int | None = None
        if len(names) == 1:
            expected = int(container[names[0]].out_features)
        return cls(
            container,
            lr=lr,
            device=device,
            expected_target_dim=expected,
            layer_names=layer_names,
        )

    # -- helpers -------------------------------------------------------------------------
    @property
    def pending(self) -> TrainStepResult | None:
        return self._pending

    @property
    def layer_names(self) -> list[str]:
        return list(self._names)

    def _tensor(self, array: np.ndarray, *, name: str) -> torch.Tensor:
        arr = np.asarray(array, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2-D (n, width), got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN/Inf")
        return torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)

    def _validate(self, features: np.ndarray, targets: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._tensor(features, name="features")
        y = self._tensor(targets, name="targets")
        if x.shape[1] != self.feature_dim:
            raise ValueError(f"features width {x.shape[1]} != adapted layer width {self.feature_dim}")
        if y.shape[0] != x.shape[0]:
            raise ValueError(f"features/targets batch mismatch: {x.shape[0]} vs {y.shape[0]}")
        if self.expected_target_dim is not None and y.shape[1] != self.expected_target_dim:
            raise ValueError(
                f"targets width {y.shape[1]} != chunk_size*action_dim = {self.expected_target_dim}; "
                "flatten chunk-major (y.reshape(n, chunk_size*action_dim))"
            )
        widths = {self.container[n].out_features for n in self._names}
        if len(widths) != 1:
            raise ValueError(f"adapted layers disagree on output width: {sorted(widths)}")
        if y.shape[1] != widths.pop():
            raise ValueError(
                f"targets width {y.shape[1]} != adapted layer output width "
                f"{self.container[self._names[0]].out_features}"
            )
        return x, y

    def _sync_proposal_to_live(self) -> None:
        with torch.no_grad():
            for name in self._names:
                self._params[name].copy_(self.container[name].delta.detach().to(self.device).float())

    def _predict(self, x: torch.Tensor) -> torch.Tensor:
        out = None
        for name in self._names:
            layer = self.container[name]
            weight = layer.base.weight.to(self.device).float() + self._params[name]
            out = F.linear(x, weight, layer.base.bias)
        assert out is not None
        return out

    # -- evaluation ----------------------------------------------------------------------
    def loss_on(self, features: np.ndarray, targets: np.ndarray) -> float:
        """MSE of the *live* adapter on ``(features, targets)``; no gradients."""
        x, y = self._validate(features, targets)
        with torch.no_grad():
            out = None
            for name in self._names:
                layer = self.container[name]
                weight = (
                    layer.base.weight.to(self.device).float()
                    + layer.delta.detach().to(self.device).float()
                )
                out = F.linear(x, weight, layer.base.bias)
            assert out is not None
            return float(F.mse_loss(out, y))

    # -- proposal step -------------------------------------------------------------------
    def step(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        lr: float | None = None,
        weight_decay: float | None = None,
        max_grad_norm: float | None = None,
        step_scale: float = 1.0,
    ) -> TrainStepResult:
        """Run an AdamW step on a copy of the deltas and return the proposal.

        ``step_scale`` multiplies the learning rate (a smaller proposal, which the
        gate may prefer); it is recorded in the result.  The live adapter is not
        touched -- call :meth:`commit` to install the proposal or :meth:`reject` to
        drop it.  At most one proposal may be pending at a time.
        """
        if self._pending is not None:
            raise RuntimeError("a proposal is already pending; call commit() or reject() first")
        x, y = self._validate(features, targets)
        scale = float(step_scale)
        if not (0.0 < scale <= 1.0):
            raise ValueError(f"step_scale must be in (0, 1], got {scale}")
        lr_eff = float(self.lr if lr is None else lr) * scale
        wd = float(self.weight_decay if weight_decay is None else weight_decay)
        clip = float(self.max_grad_norm if max_grad_norm is None else max_grad_norm)

        self._sync_proposal_to_live()
        for group in self.optimizer.param_groups:
            group["lr"] = lr_eff
            group["weight_decay"] = wd

        # Snapshot the optimiser moments so a rejected proposal leaves no trace.
        self._optimizer_snapshot = _clone_optimizer_state(self.optimizer)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = F.mse_loss(self._predict(x), y)
            loss.backward()
        params = list(self._params.values())
        if clip > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, clip))
        else:
            grad_norm = float(
                torch.sqrt(sum((p.grad.detach().pow(2).sum() if p.grad is not None else 0.0) for p in params))
            )
        self.optimizer.step()

        with torch.no_grad():
            deltas = {n: self._params[n].detach().cpu().numpy().astype(np.float32) for n in self._names}
            live = {
                n: self.container[n].delta.detach().float().cpu().numpy().astype(np.float32)
                for n in self._names
            }
        increment = {n: (deltas[n] - live[n]).astype(np.float32) for n in self._names}
        result = TrainStepResult(
            loss=float(loss.detach()),
            grad_norm=grad_norm,
            deltas=deltas,
            increment=increment,
            step_scale=scale,
            n=int(x.shape[0]),
        )
        self._pending = result
        self.n_steps += 1
        return result

    # -- admission control ---------------------------------------------------------------
    def commit(self, result: TrainStepResult | None = None) -> TrainStepResult:
        """Install the pending proposal into the live adapter."""
        proposal = self._pending if result is None else result
        if proposal is None:
            raise RuntimeError("commit() without a pending proposal")
        for name in self._names:
            if name not in proposal.deltas:
                raise KeyError(f"proposal is missing layer {name!r}")
            self.container[name].set_delta(proposal.deltas[name])
        self._pending = None
        self._optimizer_snapshot = None
        self.n_committed += 1
        return proposal

    def reject(self, result: TrainStepResult | None = None) -> None:
        """Drop the pending proposal; the live adapter is left untouched."""
        proposal = self._pending if result is None else result
        if proposal is None:
            raise RuntimeError("reject() without a pending proposal")
        if self._optimizer_snapshot is not None:
            self.optimizer.load_state_dict(self._optimizer_snapshot)
        self._optimizer_snapshot = None
        self._pending = None
        self.n_rejected += 1


def _clone_optimizer_state(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    state = optimizer.state_dict()
    cloned: dict[str, Any] = {"state": {}, "param_groups": state["param_groups"]}
    for key, value in state["state"].items():
        cloned["state"][key] = {
            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in value.items()
        }
    return cloned


# --------------------------------------------------------------------------------------
# Action spaces
# --------------------------------------------------------------------------------------
class EEFDeltaActionSpace:
    """Normalised ``[-1, 1]`` chunk column -> :class:`RobotCommand` (end-effector delta).

    Layouts (fixed, documented):

    * ``dim == 4``: ``a = [dx, dy, dz, gripper]``;
    * ``dim == 3``: ``a = [dx, dy, gripper]`` -- the planar layout MiniVLA emits
      (``dz = 0``), used by :class:`~fable.deploy.policy.sim.SimVLAPolicy`.

    ``to_robot`` maps ``a[:3]`` (or ``a[:2]``) through ``scale`` (metres per unit)
    and ``(a[gripper] + 1) / 2`` to ``[0, 1]``; ``normalise`` is its exact inverse.
    """

    mode = ControlMode.EEF_DELTA

    def __init__(
        self,
        dim: int = 4,
        scale: Sequence[float] = (0.02, 0.02, 0.02, 1.0),
        max_step: float | None = None,
        *,
        clock: Callable[[], int] | None = None,
        source: str = "policy",
        adapter_version: int = -1,
    ) -> None:
        if int(dim) not in (3, 4):
            raise ValueError(f"EEFDeltaActionSpace supports dim 3 (planar) or 4, got {dim}")
        self.dim = int(dim)
        values = [float(v) for v in scale]
        if len(values) != self.dim:
            raise ValueError(f"scale must have {self.dim} entries for dim={self.dim}, got {len(values)}")
        self.scale = np.asarray(values, dtype=np.float64)
        self.max_step = None if max_step is None else float(max_step)
        self._clock = clock
        self.source = source
        self.adapter_version = int(adapter_version)

    @property
    def n_eef(self) -> int:
        return self.dim - 1

    @property
    def gripper_index(self) -> int:
        return self.dim - 1

    def to_robot(self, action: np.ndarray, state: RobotState) -> RobotCommand:
        a = self.clamp(action)
        delta = np.zeros(3, dtype=np.float64)
        delta[: self.n_eef] = self.scale[: self.n_eef] * a[: self.n_eef]
        if self.max_step is not None:
            delta = np.clip(delta, -self.max_step, self.max_step)
        gripper = float(np.clip((a[self.gripper_index] + 1.0) / 2.0, 0.0, 1.0))
        return RobotCommand(
            timestamp_ns=self._now(state),
            mode=self.mode,
            eef_delta=delta,
            gripper=gripper,
            source=self.source,
            adapter_version=self.adapter_version,
        )

    def normalise(self, command: RobotCommand, state: RobotState) -> np.ndarray:
        delta = np.zeros(3, dtype=np.float64)
        if command.eef_delta is not None:
            given = np.asarray(command.eef_delta, dtype=np.float64).reshape(-1)
            delta[: min(3, given.size)] = given[:3]
        a = np.zeros(self.dim, dtype=np.float64)
        a[: self.n_eef] = delta[: self.n_eef] / self.scale[: self.n_eef]
        gripper = 1.0 if command.gripper is None else float(command.gripper)
        a[self.gripper_index] = 2.0 * gripper - 1.0
        return self.clamp(a)

    def clamp(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size != self.dim:
            raise ValueError(f"expected action of size {self.dim}, got {a.size}")
        return np.clip(a, -1.0, 1.0)

    def _now(self, state: RobotState) -> int:
        if self._clock is not None:
            return int(self._clock())
        return int(getattr(state, "timestamp_ns", 0))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"EEFDeltaActionSpace(dim={self.dim}, scale={self.scale.tolist()})"


class JointPositionActionSpace:
    """Normalised ``[-1, 1]`` chunk column -> absolute joint position command.

    Layout: ``a = [q_0, ..., q_{dim-2}, gripper]``; ``joints = center + scale * a``.
    The gripper column is ``(a[-1] + 1) / 2`` in ``[0, 1]``.  With the default
    ``scale=1`` and ``center=0`` the mapping is the identity on the joint part and
    the round trip is exact; pass the robot's joint ranges (or half-ranges) to map
    a real normalised action space.
    """

    mode = ControlMode.JOINT_POSITION

    def __init__(
        self,
        dim: int = 8,
        joint_scale: Sequence[float] | float | None = None,
        joint_center: Sequence[float] | float | None = None,
        *,
        clock: Callable[[], int] | None = None,
        source: str = "policy",
        adapter_version: int = -1,
    ) -> None:
        if int(dim) < 2:
            raise ValueError(f"JointPositionActionSpace needs dim >= 2 (joints + gripper), got {dim}")
        self.dim = int(dim)
        self.n_joints = self.dim - 1
        self.joint_scale = (
            np.full(self.n_joints, 1.0) if joint_scale is None else _vector(joint_scale, self.n_joints)
        )
        self.joint_center = (
            np.zeros(self.n_joints) if joint_center is None else _vector(joint_center, self.n_joints)
        )
        self._clock = clock
        self.source = source
        self.adapter_version = int(adapter_version)

    def to_robot(self, action: np.ndarray, state: RobotState) -> RobotCommand:
        a = self.clamp(action)
        joints = self.joint_center + self.joint_scale * a[: self.n_joints]
        gripper = float(np.clip((a[-1] + 1.0) / 2.0, 0.0, 1.0))
        return RobotCommand(
            timestamp_ns=self._now(state),
            mode=self.mode,
            joints=joints,
            gripper=gripper,
            source=self.source,
            adapter_version=self.adapter_version,
        )

    def normalise(self, command: RobotCommand, state: RobotState) -> np.ndarray:
        joints = np.zeros(self.n_joints, dtype=np.float64)
        if command.joints is not None:
            given = np.asarray(command.joints, dtype=np.float64).reshape(-1)
            if given.size < self.n_joints:
                raise ValueError(f"command.joints has {given.size} entries, need {self.n_joints}")
            joints = given[: self.n_joints]
        a = np.zeros(self.dim, dtype=np.float64)
        a[: self.n_joints] = (joints - self.joint_center) / self.joint_scale
        gripper = 1.0 if command.gripper is None else float(command.gripper)
        a[-1] = 2.0 * gripper - 1.0
        return self.clamp(a)

    def clamp(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size != self.dim:
            raise ValueError(f"expected action of size {self.dim}, got {a.size}")
        return np.clip(a, -1.0, 1.0)

    def _now(self, state: RobotState) -> int:
        if self._clock is not None:
            return int(self._clock())
        return int(getattr(state, "timestamp_ns", 0))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"JointPositionActionSpace(dim={self.dim})"


def _vector(value: Sequence[float] | float, size: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        arr = np.full(size, float(arr[0]))
    if arr.size != size:
        raise ValueError(f"expected {size} values, got {arr.size}")
    return arr


def make_action_space(
    kind: str,
    dim: int | None = None,
    scale: Sequence[float] | None = None,
    max_step: float | None = None,
    *,
    clock: Callable[[], int] | None = None,
) -> EEFDeltaActionSpace | JointPositionActionSpace | None:
    """Build the action space for ``kind`` (``eef_delta`` | ``joint_position``).

    Returns ``None`` when the policy's action layout cannot be expressed by the two
    deployment action spaces (e.g. a 7-dim OpenVLA action); callers should treat
    that as "this policy is not wired to a robot action space yet".
    """
    if not isinstance(kind, str):
        # Convenience for callers that hold the whole config (DeployConfig or
        # PolicyConfig): pull the action-space fields off it.
        cfg = kind.policy if hasattr(kind, "policy") else kind
        return make_action_space(
            getattr(cfg, "action_space", "eef_delta"),
            int(getattr(cfg, "action_dim", 4)),
            getattr(cfg, "action_scale", None),
            getattr(cfg, "max_action_step", None),
            clock=clock,
        )
    kind = str(kind).lower()
    if kind in {"eef_delta", "eef"}:
        if dim is None:
            dim = 4
        if int(dim) not in (3, 4):
            return None
        values = list(scale) if scale is not None else [0.02, 0.02, 0.02, 1.0][: int(dim)]
        if len(values) < int(dim):
            values = values + [1.0] * (int(dim) - len(values))
        return EEFDeltaActionSpace(int(dim), values[: int(dim)], max_step=max_step, clock=clock)
    if kind in {"joint_position", "joint"}:
        if dim is None:
            return None
        return JointPositionActionSpace(int(dim), clock=clock)
    raise ValueError(f"unknown action space kind {kind!r}; expected 'eef_delta' or 'joint_position'")


# --------------------------------------------------------------------------------------
# Head discovery / module replacement
# --------------------------------------------------------------------------------------
def _patterns(patterns: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(patterns, str):
        return (patterns,)
    return tuple(str(p) for p in patterns)


def _matches(name: str, pattern: str) -> bool:
    if not pattern:
        return False
    if pattern == "*":
        return True
    if fnmatch(name, pattern):
        return True
    # bare (glob-free) names also match as a dotted suffix, e.g. "lm_head" finds
    # "language_model.lm_head".
    if not any(ch in pattern for ch in "*?[]"):
        return name == pattern or name.endswith("." + pattern)
    return False


def _children_any(node: Any) -> Iterator[tuple[str, Any]]:
    """Child modules of ``node``, accepting plain objects as well as ``nn.Module``.

    Real backbones are ``nn.Module`` (``named_children`` order == registration
    order).  LeRobot policies are ``nn.Module`` too, but tests and probes may pass a
    plain object holding the head as an attribute, so walk ``vars()`` in that case.
    """
    if isinstance(node, nn.Module):
        yield from node.named_children()
        return
    for name, value in vars(node).items():
        if isinstance(value, nn.Module):
            yield name, value
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                if isinstance(item, nn.Module):
                    yield str(index), item
        elif isinstance(value, Mapping):
            for key, item in value.items():
                if isinstance(item, nn.Module):
                    yield str(key), item


def _named_modules_any(root: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Like ``nn.Module.named_modules()`` but also walks plain-object attributes."""
    yield prefix, root
    for name, child in _children_any(root):
        full = f"{prefix}.{name}" if prefix else name
        yield from _named_modules_any(child, full)


def find_action_head(
    model: Any,
    patterns: str | Iterable[str],
    prefer_last: bool = True,
) -> tuple[str, nn.Module]:
    """Return ``(dotted_path, module)`` of the action head matching ``patterns``.

    Patterns are globs matched against the full dotted module name (and there is a
    suffix convenience for glob-free names).  ``prefer_last=True`` returns the last
    match in registration order -- which for HF/LeRobot stacks puts the deepest /
    final head last.  Works on an ``nn.Module`` and on a plain object that holds
    ``nn.Module`` attributes (used by the LeRobot adapter and its tests).
    Raises ``KeyError`` if nothing matches.
    """
    pats = _patterns(patterns)
    matches = [
        (name, module)
        for name, module in _named_modules_any(model)
        if name and any(_matches(name, p) for p in pats)
    ]
    if not matches:
        raise KeyError(f"no submodule matches action-head patterns {list(pats)}")
    return matches[-1] if prefer_last else matches[0]


def _get_child(parent: nn.Module, key: str) -> nn.Module:
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        try:
            return parent[int(key)]
        except (IndexError, ValueError) as exc:
            raise AttributeError(f"{type(parent).__name__} has no child {key!r}") from exc
    if isinstance(parent, nn.ModuleDict):
        try:
            return parent[key]
        except KeyError as exc:
            raise AttributeError(f"{type(parent).__name__} has no child {key!r}") from exc
    if hasattr(parent, key):
        return getattr(parent, key)
    try:  # pragma: no cover - unusual registries
        return parent[key]
    except Exception as exc:
        raise AttributeError(f"{type(parent).__name__} has no child {key!r}") from exc


def _set_child(parent: nn.Module, key: str, module: nn.Module) -> None:
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        try:
            parent[int(key)] = module
        except (IndexError, ValueError) as exc:
            raise AttributeError(f"{type(parent).__name__} has no child {key!r}") from exc
        return
    if isinstance(parent, nn.ModuleDict):
        parent[key] = module
        return
    if not hasattr(parent, key):
        raise AttributeError(f"{type(parent).__name__} has no child {key!r}")
    setattr(parent, key, module)


def replace_module(model: nn.Module, dotted_path: str, new_module: nn.Module) -> nn.Module:
    """Replace ``dotted_path`` inside ``model`` with ``new_module``; returns it.

    Handles plain attributes, ``nn.Sequential``/``nn.ModuleList`` integer indices
    and ``nn.ModuleDict`` string keys at any depth.
    """
    path = str(dotted_path).strip(".")
    if not path:
        raise ValueError("cannot replace the root module through replace_module()")
    parts = path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = _get_child(parent, part)
    _set_child(parent, parts[-1], new_module)
    return new_module


def module_path_of(model: Any, module: nn.Module) -> str | None:
    """Dotted path of ``module`` inside ``model`` (``None`` if not present)."""
    for name, candidate in _named_modules_any(model):
        if candidate is module:
            return name
    return None


# --------------------------------------------------------------------------------------
# Action flattening helpers (chunk-major order)
# --------------------------------------------------------------------------------------
def flatten_action_targets(actions: np.ndarray) -> np.ndarray:
    """``(n, chunk, action_dim)`` -> ``(n, chunk * action_dim)`` in chunk-major order.

    Row ``i`` of the result is ``actions[i].reshape(-1)`` (chunk index slowest,
    action-dim index fastest), which is the layout the action head produces and the
    layout :meth:`AdapterTrainer.step` expects for ``targets``.
    """
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim == 2:
        return np.ascontiguousarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"actions must be (n, chunk, action_dim), got {arr.shape}")
    return np.ascontiguousarray(arr.reshape(arr.shape[0], -1))


def unflatten_action_targets(flat: np.ndarray, chunk_size: int, action_dim: int) -> np.ndarray:
    """Inverse of :func:`flatten_action_targets`."""
    arr = np.asarray(flat, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != int(chunk_size) * int(action_dim):
        raise ValueError(
            f"flat must be (n, {int(chunk_size) * int(action_dim)}), got {arr.shape}"
        )
    return np.ascontiguousarray(arr.reshape(arr.shape[0], int(chunk_size), int(action_dim)))


# --------------------------------------------------------------------------------------
# Shared policy-side adapter plumbing (export / load / version bookkeeping)
# --------------------------------------------------------------------------------------
def _default_clock() -> int:
    """Monotonic nanosecond clock used when a policy is not given one."""
    return int(time.monotonic_ns())


class _PolicyAdapterMixin:
    """Internal convenience shared by the concrete :class:`VLAPolicy` classes.

    Concrete policies set ``self._adapters`` (an :class:`AdapterContainer`),
    ``self._clock`` and optionally ``self._version`` / ``self._default_task_index``.
    ``act`` never mutates any of this: the only state that moves between calls is
    the adapter delta itself (and the version counter, which only changes on
    ``load_adapter``/explicit ``export_adapter(version=...)``).
    """

    _adapters: AdapterContainer
    _version: int = 0
    _certificate_id: str = ""
    _default_task_index: int = 0
    _clock: Callable[[], int] = staticmethod(_default_clock)
    #: Layers this policy considers the theory-exact adapted set (``None`` = all).
    trainable_layer_names: Sequence[str] | None = None

    @property
    def adapters(self) -> AdapterContainer:
        """The policy's dense-delta adapter container (live, mutable deltas)."""
        return self._adapters

    @property
    def adapter_version(self) -> int:
        return int(self._version)

    def adapter_state(self) -> Mapping[str, np.ndarray]:
        """Dense deltas ``{layer_name: D}`` of the live adapter."""
        return self._adapters.deltas()

    def effective_weights(self) -> Mapping[str, np.ndarray]:
        """``W_eff = W_base + D`` per adapted layer (dense float64 numpy)."""
        return self._adapters.effective_weights()

    def base_weights(self) -> Mapping[str, np.ndarray]:
        """``W_base`` per adapted layer (the frozen checkpoint weight)."""
        return self._adapters.base_weights()

    @property
    def adapted_layer(self) -> str | None:
        """Name of the single theory-exact adapted layer, if unambiguous.

        The deployment certificate is an identity on one readout, so the engine and
        the adaptation worker need to know which layer that is.  ``None`` means the
        policy adapts several layers and did not declare a single trainable one.
        """
        names = self.trainable_layer_names
        if names is not None and len(list(names)) == 1:
            return str(list(names)[0])
        all_names = self._adapters.names()
        return all_names[0] if len(all_names) == 1 else None

    def export_adapter(
        self,
        *,
        version: int | None = None,
        task_index: int | None = None,
        certificate_id: str | None = None,
        parent_version: int = -1,
        meta: Mapping[str, Any] | None = None,
    ) -> AdapterVersion:
        """Immutable dense-float32 snapshot of the live adapter."""
        return self._adapters.export(
            version=self._version if version is None else int(version),
            task_index=self._default_task_index if task_index is None else int(task_index),
            now_ns=int(self._clock()),
            certificate_id=self._certificate_id if certificate_id is None else certificate_id,
            parent_version=parent_version,
            meta=meta,
        )

    def load_adapter(self, adapter: AdapterVersion) -> None:
        """Validate + install an :class:`AdapterVersion` (mutates the live adapter)."""
        self._adapters.load(adapter)
        self._version = int(adapter.version)
        if adapter.certificate_id:
            self._certificate_id = str(adapter.certificate_id)

    def adapter_trainer(
        self, lr: float = 1e-3, *, device: str | torch.device | None = None
    ) -> AdapterTrainer:
        """Convenience wrapper around :meth:`AdapterTrainer.from_policy`."""
        return AdapterTrainer.from_policy(self, lr=lr, device=device)


