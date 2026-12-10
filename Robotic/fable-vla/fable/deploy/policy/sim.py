"""SimVLAPolicy: wrap the repo's proxy MiniVLA behind the deployment ``VLAPolicy``.

Why a proxy
-----------
:class:`fable.models.minivla.MiniVLA` mirrors exactly the part of a VLA that
continual adaptation touches: a frozen vision tower + frozen instruction encoder +
frozen fusion, and a single adapted linear action decoder.  It runs on a CPU with no
optional dependencies, so the deployment stack can be exercised end-to-end today.

What the adapter claims
-----------------------
The adapted layer is MiniVLA's ``out`` decoder, reused unchanged through its
``AdapterStack``::

    W_eff = W_base + D,   D = ProjectedLoRA.delta,   shape (chunk_size*action_dim, head_hidden+1)

``ProjectedLoRA`` already stores ``D`` densely (it is *not* a factorised ``B A``),
so this policy does **not** fork or replace the model: it aliases the existing
``delta`` parameter through
:class:`~fable.deploy.policy.base.DenseDeltaLinear` (``share=True``), which means a
gate-committed update mutates the live MiniVLA head immediately.  If
``PolicyConfig.adapter_scope == "head"`` the model also adapts its ``fusion`` layer
(``head_fusion``); only ``head_out`` is exported as the theory-exact layer and only
``head_out`` is trainable (``trainable_layer_names == ["head_out"]``).

Tensor layout
-------------
* ``Observation.images[key]``: ``(H, W, 3)`` uint8 -> float32 ``[0, 1]`` ->
  ``(1, 3, H, W)``, bilinearly resized to ``ModelConfig.image_size``.  MiniVLA's
  :class:`~fable.models.encoders.SmallVisionEncoder` does ``(x - 0.5) / 0.5``
  internally, so the policy feeds raw ``[0, 1]``.
* instruction: ``task_index`` (or ``Observation.task_index``) -> slot id -> the
  model's frozen embedding table.
* features ``h``: ``(head_hidden + 1,)`` float32 = decoder input, including the
  constant-1 coordinate MiniVLA appends (so the decoder's frozen bias is part of
  ``W`` and the certificate identity applies unchanged);
* ``act`` returns the **raw model output** ``(chunk_size, model_action_dim)``.  The
  default MiniVLA layout is ``model_action_dim == 3`` = ``[dx, dy, gripper]`` (the
  proxy is a planar tabletop task: ``dz == 0``).  The policy therefore exposes
  ``action_dim == ModelConfig.action_dim`` and an ``action_space`` that maps that
  layout to a :class:`~fable.deploy.api.RobotCommand`:
  ``EEFDeltaActionSpace(dim=3)`` maps ``[dx, dy, gripper]`` -> ``EEF_DELTA`` with
  ``dz = 0``.  The mapping is deliberate: the model was trained in its own space and
  we do not silently re-interpret a column as ``dz``.  Use
  :func:`~fable.deploy.policy.base.make_action_space` only when ``action_space`` is
  ``None`` (e.g. a 5-D model output).
* adapter deltas: ``(chunk_size*model_action_dim, head_hidden+1)`` float32.

What is *not* claimed
---------------------
* MiniVLA is a **proxy**, not a 3B VLA.  It has no language model and no real
  tokenizer; ``task_index`` is an instruction slot, and ``instruction`` text is
  ignored.
* Default (no checkpoint) weights are random; the policy is constructed for tests
  and pipeline work, not for manipulation performance.
* Timings are CPU MiniVLA timings, not edge-VLA inference latency.

Checkpoints
-----------
``PolicyConfig.checkpoint`` may point at a file written by
:func:`fable.continual.pretrain.save_checkpoint` -- a dict with ``state_dict``,
``model_cfg`` and ``vocab_size`` -- or at a raw ``state_dict`` (an
``OrderedDict`` of tensors).  The saved architecture wins over the constructor
defaults; an explicit ``model_cfg=`` argument wins over both.  A missing checkpoint
path is an error (silently random-initialising a deployed policy is unsafe).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from ...config import ModelConfig
from ...models.minivla import MiniVLA
from ..api import ActionChunk, Observation
from ..config import PolicyConfig
from .base import (
    AdapterContainer,
    _PolicyAdapterMixin,
    _default_clock,
    make_action_space,
)

__all__ = ["SimVLAPolicy", "load_minivla_checkpoint"]


def load_minivla_checkpoint(
    path: str | Path,
) -> tuple[Mapping[str, torch.Tensor], ModelConfig | None, int | None]:
    """Read a pretrain checkpoint; returns ``(state_dict, model_cfg, vocab_size)``.

    Accepts both formats produced in this repo:

    * ``save_checkpoint`` dict: ``{"state_dict": {...}, "model_cfg": {...}, "vocab_size": int}``;
    * a raw ``state_dict`` (plain dict/OrderedDict of tensors).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"PolicyConfig.checkpoint={str(path)!r} does not exist; point it at a "
            "fable.continual.pretrain.save_checkpoint file (or leave it empty for random weights)"
        )
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg: ModelConfig | None = None
    vocab_size: int | None = None
    if isinstance(blob, Mapping) and "state_dict" in blob and isinstance(blob["state_dict"], Mapping):
        state = blob["state_dict"]
        if blob.get("model_cfg"):
            model_cfg = ModelConfig(**dict(blob["model_cfg"]))
        if blob.get("vocab_size") is not None:
            vocab_size = int(blob["vocab_size"])
    elif isinstance(blob, Mapping):
        state = blob
    else:  # pragma: no cover - defensive
        raise TypeError(f"unrecognised checkpoint payload in {path}: {type(blob).__name__}")
    if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise TypeError(f"checkpoint {path} does not contain a tensor state_dict")
    return state, model_cfg, vocab_size


class SimVLAPolicy(_PolicyAdapterMixin):
    """``MiniVLA`` + ``AdapterStack`` behind the :class:`VLAPolicy` contract.

    ``checkpoint`` (from :class:`PolicyConfig`) is optional: without it the model is
    randomly initialised from ``seed`` so the deployment loop can be exercised in
    tests and offline runs.
    """

    def __init__(
        self,
        cfg: PolicyConfig | None = None,
        *,
        model: MiniVLA | None = None,
        model_cfg: ModelConfig | None = None,
        image_size: int = 96,
        vision_width: int = 32,
        feat_dim: int = 128,
        head_hidden: int = 128,
        model_action_dim: int = 3,
        vocab_size: int | None = None,
        seed: int = 0,
        device: str | torch.device = "cpu",
        clock: Callable[[], int] | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else PolicyConfig(kind="sim")
        self.name = "sim"
        self._device = torch.device(device)
        self._clock = clock or _default_clock
        self._version = 0
        self._certificate_id = ""
        self._default_task_index = 0
        self._closed = False
        self._warmed = False

        blob_state: Mapping[str, torch.Tensor] | None = None
        blob_cfg: ModelConfig | None = None
        blob_vocab: int | None = None
        if model is None and self.cfg.checkpoint:
            blob_state, blob_cfg, blob_vocab = load_minivla_checkpoint(self.cfg.checkpoint)

        resolved_cfg = model_cfg or blob_cfg or ModelConfig(
            image_size=int(image_size),
            vision_width=int(vision_width),
            feat_dim=int(feat_dim),
            head_hidden=int(head_hidden),
            action_dim=int(model_action_dim),
            chunk_size=int(self.cfg.chunk_size),
            lora_rank=int(self.cfg.lora_rank),
            lora_scope=self.cfg.adapter_scope if self.cfg.adapter_scope in ("last", "head") else "last",
        )
        self.model_cfg = resolved_cfg
        self.vocab_size = int(vocab_size or blob_vocab or 9)
        self._device = torch.device(device)
        torch.manual_seed(int(seed))
        self.model = model if model is not None else MiniVLA(resolved_cfg, vocab_size=self.vocab_size)
        if blob_state is not None:
            self.load_info = self._load_state(blob_state)
        else:
            self.load_info = {
                "source": str(self.cfg.checkpoint) if self.cfg.checkpoint else "",
                "missing": [],
                "unexpected": [],
            }
        # Freeze the backbone, then re-enable only the adapter deltas.
        for p in self.model.parameters():
            p.requires_grad_(False)
        for layer_name in self.model.adapters.names():
            self.model.adapters[layer_name].delta.requires_grad_(True)
        self.model.eval()
        self.model.to(self._device)

        # Alias the model's own dense delta parameters -- no copy, no fork.
        self._adapters = AdapterContainer(
            {layer_name: layer for layer_name, layer in self.model.adapters.items()},
            name="head_out",
        )
        self.trainable_layer_names = ["head_out"] if "head_out" in self._adapters else self._adapters.names()

        # Geometry comes from the model itself (authoritative even when a model is
        # injected or the checkpoint carried its own ModelConfig).
        self.model_cfg = self.model.cfg
        names = self.trainable_layer_names or self._adapters.names()
        head = self._adapters[names[0]]
        self.feature_dim = int(head.in_features)
        self.chunk_size = int(self.model_cfg.chunk_size)
        if int(head.out_features) % self.chunk_size != 0:
            raise ValueError(
                f"head output width {head.out_features} is not divisible by chunk_size {self.chunk_size}"
            )
        self.action_dim = int(head.out_features) // self.chunk_size
        self._action_space = make_action_space(
            self.cfg.action_space,
            self.action_dim,
            self.cfg.action_scale,
            self.cfg.max_action_step,
            clock=self._clock,
        )

    # -- checkpoint ----------------------------------------------------------------------
    def _load_state(self, state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        try:
            self.model.load_state_dict(dict(state), strict=True)
            return {"source": str(self.cfg.checkpoint), "missing": [], "unexpected": [], "strict": True}
        except RuntimeError:
            result = self.model.load_state_dict(dict(state), strict=False)
            missing = list(getattr(result, "missing_keys", []))
            unexpected = list(getattr(result, "unexpected_keys", []))
            if not missing and not unexpected:  # pragma: no cover - defensive
                return {"source": str(self.cfg.checkpoint), "missing": [], "unexpected": [], "strict": True}
            return {
                "source": str(self.cfg.checkpoint),
                "missing": missing,
                "unexpected": unexpected,
                "strict": False,
            }

    # -- properties ----------------------------------------------------------------------
    @property
    def action_space(self):
        return self._action_space

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def warmed_up(self) -> bool:
        return self._warmed

    @property
    def image_size(self) -> int:
        return int(self.model_cfg.image_size)

    # -- observation -> tensors ----------------------------------------------------------
    def _image_tensor(self, observation: Observation) -> torch.Tensor:
        key = self.cfg.image_key or "wrist"
        image = observation.images.get(key)
        if image is None:
            image = observation.primary_image()
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected (H, W, 3) image, got {arr.shape}")
        x = torch.from_numpy(np.ascontiguousarray(arr)).to(self._device).float()
        if arr.dtype == np.uint8:
            x = x / 255.0
        x = x.permute(2, 0, 1).unsqueeze(0)
        size = (self.image_size, self.image_size)
        if x.shape[-2:] != size:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return x

    def _slot_tensor(self, observation: Observation, task_index: int) -> torch.Tensor:
        idx = int(task_index) if task_index is not None and int(task_index) >= 0 else None
        if idx is None:
            idx = int(observation.task_index)
        if idx < 0:
            idx = 0
        idx = int(idx % self.vocab_size)
        return torch.tensor([idx], dtype=torch.long, device=self._device)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"{self.name} policy is closed")

    def _forward(self, observation: Observation, task_index: int, return_features: bool):
        images = self._image_tensor(observation)
        slots = self._slot_tensor(observation, task_index)
        with torch.no_grad():
            return self.model(images, slots, return_features=return_features)

    # -- VLAPolicy -----------------------------------------------------------------------
    def warmup(self, observation: Observation) -> None:
        self.act(observation)
        self._warmed = True

    def act(self, observation: Observation, *, task_index: int = -1) -> ActionChunk:
        self._check_open()
        start = time.perf_counter()
        actions, _ = self._forward(observation, task_index, return_features=False)
        latency_ms = (time.perf_counter() - start) * 1000.0
        arr = actions[0].detach().float().cpu().numpy().astype(np.float32)
        slot = int(self._slot_tensor(observation, task_index).item())
        return ActionChunk(
            actions=np.ascontiguousarray(arr),
            task_index=slot,
            adapter_version=int(self._version),
            created_ns=int(self._clock()),
            policy_latency_ms=float(latency_ms),
            certificate_id=self._certificate_id,
            meta={"policy": self.name, "feature_dim": self.feature_dim, "model_action_dim": self.action_dim},
        )

    def capture_features(self, observation: Observation) -> np.ndarray:
        """Decoder input ``h`` -- exactly the tensor the adapted layer consumed."""
        self._check_open()
        _, h = self._forward(observation, -1, return_features=True)
        if h is None:  # pragma: no cover - MiniVLA always returns it when asked
            raise RuntimeError("MiniVLA did not return features")
        return h[0].detach().float().cpu().numpy().astype(np.float32)

    def close(self) -> None:
        self._closed = True
