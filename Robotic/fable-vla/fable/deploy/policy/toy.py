"""ToyVLAPolicy: a synthetic VLA whose action head is the *only* thing that moves.

Purpose
-------
This policy is the workhorse for latency and runtime work on any machine.  It has
the same *shape* as a real VLA policy -- a frozen image encoder produces a dense
feature vector ``h`` (``d`` configurable up to 4096) and a single linear action
head maps ``h`` to a full action chunk -- but its weights are random and it is
deliberately cheap: one small strided conv stack plus a ``512 -> d`` projection, so
one forward pass is a few MFLOPs and a few milliseconds on a CPU.

What the adapter claims
-----------------------
The trainable part is :class:`~fable.deploy.policy.base.DenseDeltaLinear` on the
final linear layer::

    W_eff = W_base + D,   base: (m, d),   D: (m, d),   m = chunk_size * action_dim

Everything upstream (vision encoder, instruction embedding table) is frozen.  The
features ``h`` the head consumes are a stationary function of the observation, so
the forgetting identity of :mod:`fable.theory.linear_regression` is exact for this
policy, exactly as it is for the proxy MiniVLA.

Tensor layout
-------------
* input image: ``Observation.images[key]`` -> ``(H, W, 3)`` uint8 (or float ``[0, 1]``),
  resized to ``image_size`` (default 64) and converted to ``(1, 3, H, W)`` float32;
* instruction: ``instruction_ids`` is a ``(B,)`` long tensor of task slots (the
  ``task_index`` of the observation); the slot selects a frozen learned embedding;
* features ``h``: ``(B, d)`` float32 = ``vision_encoder(image) + instruction_embedding(slot)``;
* action output: ``(B, chunk_size, action_dim)`` float32 in the policy's normalised
  action space.  ``capture_features`` returns exactly the ``h`` the head consumed.
* adapter deltas: ``(m, d)`` float32; ``AdapterVersion.state`` maps ``"head_out"``
  to that dense matrix.

What is *not* claimed
---------------------
* These are random frozen weights, not a trained VLA.  Numbers measured on this
  policy are **toy-policy latency**, not real VLA inference latency.
* It is not a robot-ready policy: the action layout is whatever
  ``PolicyConfig.action_space`` says, and nothing here validates it against a real
  robot's kinematics.
* The image "encoder" is not a VLM; it exists to produce a realistic-shaped ``h``.

The policy is deterministic for a fixed ``seed``, stateless across ``act`` calls
(the only mutable state is the adapter delta and the version counter), and
re-entrant for a single thread.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..api import ActionChunk, Observation
from ..config import PolicyConfig
from .base import (
    AdapterContainer,
    DenseDeltaLinear,
    _PolicyAdapterMixin,
    _default_clock,
    make_action_space,
)

__all__ = ["ToyVLAPolicy", "ToyVisionEncoder"]


class ToyVisionEncoder(nn.Module):
    """Frozen small conv stack + ``512 -> feature_dim`` projection.

    Input ``(B, 3, H, W)`` float32 in ``[0, 1]``; output ``(B, feature_dim)``.
    The spatial grid is ``image_size // 8`` so ``image_size`` must be a multiple of
    8 (default 64 -> 512 flat features), which keeps the projection -- not the
    convs -- the dominant cost.
    """

    def __init__(self, image_size: int = 64, feature_dim: int = 64, width: int = 8) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.feature_dim = int(feature_dim)
        self.width = int(width)
        if self.image_size % 8 != 0:
            raise ValueError(f"image_size must be a multiple of 8, got {self.image_size}")
        self.blocks = nn.Sequential(
            nn.Conv2d(3, self.width, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(self.width, self.width * 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(self.width * 2, self.width, 3, stride=2, padding=1),
            nn.GELU(),
        )
        grid = self.image_size // 8
        self.flat_dim = self.width * grid * grid
        self.proj = nn.Linear(self.flat_dim, self.feature_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = (images - 0.5) / 0.5
        h = self.blocks(x).flatten(1)
        return self.proj(h)


class ToyVLAPolicy(_PolicyAdapterMixin):
    """A frozen random "VLA" with a dense-delta linear action head.

    ``feature_dim`` defaults to 64; for runtime / latency work switch to
    ``PolicyConfig(feature_dim=4096, chunk_size=8, action_dim=4)`` and construction
    stays well under a second on a CPU.  All torch modules live in ``eval`` mode
    and every parameter except the adapter delta requires no gradient.
    """

    def __init__(
        self,
        cfg: PolicyConfig | None = None,
        *,
        seed: int = 0,
        image_size: int = 64,
        vocab_size: int = 64,
        clock: Callable[[], int] | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg = cfg if cfg is not None else PolicyConfig(kind="toy")
        self.name = "toy"
        self._device = torch.device(device)
        self._clock = clock or _default_clock
        self._version = 0
        self._certificate_id = ""
        self._default_task_index = 0
        self._closed = False
        self._warmed = False

        self.feature_dim = int(self.cfg.feature_dim) if int(self.cfg.feature_dim) > 0 else 64
        self.action_dim = int(self.cfg.action_dim)
        self.chunk_size = int(self.cfg.chunk_size)
        if self.action_dim < 1 or self.chunk_size < 1:
            raise ValueError("action_dim and chunk_size must be positive")
        self.image_size = int(image_size)
        self.vocab_size = int(vocab_size)

        torch.manual_seed(int(seed))
        # -- frozen upstream -------------------------------------------------------------
        self.vision = ToyVisionEncoder(self.image_size, self.feature_dim)
        self.instruction = nn.Embedding(self.vocab_size, self.feature_dim)
        nn.init.normal_(self.instruction.weight, std=0.02)
        for module in (self.vision, self.instruction):
            for p in module.parameters():
                p.requires_grad_(False)
            module.eval()
        # -- adapted action head ---------------------------------------------------------
        base = nn.Linear(self.feature_dim, self.chunk_size * self.action_dim)
        self.head = DenseDeltaLinear(base, name="head_out", rank_cap=int(self.cfg.lora_rank))
        self._adapters = AdapterContainer({"head_out": self.head}, name="head_out")
        self._action_space = make_action_space(
            self.cfg.action_space,
            self.action_dim,
            self.cfg.action_scale,
            self.cfg.max_action_step,
            clock=self._clock,
        )
        self.to(self._device)

    # -- module views --------------------------------------------------------------------
    def to(self, device: str | torch.device) -> "ToyVLAPolicy":
        self._device = torch.device(device)
        self.vision.to(self._device)
        self.instruction.to(self._device)
        self.head.to(self._device)
        return self

    def eval(self) -> "ToyVLAPolicy":
        self.vision.eval()
        self.instruction.eval()
        self.head.eval()
        return self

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
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
            )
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

    # -- forward -------------------------------------------------------------------------
    def forward(
        self,
        images: torch.Tensor | np.ndarray,
        instruction_ids: torch.Tensor | np.ndarray,
        return_features: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``(B, 3, H, W)`` images + ``(B,)`` slots -> ``(actions, features)``.

        ``actions`` is ``(B, chunk_size, action_dim)`` float32; ``features`` is the
        ``(B, d)`` head input when ``return_features=True`` (else ``None``).
        """
        x = self._as_image_batch(images)
        slots = torch.as_tensor(
            np.asarray(instruction_ids), dtype=torch.long, device=self._device
        ).reshape(-1)
        if slots.shape[0] != x.shape[0]:
            raise ValueError(f"batch mismatch: {x.shape[0]} images vs {slots.shape[0]} instruction ids")
        with torch.no_grad():
            h = self.vision(x) + self.instruction(slots)
        actions = self.head(h).view(x.shape[0], self.chunk_size, self.action_dim)
        return actions, (h if return_features else None)

    def _as_image_batch(self, images: torch.Tensor | np.ndarray) -> torch.Tensor:
        x = images if isinstance(images, torch.Tensor) else torch.from_numpy(np.asarray(images))
        x = x.to(self._device).float()
        if x.ndim != 4:
            raise ValueError(f"expected 4-D image batch, got {tuple(x.shape)}")
        if x.shape[1] != 3 and x.shape[-1] == 3:  # (B, H, W, 3) -> (B, 3, H, W)
            x = x.permute(0, 3, 1, 2)
        if x.shape[1] != 3:
            raise ValueError(f"expected 3 channels, got {x.shape[1]}")
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
            )
        return x

    # -- VLAPolicy -----------------------------------------------------------------------
    def warmup(self, observation: Observation) -> None:
        self.act(observation)
        self._warmed = True

    def act(self, observation: Observation, *, task_index: int = -1) -> ActionChunk:
        self._check_open()
        images = self._image_tensor(observation)
        slots = self._slot_tensor(observation, task_index)
        start = time.perf_counter()
        with torch.no_grad():
            actions, _ = self.forward(images, slots, return_features=False)
        latency_ms = (time.perf_counter() - start) * 1000.0
        arr = actions[0].detach().float().cpu().numpy().astype(np.float32)
        return ActionChunk(
            actions=np.ascontiguousarray(arr),
            task_index=int(slots.item()),
            adapter_version=int(self._version),
            created_ns=int(self._clock()),
            policy_latency_ms=float(latency_ms),
            certificate_id=self._certificate_id,
            meta={"policy": self.name, "feature_dim": self.feature_dim, "warmed": self._warmed},
        )

    def capture_features(self, observation: Observation) -> np.ndarray:
        """``h`` -- the exact ``(d,)`` tensor the action head consumed."""
        self._check_open()
        images = self._image_tensor(observation)
        slots = self._slot_tensor(observation, -1)
        with torch.no_grad():
            _, h = self.forward(images, slots, return_features=True)
        assert h is not None
        return h[0].detach().float().cpu().numpy().astype(np.float32)

    def close(self) -> None:
        self._closed = True
