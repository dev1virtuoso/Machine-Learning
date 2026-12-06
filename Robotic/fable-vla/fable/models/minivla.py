"""MiniVLA: a small, fully-runnable stand-in for a 3B-parameter edge VLA.

The architecture mirrors the part of a VLA that continual adaptation touches:

    image -> frozen vision tower  \\
                                   -> frozen fusion  -> adapted action decoder -> chunk
    slot  -> frozen instruction   /

Only the final linear layer carries a low-rank adapter, and everything upstream is
frozen.  This is the "vision encoder + linear action head" proxy from the research
plan, and it is what makes the forgetting identity of
:mod:`fable.theory.linear_regression` exact: the decoder's *input features* are
stationary across tasks, so the only thing that moves is a linear readout.

Swapping in a real VLM (SmolVLM / Qwen2.5-VL / OpenVLA) means replacing
:class:`SmallVisionEncoder` and the instruction encoder with the frozen backbone and
keeping the same :class:`~fable.models.lora.AdapterStack` on the action head; the
scheduler, ledger and trainer are backbone-agnostic.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..config import ModelConfig
from .encoders import InstructionEncoder, SmallVisionEncoder, freeze_module
from .lora import AdapterStack, ProjectedLoRA

__all__ = ["MiniVLA", "build_model"]


class MiniVLA(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int = 9) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision = freeze_module(SmallVisionEncoder(width=cfg.vision_width, feat_dim=cfg.feat_dim, image_size=cfg.image_size))
        self.instruction = freeze_module(InstructionEncoder(vocab_size, feat_dim=cfg.feat_dim))
        fused = 2 * cfg.feat_dim
        self.fusion = freeze_module(nn.Linear(fused, cfg.head_hidden))
        self.act = nn.GELU()
        # A constant-1 coordinate is appended to the decoder input, so the frozen
        # bias of a standard linear layer is absorbed into the weight matrix W and
        # Theorem 1 applies without modification.
        out = nn.Linear(cfg.head_hidden + 1, cfg.chunk_size * cfg.action_dim, bias=False)
        nn.init.normal_(out.weight, std=0.02)
        self.out = out
        self.adapters = AdapterStack()

        # The last layer is always adapted: it is the layer the theory is exact for.
        self.adapters.add(
            "head_out",
            ProjectedLoRA(self.out, rank_cap=cfg.lora_rank, name="head_out"),
        )
        if cfg.lora_scope == "head":
            hidden = ProjectedLoRA(self.fusion, rank_cap=cfg.lora_rank, name="head_fusion")
            self.adapters.add("head_fusion", hidden)

    # -- forward -------------------------------------------------------------------------
    def encode(self, images: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Frozen fused features -- the input distribution of the adapted layer."""
        vis = self.vision(images)
        ins = self.instruction(slots)
        return torch.cat([vis, ins], dim=-1)

    def features(self, images: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Activations entering the action decoder (the ``h`` of the identity).

        The last coordinate is a constant 1 so that the frozen bias of the decoder
        is part of the adapted weight matrix.
        """
        z = self.encode(images, slots)
        if "head_fusion" in self.adapters.layers:
            z = self.adapters["head_fusion"](z)
        else:
            z = self.fusion(z)
        z = self.act(z)
        return torch.cat([z, torch.ones(z.shape[0], 1, device=z.device, dtype=z.dtype)], dim=-1)

    def forward(
        self, images: torch.Tensor, slots: torch.Tensor, return_features: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.features(images, slots)
        logits = self.adapters["head_out"](h)
        actions = logits.view(-1, self.cfg.chunk_size, self.cfg.action_dim)
        return (actions, h) if return_features else (actions, None)

    # -- adapter views -------------------------------------------------------------------
    def lora_weights(self) -> Dict[str, np.ndarray]:
        return self.adapters.effective_weights()

    def lora_deltas(self) -> Dict[str, np.ndarray]:
        return self.adapters.deltas()

    def base_weights(self) -> Dict[str, np.ndarray]:
        return self.adapters.base_weights()

    def trainable_parameters(self):
        return [p for p in self.adapters.parameters() if p.requires_grad]

    def adapter_memory_mb(self) -> float:
        return self.adapters.memory_mb()

    # -- checkpointing -------------------------------------------------------------------
    def state_dict_trainable(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}

    def load_state_dict_trainable(self, state: Dict[str, torch.Tensor]) -> None:
        self.load_state_dict(state, strict=False)


def build_model(cfg: ModelConfig, vocab_size: int = 9, seed: int = 0) -> MiniVLA:
    torch.manual_seed(seed)
    model = MiniVLA(cfg, vocab_size=vocab_size)
    return model


def model_summary(model: MiniVLA) -> Dict[str, object]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "adapter_params": int(model.adapters.n_parameters()),
        "adapter_memory_mb": round(model.adapter_memory_mb(), 4),
        "adapted_layers": model.adapters.names(),
    }
