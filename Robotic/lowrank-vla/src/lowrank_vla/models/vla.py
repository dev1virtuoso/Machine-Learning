"""The reference vision-language-action model.

Design constraints
------------------
The model has to be *small enough to train on a CPU* yet structurally the same
as a real VLA: a vision encoder, a language encoder, a fusion trunk and an
action head.  The pretrained trunk is frozen during adaptation, exactly like a
7B-parameter VLA would be; only the low-rank action projection ``P`` and the
LoRA adapters are trained.

Canonical action space
----------------------
The head emits a 6-D end-effector twist ``z`` (position + orientation command).
This is the "general action representation": it is embodiment-agnostic, it is
what the VLA is pre-trained to predict, and it is the input to ``P``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import LowRankProjection, LowRankResidual, inject_lora

__all__ = ["ModelConfig", "VLABackbone", "VLAPolicy", "build_policy"]


@dataclass
class ModelConfig:
    image_size: int = 128
    patch_size: int = 8
    d_model: int = 64
    depth: int = 2
    n_heads: int = 4
    mlp_ratio: int = 4
    text_dim: int = 32
    max_text_len: int = 8
    vocab_size: int = 13
    #: Base proprioceptive width *before* the optional target pose.  The
    #: backbone appends three target coordinates when ``use_target_pose`` is
    #: true, so the first linear layer is ``proprio_dim + 3`` wide in that case.
    proprio_dim: int = 30
    use_target_pose: bool = True
    canonical_dim: int = 6
    joint_dim: int = 7
    dropout: float = 0.0

    @property
    def proprio_input_dim(self) -> int:
        return int(self.proprio_dim) + (3 if self.use_target_pose else 0)


class Block(nn.Module):
    """Pre-LN transformer block with separate attention / MLP linears (LoRA-able)."""

    def __init__(self, d: int, n_heads: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp_ratio * d)
        self.fc2 = nn.Linear(mlp_ratio * d, d)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, D // self.n_heads)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, N, D)
        x = x + self.dropout(self.proj(attn))
        h = self.ln2(x)
        x = x + self.dropout(self.fc2(F.gelu(self.fc1(h))))
        return x


class VLABackbone(nn.Module):
    """Vision + language + proprioception -> a single feature ``phi``."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.image_size % cfg.patch_size == 0
        n_patches = (cfg.image_size // cfg.patch_size) ** 2
        self.patch = nn.Conv2d(3, cfg.d_model, cfg.patch_size, cfg.patch_size)
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, cfg.d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

        self.vision_blocks = nn.ModuleList(
            [Block(cfg.d_model, cfg.n_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.depth)]
        )
        self.norm = nn.LayerNorm(cfg.d_model)

        self.text_emb = nn.Embedding(cfg.vocab_size, cfg.text_dim, padding_idx=0)
        self.text_proj = nn.Linear(cfg.text_dim, cfg.d_model)
        self.proprio = nn.Sequential(
            nn.Linear(cfg.proprio_dim + (3 if cfg.use_target_pose else 0), cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.fusion = Block(cfg.d_model, cfg.n_heads, cfg.mlp_ratio, cfg.dropout)
        self.fusion_norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        image: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        proprio: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = image.shape[0]
        x = self.patch(image).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1) + self.pos
        for blk in self.vision_blocks:
            x = blk(x)
        img = self.norm(x[:, 0])

        emb = self.text_emb(tokens) * token_mask.unsqueeze(-1).float()
        denom = token_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        text = self.text_proj(emb.sum(dim=1) / denom)
        if self.cfg.use_target_pose:
            if target is None:
                raise ValueError("use_target_pose=True but no target pose was supplied")
            proprio = torch.cat([proprio, target], dim=-1)
        prop = self.proprio(proprio)

        fused = torch.stack([img, text, prop], dim=1)
        fused = self.fusion_norm(self.fusion(fused))
        return fused.mean(dim=1)


class VLAPolicy(nn.Module):
    """Frozen-backbone VLA with a low-rank embodiment projection and LoRA."""

    def __init__(
        self,
        cfg: ModelConfig,
        lora_rank: int = 0,
        lora_scope: str = "head",
        lora_targets: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2"),
    ):
        super().__init__()
        self.cfg = cfg
        self.backbone = VLABackbone(cfg)
        self.canonical = nn.Linear(cfg.d_model, cfg.canonical_dim)
        self.gripper = nn.Linear(cfg.d_model, 1)
        self.target_xy = nn.Linear(cfg.d_model, 2)
        self.head_lora = LowRankResidual(cfg.d_model, cfg.joint_dim, lora_rank)
        self.projection = LowRankProjection(cfg.canonical_dim, cfg.joint_dim, 0)
        self.lora_scope = lora_scope
        self.n_lora_layers = 0
        if lora_rank > 0 and lora_scope in ("blocks", "head+blocks", "full"):
            self.add_lora(lora_rank, lora_targets)

    def set_projection(self, rank: int, init_matrix: torch.Tensor | None = None) -> None:
        self.projection = LowRankProjection(
            self.cfg.canonical_dim, self.cfg.joint_dim, rank, init_matrix=init_matrix
        )

    def set_head_lora(self, rank: int) -> None:
        self.head_lora = LowRankResidual(self.cfg.d_model, self.cfg.joint_dim, rank)

    def add_lora(self, rank: int, targets: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2")) -> int:
        """Inject block-level LoRA *after* the pretrained weights were loaded."""
        n = inject_lora(self.backbone, tuple(targets), rank)
        n += inject_lora(self.canonical, tuple(targets), rank)
        self.n_lora_layers = n
        return n

    def forward(
        self,
        image: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        proprio: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        phi = self.backbone(image, tokens, token_mask, proprio, target)
        z = self.canonical(phi)
        a = self.projection(z) + self.head_lora(phi)
        g = self.gripper(phi).squeeze(-1)
        xy = self.target_xy(phi)
        return {"a": a, "g": g, "z": z, "phi": phi, "xy": xy}

    # ------------------------------------------------------------- utilities
    def freezeweights(
        self,
        train_gripper: bool = True,
        train_projection: bool = True,
        train_trunk: bool = False,
    ) -> None:
        """Freeze the pretrained trunk; keep projection / LoRA / gripper trainable.

        ``train_trunk=True`` is the *visual-domain* ablation: it unfreezes the
        whole vision-language trunk, which is deliberately outside the linear
        rank-budget theorem.  It answers the question "is a failure caused by
        the low-rank action interface or by the visual domain gap?".
        """
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.projection.parameters():
            p.requires_grad_(bool(train_projection))
        for p in self.head_lora.parameters():
            p.requires_grad_(True)
        for name, p in self.backbone.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                p.requires_grad_(True)
        if train_trunk:
            for p in self.backbone.parameters():
                p.requires_grad_(True)
            for p in self.canonical.parameters():
                p.requires_grad_(True)
        if train_gripper:
            for p in self.gripper.parameters():
                p.requires_grad_(True)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_policy(cfg: ModelConfig, lora_rank: int = 0, lora_scope: str = "head",
                 lora_targets: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2")) -> VLAPolicy:
    return VLAPolicy(cfg, lora_rank=lora_rank, lora_scope=lora_scope, lora_targets=lora_targets)
