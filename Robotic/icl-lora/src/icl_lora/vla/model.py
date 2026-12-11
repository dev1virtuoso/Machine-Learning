"""Small vision-language-action surrogate with a flow-matching action expert.

Architecture (all dimensions are configurable; the default is ~1.1M parameters)::

    RGB (3xSxS) -> small conv stack -> 8x8 spatial grid -> linear -> 64 visual tokens
    instruction ids (L) -> embedding + 1 self-attention block -> L text tokens
    prefix = [visual tokens ; text tokens]

    action expert (DiT-style, H action tokens):
        flow time t -> sinusoidal embedding -> MLP
        H action tokens at noise level t -> linear + positional embedding
        per block: adaLN(self-attention) -> adaLN(cross-attention to prefix) -> adaLN(MLP)
        final adaLN + linear -> predicted velocity (H x 3)

The model is trained with conditional flow matching::

    a0 = expert action chunk,  eps ~ N(0, I)
    x_t = (1 - t) a0 + t eps,    target velocity v = eps - a0
    L = mean || v_theta(x_t, t | obs, tokens) - v ||^2

Sampling integrates the learned velocity field from ``t = 1`` to ``t = 0`` with
Euler steps (8 by default).  Actions carry a gripper dimension (the third one).

The vision and text encoders are intentionally tiny; the study is about LoRA
initialisation of the *action expert*, not about perception scale.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ChunkDataset, VLADataset

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class VLAModelConfig:
    """Model hyper-parameters (documented in ``configs/vla_tiny.yaml``)."""

    vocab_size: int = 20
    max_text_len: int = 16
    image_size: int = 64
    action_dim: int = 3
    chunk: int = 4
    d_model: int = 128
    n_heads: int = 4
    n_blocks: int = 3
    mlp_ratio: float = 2.0
    vision_channels: tuple[int, ...] = (16, 32, 64)
    text_layers: int = 1
    flow_steps: int = 8
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.image_size % (2 ** len(self.vision_channels)) != 0:
            raise ValueError("image_size must be divisible by 2 ** len(vision_channels)")

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "VLAModelConfig":
        cfg = dict(cfg or {})
        if "vision_channels" in cfg:
            cfg["vision_channels"] = tuple(int(c) for c in cfg["vision_channels"])
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known
        if unknown:
            raise KeyError(f"unknown VLAModelConfig fields: {sorted(unknown)}")
        return cls(**cfg)


@dataclass
class PretrainConfig:
    """Flow-matching pretraining configuration."""

    steps: int = 1200
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 100
    eval_every: int = 100
    n_val_batches: int = 8
    seed: int = 0
    threads: int = 4

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "PretrainConfig":
        cfg = dict(cfg or {})
        known = set(cls.__dataclass_fields__)
        unknown = set(cfg) - known
        if unknown:
            raise KeyError(f"unknown PretrainConfig fields: {sorted(unknown)}")
        return cls(**cfg)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Standard sinusoidal embedding of flow time ``t`` in ``[0, 1]``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float()[:, None] * freqs[None, :]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class SelfAttention(nn.Module):
    """Multi-head self-attention over a token sequence."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = self.dropout(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, n, self.d_model)
        return self.out(out)


class CrossAttention(nn.Module):
    """Multi-head cross-attention from action tokens to the visual/text prefix."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        m = context.shape[1]
        q = self.q(x).reshape(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(context).reshape(b, m, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = self.dropout(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(b, n, self.d_model)
        return self.out(out)


class MLP(nn.Module):
    """Two-layer GELU MLP (the transformer feed-forward block)."""

    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LN transformer block used by the text encoder."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, int(d_model * mlp_ratio), dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionEncoder(nn.Module):
    """Small strided-convolution vision encoder producing one token per 8x8 patch."""

    def __init__(self, image_size: int, channels: Sequence[int], d_model: int):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 3
        for out_ch in channels:
            layers += [nn.Conv2d(in_ch, int(out_ch), kernel_size=3, stride=2, padding=1), nn.GELU()]
            in_ch = int(out_ch)
        self.conv = nn.Sequential(*layers)
        grid = image_size // (2 ** len(channels))
        self.n_tokens = grid * grid
        self.proj = nn.Linear(int(channels[-1]), d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens, d_model))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """``(B, 3, S, S)`` RGB in ``[0, 1]`` -> ``(B, n_tokens, d_model)``."""
        feat = self.conv(obs)
        b, c, h, w = feat.shape
        tokens = feat.reshape(b, c, h * w).transpose(1, 2)
        return self.proj(tokens) + self.pos


class TextEncoder(nn.Module):
    """Token embedding + a small pre-LN transformer."""

    def __init__(self, vocab_size: int, max_len: int, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, mlp_ratio=2.0) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class DiTBlock(nn.Module):
    """DiT-style block: adaLN self-attention, adaLN cross-attention, adaLN MLP."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = SelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_attn = CrossAttention(d_model, n_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = MLP(d_model, int(d_model * mlp_ratio), dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.normal_(self.ada[-1].weight, std=0.02)
        nn.init.zeros_(self.ada[-1].bias)

    def _modulate(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, context: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        mods = self.ada(t_emb)
        (
            shift_a,
            scale_a,
            gate_a,
            shift_c,
            scale_c,
            gate_c,
            shift_m,
            scale_m,
            gate_m,
        ) = mods.chunk(9, dim=-1)
        x = x + gate_a.unsqueeze(1) * self.self_attn(self._modulate(self.norm1(x), shift_a, scale_a))
        x = x + gate_c.unsqueeze(1) * self.cross_attn(
            self._modulate(self.norm2(x), shift_c, scale_c), context
        )
        x = x + gate_m.unsqueeze(1) * self.mlp(self._modulate(self.norm3(x), shift_m, scale_m))
        return x


class ActionExpert(nn.Module):
    """Flow-matching action expert: H action tokens conditioned on a prefix."""

    def __init__(
        self,
        action_dim: int,
        chunk: int,
        d_model: int,
        n_heads: int,
        n_blocks: int,
        mlp_ratio: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.chunk = chunk
        self.d_model = d_model
        self.t_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.in_proj = nn.Linear(action_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, chunk, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [DiTBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_blocks)]
        )
        self.norm_out = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.out = nn.Linear(d_model, action_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        """``x_t (B, H, A)``, ``t (B,)``, ``prefix (B, P, d)`` -> velocity ``(B, H, A)``."""
        t_emb = self.t_mlp(timestep_embedding(t, self.d_model))
        x = self.in_proj(x_t) + self.pos
        for block in self.blocks:
            x = block(x, prefix, t_emb)
        shift, scale = self.ada_out(t_emb).chunk(2, dim=-1)
        x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.out(self.norm_out(x))


class VLAModel(nn.Module):
    """Vision-language-action surrogate.

    Forward API::

        velocity = model(obs, tokens, x_t, t)
        actions  = model.sample_actions(obs, tokens, n_steps=8)
        prefix   = model.encode(obs, tokens)

    Shapes: ``obs (B, 3, S, S)`` float in ``[0, 1]``, ``tokens (B, L)`` int64,
    ``x_t (B, H, A)`` float, ``t (B,)`` float in ``[0, 1]``.
    """

    def __init__(self, config: VLAModelConfig):
        super().__init__()
        self.config = config
        self.vision = VisionEncoder(config.image_size, config.vision_channels, config.d_model)
        self.text = TextEncoder(
            config.vocab_size, config.max_text_len, config.d_model, config.n_heads, config.text_layers
        )
        self.action_expert = ActionExpert(
            config.action_dim,
            config.chunk,
            config.d_model,
            config.n_heads,
            config.n_blocks,
            config.mlp_ratio,
            config.dropout,
        )

    # -- forward -----------------------------------------------------------
    def encode(self, obs: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Return the ``[visual ; text]`` prefix used for cross-attention."""
        visual = self.vision(obs)
        text = self.text(tokens)
        return torch.cat([visual, text], dim=1)

    def forward(
        self, obs: torch.Tensor, tokens: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        prefix = self.encode(obs, tokens)
        return self.action_expert(x_t, t, prefix)

    # -- sampling ----------------------------------------------------------
    @torch.no_grad()
    def sample_actions(
        self,
        obs: torch.Tensor,
        tokens: torch.Tensor,
        n_steps: int | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Euler-integrate the learned velocity field from ``t=1`` to ``t=0``.

        Args:
            obs: ``(B, 3, S, S)`` observations.
            tokens: ``(B, L)`` instruction tokens.
            n_steps: number of Euler steps (defaults to ``config.flow_steps``).
            noise: optional initial ``(B, H, A)`` Gaussian sample; when omitted a
                deterministic fixed-seed sample is used so evaluation is stable.
        """
        n_steps = int(n_steps or self.config.flow_steps)
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        b = obs.shape[0]
        if noise is None:
            generator = torch.Generator(device=obs.device).manual_seed(1234)
            noise = torch.randn(b, self.config.chunk, self.config.action_dim, generator=generator)
        noise = noise.to(obs.device, dtype=obs.dtype)
        x = noise
        prefix = self.encode(obs, tokens)
        for i in range(n_steps):
            t = torch.full((b,), 1.0 - i / n_steps, device=obs.device, dtype=obs.dtype)
            velocity = self.action_expert(x, t, prefix)
            x = x - velocity / n_steps
        return x

    # -- inspection --------------------------------------------------------
    def count_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel() for p in self.parameters() if p.requires_grad or not trainable_only
        )

    def parameter_breakdown(self) -> dict[str, int]:
        return {
            "vision": sum(p.numel() for p in self.vision.parameters()),
            "text": sum(p.numel() for p in self.text.parameters()),
            "action_expert": sum(p.numel() for p in self.action_expert.parameters()),
            "total": self.count_parameters(trainable_only=False),
        }

    def lora_target_modules(self, include_encoders: bool = False) -> list[str]:
        """All ``nn.Linear`` module names, ordered by registration.

        By default only the action expert is returned (the study's target); set
        ``include_encoders=True`` to also include the vision/text encoders.
        """
        names: list[str] = []
        for name, module in self.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if include_encoders or name.startswith("action_expert."):
                names.append(name)
        return names

    def named_lora_targets(self, include_encoders: bool = False) -> dict[str, nn.Linear]:
        modules = dict(self.named_modules())
        return {name: modules[name] for name in self.lora_target_modules(include_encoders)}

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": asdict(self.config), "state_dict": self.state_dict(), "version": 1},
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "VLAModel":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(VLAModelConfig.from_dict(payload["config"]))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model


# ---------------------------------------------------------------------------
# Flow-matching utilities
# ---------------------------------------------------------------------------


def make_flow_batch(
    actions: torch.Tensor,
    generator: torch.Generator | None = None,
    n_times: int = 1,
) -> dict[str, torch.Tensor]:
    """Sample flow-matching training pairs ``(x_t, t, v)`` for ``actions``.

    Args:
        actions: ``(B, H, A)`` expert action chunks.
        generator: optional Torch generator for determinism.
        n_times: if > 1, each action chunk is paired with ``n_times`` independent
            time/noise draws (useful for the analytic setup pass).
    """
    if n_times < 1:
        raise ValueError("n_times must be >= 1")
    if n_times > 1:
        actions = actions.repeat(n_times, 1, 1)
    b = actions.shape[0]
    t = torch.rand(b, generator=generator)
    eps = torch.randn(actions.shape, generator=generator)
    x_t = (1.0 - t)[:, None, None] * actions + t[:, None, None] * eps
    velocity = eps - actions
    return {"x_t": x_t, "t": t, "velocity": velocity, "actions": actions}


def flow_matching_loss(
    model: VLAModel,
    obs: torch.Tensor,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mean squared velocity error on one flow-matching batch."""
    batch = make_flow_batch(actions, generator=generator)
    pred = model(obs, tokens, batch["x_t"], batch["t"])
    loss = F.mse_loss(pred, batch["velocity"])
    return loss, {**batch, "pred": pred}


class TorchChunkDataset(torch.utils.data.Dataset):
    """Torch view of :class:`icl_lora.vla.data.ChunkDataset`."""

    def __init__(self, chunk_dataset: ChunkDataset):
        self.base = chunk_dataset

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.base[index]
        obs = torch.from_numpy(item["obs"]).float().permute(2, 0, 1) / 255.0
        return {
            "obs": obs,
            "tokens": torch.from_numpy(item["tokens"]).long(),
            "action": torch.from_numpy(item["action"]).float(),
            "ee": torch.from_numpy(item["ee"]).float(),
            "target": torch.from_numpy(item["target"]).float(),
            "episode": torch.as_tensor(int(item["episode"]), dtype=torch.long),
        }


def collate_chunks(items: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Collate chunk-dataset items into batched tensors."""
    return {
        "obs": torch.stack([item["obs"] for item in items]),
        "tokens": torch.stack([item["tokens"] for item in items]),
        "action": torch.stack([item["action"] for item in items]),
        "ee": torch.stack([item["ee"] for item in items]),
        "target": torch.stack([item["target"] for item in items]),
        "episode": torch.stack([item["episode"] for item in items]),
    }


def gather_chunks(dataset: ChunkDataset, indices: Sequence[int] | np.ndarray) -> dict[str, torch.Tensor]:
    """Gather a batch of chunk samples directly from a NumPy ``ChunkDataset``."""
    indices = np.asarray(indices, dtype=np.int64)
    return collate_chunks([TorchChunkDataset(dataset)[int(i)] for i in indices])


def _eval_loss(
    model: VLAModel,
    dataset: ChunkDataset,
    indices: np.ndarray,
    generator: torch.Generator,
    max_batches: int = 4,
    batch_size: int = 32,
) -> float:
    """Mean flow-matching loss over a fixed set of validation chunks."""
    model.eval()
    order = torch.randperm(len(indices), generator=generator).numpy()
    total, count, batches = 0.0, 0, 0
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            if batches >= max_batches:
                break
            sel = order[start : start + batch_size]
            batch = gather_chunks(dataset, indices[sel])
            loss, _ = flow_matching_loss(
                model, batch["obs"], batch["tokens"], batch["action"], generator=generator
            )
            total += float(loss) * len(sel)
            count += len(sel)
            batches += 1
    model.train()
    return total / max(1, count)


def train_flow_matching(
    model: VLAModel,
    train_dataset: ChunkDataset,
    val_dataset: ChunkDataset,
    cfg: PretrainConfig,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train the VLA with conditional flow matching on CPU.

    The loop is DataLoader-free and deterministic: every random draw comes from
    an explicitly seeded ``torch.Generator``.  Returns a history dictionary with
    per-step training losses, periodic validation losses and wall-clock data.
    """
    if cfg.steps <= 0:
        raise ValueError("steps must be positive")
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, cfg.threads))
    generator = torch.Generator().manual_seed(cfg.seed + 1)
    _num_workers = 0

    n_train = len(train_dataset)
    if n_train == 0:
        raise ValueError("empty training dataset")
    batch_size = min(cfg.batch_size, n_train)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95)
    )
    val_indices = np.arange(len(val_dataset)) if len(val_dataset) else np.arange(n_train)

    history: dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "val_steps": [],
        "step_times_s": [],
        "config": asdict(cfg),
        "params": model.parameter_breakdown(),
    }
    order = torch.randperm(n_train, generator=generator).numpy()
    cursor = 0
    model.train()
    start_time = time.perf_counter()
    for step in range(cfg.steps):
        if cursor + batch_size > len(order):
            order = torch.randperm(n_train, generator=generator).numpy()
            cursor = 0
        idx = order[cursor : cursor + batch_size]
        cursor += batch_size
        batch = gather_chunks(train_dataset, idx)
        t0 = time.perf_counter()
        loss, _ = flow_matching_loss(
            model, batch["obs"], batch["tokens"], batch["action"], generator=generator
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Warmup + cosine decay, a standard small-transformer schedule.
        if step < cfg.warmup_steps:
            lr = cfg.lr * (step + 1) / cfg.warmup_steps
        else:
            progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
            lr = 0.05 * cfg.lr + 0.95 * cfg.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        history["step_times_s"].append(time.perf_counter() - t0)
        history["train_loss"].append(float(loss.detach()))

        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            val_loss = _eval_loss(
                model, val_dataset, val_indices, generator, max_batches=cfg.n_val_batches
            ) if len(val_dataset) else float("nan")
            history["val_loss"].append(val_loss)
            history["val_steps"].append(step + 1)
            if verbose:
                mean_train = float(np.mean(history["train_loss"][-cfg.eval_every :]))
                print(
                    f"[pretrain] step {step + 1:5d}/{cfg.steps}  "
                    f"train {mean_train:.5f}  val {val_loss:.5f}  lr {lr:.2e}"
                )
    history["wall_clock_s"] = time.perf_counter() - start_time
    history["steps_per_s"] = cfg.steps / max(1e-9, history["wall_clock_s"])
    history["final_train_loss"] = float(np.mean(history["train_loss"][-50:]))
    history["final_val_loss"] = history["val_loss"][-1] if history["val_loss"] else float("nan")
    if verbose:
        print(
            f"[pretrain] done in {history['wall_clock_s']:.1f}s  "
            f"final train {history['final_train_loss']:.5f}  val {history['final_val_loss']:.5f}"
        )
    return history


def save_pretrain_artifacts(
    model: VLAModel, history: dict[str, Any], out_dir: str | Path, name: str = "vla_model.pt"
) -> dict[str, Path]:
    """Save the model checkpoint and a JSON training report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = model.save(out / name)
    report = {
        "params": model.parameter_breakdown(),
        "config": asdict(model.config),
        "history": {k: v for k, v in history.items() if k != "config"},
        "pretrain_config": history.get("config", {}),
    }
    report_path = out / "pretrain.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    return {"model": model_path, "report": report_path}
