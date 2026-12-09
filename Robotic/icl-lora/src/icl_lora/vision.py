"""A tiny rendered-arm vision encoder used by the sandbox.

The encoder is a real convolutional network operating on pixels, not a shortcut
that receives coordinates.  It is trained once to regress the target and end
effector positions, then frozen.  The policy head sees the estimated relative
target vector, exactly the kind of low-dimensional state readout a VLA action
head consumes.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import ensure_dir, set_seed

LINK_LENGTHS = (1.0, 0.8)
WORLD = 2.5


def forward_kinematics(q: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
    """Planar 2-link forward kinematics.  ``q`` has last dimension 2."""
    is_torch = isinstance(q, torch.Tensor)
    if is_torch:
        q1, q2 = q[..., 0], q[..., 1]
    else:
        q1, q2 = q[..., 0], q[..., 1]
    l1, l2 = LINK_LENGTHS
    x = l1 * (torch.cos(q1) if is_torch else np.cos(q1)) + l2 * (
        torch.cos(q1 + q2) if is_torch else np.cos(q1 + q2)
    )
    y = l1 * (torch.sin(q1) if is_torch else np.sin(q1)) + l2 * (
        torch.sin(q1 + q2) if is_torch else np.sin(q1 + q2)
    )
    if is_torch:
        return torch.stack([x, y], dim=-1)
    return np.stack([x, y], axis=-1)


def _world_to_pixel(x: np.ndarray, y: np.ndarray, size: int, world: float = WORLD):
    px = np.round((x / world + 1.0) * (size - 1) / 2.0).astype(np.int64)
    py = np.round((1.0 - y / world) * (size - 1) / 2.0).astype(np.int64)
    return np.clip(px, 0, size - 1), np.clip(py, 0, size - 1)


def render_scene(
    q: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    *,
    size: int = 48,
    world: float = WORLD,
    thickness: int = 1,
) -> torch.Tensor:
    """Render a batch of top-down arm scenes as ``(B, 3, size, size)`` RGB.

    Channel 0: arm link 1 (red).  Channel 1: arm link 2 (green).
    Channel 2: target (blue).
    """
    if isinstance(q, torch.Tensor):
        q = q.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()
    q = np.asarray(q, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    if q.shape[0] != target.shape[0]:
        raise ValueError("q and target must have the same batch size")

    batch = q.shape[0]
    images = np.zeros((batch, 3, size, size), dtype=np.float32)
    images[:, 0] = 0.02
    images[:, 1] = 0.02
    images[:, 2] = 0.02

    l1, l2 = LINK_LENGTHS
    offsets = [
        (dx, dy)
        for dx in range(-thickness, thickness + 1)
        for dy in range(-thickness, thickness + 1)
        if dx * dx + dy * dy <= thickness * thickness
    ]

    for b in range(batch):
        q1, q2 = q[b]
        p0 = np.array([0.0, 0.0])
        p1 = np.array([l1 * math.cos(q1), l1 * math.sin(q1)])
        p2 = p1 + np.array([l2 * math.cos(q1 + q2), l2 * math.sin(q1 + q2)])

        for p_start, p_end, channel in ((p0, p1, 0), (p1, p2, 1)):
            t = np.linspace(0.0, 1.0, 80)
            pts = p_start[None, :] * (1 - t[:, None]) + p_end[None, :] * t[:, None]
            px, py = _world_to_pixel(pts[:, 0], pts[:, 1], size, world)
            for ox, oy in offsets:
                xx = np.clip(px + ox, 0, size - 1)
                yy = np.clip(py + oy, 0, size - 1)
                images[b, channel, yy, xx] = 1.0

        # target dot
        tx, ty = _world_to_pixel(
            np.array([target[b, 0]]), np.array([target[b, 1]]), size, world
        )
        for ox in range(-2, 3):
            for oy in range(-2, 3):
                if ox * ox + oy * oy <= 5:
                    xx = np.clip(tx[0] + ox, 0, size - 1)
                    yy = np.clip(ty[0] + oy, 0, size - 1)
                    images[b, 2, yy, xx] = 1.0

    return torch.from_numpy(images)


class CoordEncoder(nn.Module):
    """Small CNN regressing ``(target_x, target_y, ee_x, ee_y)`` from pixels."""

    def __init__(self, size: int = 48):
        super().__init__()
        self.size = size
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        # Keep spatial layout: global pooling destroys the coordinate signal.
        spatial = size // 8
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * spatial * spatial, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 4),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(images))


def make_vision_dataset(
    n: int,
    *,
    size: int = 48,
    world: float = WORLD,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random arm/target configurations and render them."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-math.pi, math.pi, size=(n, 2))
    target = rng.uniform(-1.8, 1.8, size=(n, 2))
    images = render_scene(q, target, size=size, world=world)
    ee = forward_kinematics(torch.from_numpy(q).float()).numpy()
    labels = np.concatenate([target, ee], axis=1) / world
    return images, torch.from_numpy(labels).float()


def train_coord_encoder(
    *,
    n_train: int = 4096,
    n_val: int = 512,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    size: int = 48,
    device: str = "cpu",
    cache_dir: str | Path | None = None,
    verbose: bool = True,
) -> tuple[CoordEncoder, dict]:
    """Train and freeze the coordinate encoder.

    Caches the dataset and weights under ``cache_dir`` when provided.  Returns
    the frozen encoder and a metrics dictionary.
    """
    set_seed(seed)
    device = torch.device(device)
    cache = Path(cache_dir) if cache_dir else None
    if cache is not None:
        ensure_dir(cache)
        ckpt = cache / "coord_encoder.pt"
        if ckpt.exists():
            encoder = CoordEncoder(size=size).to(device)
            state = torch.load(ckpt, map_location=device, weights_only=True)
            encoder.load_state_dict(state)
            encoder.eval()
            for p in encoder.parameters():
                p.requires_grad_(False)
            val_x, val_y = make_vision_dataset(max(128, n_val // 4), size=size, seed=seed + 2)
            with torch.no_grad():
                val_pred = encoder(val_x.to(device)).cpu()
                val_mse = F.mse_loss(val_pred, val_y).item()
                per_coord = (val_pred - val_y).pow(2).mean(dim=0)
            metrics = {
                "cached": True,
                "checkpoint": str(ckpt),
                "val_mse": val_mse,
                "per_coord_mse": per_coord.tolist(),
            }
            if verbose:
                print(f"[vision] loaded cached encoder from {ckpt} (val_mse={val_mse:.6f})")
            return encoder, metrics

    t0 = time.perf_counter()
    train_x, train_y = make_vision_dataset(n_train, size=size, seed=seed + 1)
    val_x, val_y = make_vision_dataset(n_val, size=size, seed=seed + 2)
    encoder = CoordEncoder(size=size).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    n_steps = max(1, math.ceil(n_train / batch_size)) * epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps)
    gen = torch.Generator().manual_seed(seed + 3)

    step = 0
    for epoch in range(epochs):
        encoder.train()
        perm = torch.randperm(n_train, generator=gen)
        total = 0.0
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            xb = train_x[idx].to(device)
            yb = train_y[idx].to(device)
            pred = encoder(xb)
            loss = F.mse_loss(pred, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
            step += 1
        if verbose:
            print(f"[vision] epoch {epoch + 1:2d}/{epochs}  train_mse={total / n_train:.6f}")

    encoder.eval()
    with torch.no_grad():
        val_pred = encoder(val_x.to(device)).cpu()
        val_mse = F.mse_loss(val_pred, val_y).item()
        per_coord = (val_pred - val_y).pow(2).mean(dim=0)
    metrics = {
        "cached": False,
        "val_mse": val_mse,
        "per_coord_mse": per_coord.tolist(),
        "n_train": n_train,
        "epochs": epochs,
        "train_seconds": time.perf_counter() - t0,
    }
    for p in encoder.parameters():
        p.requires_grad_(False)
    if cache is not None:
        torch.save(encoder.state_dict(), cache / "coord_encoder.pt")
        if verbose:
            print(f"[vision] saved encoder to {cache / 'coord_encoder.pt'}")
    if verbose:
        print(f"[vision] val_mse={val_mse:.6f}  ({metrics['train_seconds']:.2f}s)")
    return encoder, metrics


@torch.no_grad()
def encode_states(
    encoder: CoordEncoder,
    q: torch.Tensor,
    target: torch.Tensor,
    *,
    size: int = 48,
    world: float = WORLD,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a batch of states.

    Returns ``(pred_target, pred_ee, features)`` where ``features`` is the
    policy input ``[1, dx/world, dy/world]`` and ``dx = pred_target - pred_ee``.
    """
    device = torch.device(device)
    q_cpu = q.detach().cpu()
    t_cpu = target.detach().cpu()
    images = render_scene(q_cpu, t_cpu, size=size, world=world).to(device)
    coords = encoder(images) * world
    pred_target = coords[:, :2]
    pred_ee = coords[:, 2:]
    dx = (pred_target - pred_ee) / world
    ones = torch.ones(dx.shape[0], 1, device=device)
    features = torch.cat([ones, dx], dim=-1)
    return pred_target, pred_ee, features
