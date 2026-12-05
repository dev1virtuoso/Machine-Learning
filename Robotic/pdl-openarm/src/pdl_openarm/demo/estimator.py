"""Turn a trained PDL checkpoint into a live camera -> force estimator.

The evaluation code (``eval/runner.py``) scores a checkpoint offline on a stored
dataset.  A live demo needs the same quantity computed on *fresh MuJoCo pixels*,
one frame stack at a time, with a fixed affine calibration:

    z        = encoder(frame stack)                  (D,)
    p        = u^T z                                 dimensional coordinate
    ln F_hat = probe.predict(p)                      1-D ridge, fitted once
    F_hat    = exp(ln F_hat)

For PDL variants ``u`` is the learned force direction, so the probe is a scalar
regression on the projection (this is the quantity PDL actually optimises).  For
variants without a learned direction (``task_only``, ``oracle``, ...) ``u`` is
random and meaningless, so the probe is fitted on the full latent instead --
which is exactly how ``eval/runner.py`` scores a task-only encoder.

``ModelState`` is the unit of transfer between the training thread and the demo
loop: plain CPU tensors, a numpy direction and a fitted probe.  It can therefore
be built in one thread and consumed in another without touching shared
autograd/graph state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from pdl_openarm.config import ModelConfig
from pdl_openarm.data.dataset import frames_to_tensor
from pdl_openarm.eval.probe import RidgeProbe, r2_score
from pdl_openarm.models.encoders import ForceInjectedEncoder, build_encoder
from pdl_openarm.models.heads import OnsetHead

#: Variants whose ``u`` is trained by the Dimensional Equivariance Loss.
DIRECTION_VARIANTS = ("pdl_full", "pdl_posthoc", "pdl_null")


def uses_direction(variant: str) -> bool:
    return variant in DIRECTION_VARIANTS


def stack_last_frames(images: np.ndarray) -> np.ndarray:
    """``(n, H, W, 3)`` uint8, oldest first -> ``(1, 3n, H, W)`` uint8.

    Mirrors :class:`pdl_openarm.data.dataset.StackedFrames` so the live input is
    bit-identical in layout to what the encoder was trained on.
    """
    stack = np.asarray(images, dtype=np.uint8)
    return np.transpose(stack, (0, 3, 1, 2)).reshape(1, -1, *stack.shape[1:3])


@dataclass
class ModelState:
    """A snapshot of a model, safe to hand between threads."""

    encoder: dict[str, torch.Tensor]
    head: dict[str, torch.Tensor]
    model_cfg: dict[str, Any]
    variant: str
    direction: np.ndarray | None = None
    probe: RidgeProbe | None = None
    calib_r2: float = float("nan")
    epoch: int = -1
    loss: float = float("nan")
    del_loss: float = float("nan")
    val_r2: float = float("nan")
    n_trained_epochs: int = 0
    note: str = ""


@dataclass
class Prediction:
    """One live estimate from one frame stack."""

    onset_prob: float
    force_n: float
    projection: float
    has_model: bool = True

    @property
    def contact(self) -> bool:
        return self.onset_prob >= 0.5


def clone_weights(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        return {k: v.detach().to("cpu").clone() for k, v in module.state_dict().items()}


def fit_calibration(
    encoder: torch.nn.Module,
    images: np.ndarray,
    forces: np.ndarray,
    direction: np.ndarray | None,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[RidgeProbe, float]:
    """Fit ``ln F ~ feature(z)`` once on a fixed calibration set.

    Returns the probe and its R^2 on the same set (an optimistic but honest
    "how linear is this coordinate" number; the live score below is the real
    held-out measurement).
    """
    keep = forces > 1.0
    if keep.sum() < 8:
        raise RuntimeError(f"calibration set too small ({int(keep.sum())} contact frames)")
    zs = []
    encoder.eval()
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            zs.append(encoder(frames_to_tensor(batch).to(device)).float().cpu().numpy())
    z = np.concatenate(zs).astype(np.float64)
    feat = z @ direction if direction is not None else z
    feat = np.asarray(feat, dtype=np.float64)
    if feat.ndim == 1:
        feat = feat.reshape(-1, 1)
    s = np.log(np.maximum(forces.astype(np.float64), 1e-3))
    probe = RidgeProbe(alpha=1.0).fit(feat[keep], s[keep])
    r2 = float(r2_score(s[keep], probe.predict(feat[keep])))
    return probe, r2


class ForceEstimator:
    """Runs an encoder + calibration on frames coming out of the simulator."""

    def __init__(self, model_cfg: dict[str, Any] | str, device: str | torch.device = "cpu"):
        cfg = model_cfg if isinstance(model_cfg, ModelConfig) else ModelConfig(**model_cfg)
        self.cfg = cfg
        self.device = torch.device(device)
        self.encoder = build_encoder(cfg).to(self.device)
        self.head = OnsetHead(cfg.latent_dim).to(self.device)
        self.encoder.eval()
        self.head.eval()
        self.state: ModelState | None = None

    # -- weights ------------------------------------------------------------
    def apply(self, state: ModelState) -> None:
        """Swap in a new snapshot (called from the demo loop, never mid-forward)."""
        self.encoder.load_state_dict(state.encoder)
        self.head.load_state_dict(state.head)
        self.encoder.to(self.device).eval()
        self.head.to(self.device).eval()
        self.state = state

    @property
    def ready(self) -> bool:
        return self.state is not None and self.state.probe is not None

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def predict(self, images: np.ndarray, force_input: float | None = None) -> Prediction:
        """``images``: ``(n_frames, H, W, 3)`` uint8, oldest first."""
        if not self.ready:
            return Prediction(onset_prob=float("nan"), force_n=float("nan"),
                              projection=float("nan"), has_model=False)
        state = self.state
        assert state is not None and state.probe is not None
        frames = torch.from_numpy(stack_last_frames(images)).to(self.device)
        x = frames_to_tensor(frames.numpy()).to(self.device)
        if isinstance(self.encoder, ForceInjectedEncoder):
            value = 0.0 if force_input is None else float(force_input)
            z = self.encoder(x, torch.full((x.shape[0],), value, device=self.device))
        else:
            z = self.encoder(x)
        z_np = z.float().cpu().numpy().astype(np.float64)[0]
        onset = float(torch.sigmoid(self.head(z)).float().cpu().numpy()[0])
        if state.probe is not None and state.direction is not None:
            feat = np.asarray([z_np @ state.direction], dtype=np.float64).reshape(1, -1)
            projection = float(feat[0, 0])
        else:
            feat = z_np.reshape(1, -1)
            projection = float("nan")
        ln_force = float(state.probe.predict(feat)[0])
        force = float(np.clip(np.exp(np.clip(ln_force, -3.0, 6.0)), 0.0, 400.0))
        return Prediction(onset_prob=onset, force_n=force, projection=projection)


# --------------------------------------------------------------------------- #
# convenience builders
# --------------------------------------------------------------------------- #
def calib_dataset(root: str, templates: list[int], n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Pull a compact calibration set (hold frames) out of the stored dataset."""
    from pdl_openarm.data.dataset import ProbeDataset

    ds = ProbeDataset(root, templates, n_frames=n_frames, phase="hold")
    images = np.stack([ds[i]["image"].numpy() for i in range(len(ds))]).astype(np.uint8)
    forces = np.array([float(ds[i]["force"]) for i in range(len(ds))], dtype=np.float64)
    return images, forces


def state_from_checkpoint(path: str, device: torch.device, calib_root: str,
                          calib_templates: list[int]) -> ModelState:
    """Rebuild a :class:`ModelState` (with calibration) from a saved checkpoint."""
    from pdl_openarm.pdl.train import load_checkpoint

    encoder, head, u, ckpt = load_checkpoint(path, device=device)
    model_cfg = ckpt["model_cfg"]
    variant = ckpt.get("variant", "unknown")
    direction = u.numpy_directions()[0].astype(np.float64) if uses_direction(variant) else None
    images, forces = calib_dataset(calib_root, calib_templates, model_cfg["n_frames"])
    probe, r2 = fit_calibration(encoder, images, forces, direction, device)
    metrics = ckpt.get("metrics", {})
    return ModelState(
        encoder=clone_weights(encoder),
        head=clone_weights(head),
        model_cfg=model_cfg,
        variant=variant,
        direction=direction,
        probe=probe,
        calib_r2=r2,
        epoch=int(ckpt.get("epoch", -1)),
        val_r2=float(metrics.get("best_val_r2", float("nan"))),
        n_trained_epochs=int(ckpt.get("epoch", -1)) + 1,
        note="checkpoint",
    )
