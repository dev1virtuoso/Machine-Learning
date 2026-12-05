"""Train while the demo runs ("training中" mode).

``train_variant`` already exposes ``on_epoch``; this module wraps it in a
daemon thread and converts each published snapshot into a calibrated
:class:`~pdl_openarm.demo.estimator.ModelState`, so the demo loop can swap
models between episodes without ever touching the training graph.

Device split: training takes the fast device (MPS/CUDA if available) while live
inference stays on the CPU, so the two never contend for the same accelerator --
inference is ~1.3 ms per frame on CPU, far below a display frame.
"""
from __future__ import annotations

import threading
import traceback
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from pdl_openarm.config import RunConfig
from pdl_openarm.demo.estimator import ModelState, fit_calibration, uses_direction


class _Cancelled(Exception):
    pass


@dataclass
class TrainProgress:
    """Everything the HUD shows about the training side."""

    state: str = "starting"          # starting | training | done | failed
    epoch: int = -1
    n_epochs: int = 0
    loss: float = float("nan")
    del_loss: float = float("nan")
    val_r2: float = float("nan")
    calib_r2: float = float("nan")
    elapsed_s: float = 0.0
    error: str = ""
    metrics: dict = field(default_factory=dict)


class LiveTrainer(threading.Thread):
    """Trains a variant in a daemon thread and publishes calibrated snapshots."""

    def __init__(
        self,
        cfg: RunConfig,
        root: str,
        variant: str,
        out_dir: str,
        calib_images: np.ndarray,
        calib_forces: np.ndarray,
        on_update: Callable[[ModelState], None],
        epochs: int = 8,
        max_steps_per_epoch: int | None = 6,
        device: str = "auto",
        tag: str | None = None,
        verbose: bool = True,
    ):
        super().__init__(daemon=True, name="pdl-live-trainer")
        self.cfg = cfg
        self.root = root
        self.variant = variant
        self.out_dir = out_dir
        self.calib_images = np.asarray(calib_images, dtype=np.uint8)
        self.calib_forces = np.asarray(calib_forces, dtype=np.float64)
        self.on_update = on_update
        self.epochs = int(epochs)
        self.max_steps_per_epoch = max_steps_per_epoch
        self.requested_device = device
        self.tag = tag or variant
        self.verbose = verbose

        self.progress = TrainProgress(n_epochs=self.epochs)
        self.finished = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state: ModelState | None = None
        self.device: torch.device | None = None
        self.error: BaseException | None = None

    # -- consumer side ------------------------------------------------------
    def latest(self) -> ModelState | None:
        with self._lock:
            return self._state

    def stop(self) -> None:
        self._stop.set()

    # -- producer side ------------------------------------------------------
    def _resolve_device(self) -> torch.device:
        from pdl_openarm.pdl.train import resolve_device

        return resolve_device(self.requested_device)

    def _on_epoch(self, entry: dict, live: dict) -> None:
        if self._stop.is_set():
            raise _Cancelled()
        device = self.device or torch.device("cpu")
        variant = live.get("variant", self.variant)
        direction = None
        if uses_direction(variant):
            raw = live["directions"][0]
            vec = raw.detach().cpu().numpy().astype(np.float64)
            norm = float(np.linalg.norm(vec))
            direction = vec / norm if norm > 1e-8 else None

        # Rebuild a throw-away encoder to fit the calibration on this snapshot.
        from pdl_openarm.config import ModelConfig
        from pdl_openarm.models.encoders import build_encoder

        tmp = build_encoder(ModelConfig(**live["model_cfg"])).to(device)
        tmp.load_state_dict(live["encoder"])
        tmp.eval()
        try:
            probe, calib_r2 = fit_calibration(
                tmp, self.calib_images, self.calib_forces, direction, device
            )
        except RuntimeError:
            probe, calib_r2 = None, float("nan")
        del tmp

        state = ModelState(
            encoder=live["encoder"],
            head=live["head"],
            model_cfg=live["model_cfg"],
            variant=variant,
            direction=direction,
            probe=probe,
            calib_r2=float(calib_r2),
            epoch=int(entry.get("epoch", -1)),
            loss=float(entry.get("loss", float("nan"))),
            del_loss=float(entry.get("del", float("nan"))),
            val_r2=float(entry.get("val_r2", float("nan"))),
            n_trained_epochs=int(entry.get("epoch", -1)) + 1,
            note="live" if entry.get("epoch", -1) >= 0 else "init",
        )
        with self._lock:
            self._state = state
        self.progress.epoch = state.epoch
        self.progress.loss = state.loss
        self.progress.del_loss = state.del_loss
        self.progress.val_r2 = state.val_r2
        self.progress.calib_r2 = state.calib_r2
        self.progress.elapsed_s = float(entry.get("elapsed_s", 0.0))
        self.progress.state = "training" if state.epoch >= 0 else "starting"
        try:
            self.on_update(state)
        except Exception:  # never let a viewer hiccup kill training
            traceback.print_exc()

    def run(self) -> None:
        try:
            self.device = self._resolve_device()
            from pdl_openarm.pdl.train import train_variant

            cfg = self.cfg
            cfg = _replace(cfg, "train", epochs=self.epochs)
            metrics = train_variant(
                cfg,
                self.root,
                self.variant,
                out_dir=self.out_dir,
                device=str(self.device),
                tag=self.tag,
                verbose=self.verbose,
                on_epoch=self._on_epoch,
                max_steps_per_epoch=self.max_steps_per_epoch,
            )
            self.progress.metrics = metrics
            self.progress.state = "done"
        except _Cancelled:
            self.progress.state = "done"
        except BaseException as exc:  # surfaced in the HUD instead of vanishing
            self.error = exc
            self.progress.state = "failed"
            self.progress.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            self.finished.set()


def _replace(cfg: RunConfig, section: str, **kwargs) -> RunConfig:
    """Tiny local helper (mirrors ``cli._override``) to avoid a circular import."""
    import dataclasses

    current = getattr(cfg, section)
    allowed = {f.name for f in dataclasses.fields(current)}
    applied = {k: v for k, v in kwargs.items() if v is not None and k in allowed}
    return dataclasses.replace(cfg, **{section: dataclasses.replace(current, **applied)})
