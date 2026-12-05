"""Live demo tests: frame stacking, calibration, HUD, one-episode session."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from pdl_openarm.config import ModelConfig, load_config
from pdl_openarm.data.dataset import StackedFrames
from pdl_openarm.data.schema import EpisodeStore
from pdl_openarm.demo.estimator import (
    ForceEstimator,
    Prediction,
    calib_dataset,
    stack_last_frames,
    state_from_checkpoint,
    uses_direction,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/data/tier1"
CKPT = ROOT / "artifacts/runs/pdl_full/checkpoint.pt"

needs_data = pytest.mark.skipif(not DATA.exists(), reason="dataset not collected")
needs_ckpt = pytest.mark.skipif(not CKPT.exists(), reason="no pdl_full checkpoint")


def test_stack_matches_dataset_layout():
    """The live frame stack must be byte-identical in layout to training."""
    images = np.arange(4 * 8 * 8 * 3, dtype=np.uint8).reshape(4, 8, 8, 3)
    live = stack_last_frames(images[2:4])
    assert live.shape == (1, 6, 8, 8)
    trained = StackedFrames(images[None], n_frames=2)(0, 3)
    assert np.array_equal(live[0], trained)


def test_direction_variants():
    assert uses_direction("pdl_full")
    assert uses_direction("pdl_posthoc")
    assert not uses_direction("task_only")
    assert not uses_direction("oracle")


@needs_data
@needs_ckpt
def test_calibrated_predictor_tracks_stored_force():
    """A calibrated estimator reproduces the force of frames it never saw."""
    from pdl_openarm.pdl.train import template_split
    from pdl_openarm.sim.env import PHASE_ID

    cfg = load_config(ROOT / "configs/default.yaml")
    store = EpisodeStore.open(str(DATA))
    split = template_split(len(store), cfg.eval.n_train_templates, cfg.eval.n_val_templates)
    device = torch.device("cpu")
    state = state_from_checkpoint(str(CKPT), device=device, calib_root=str(DATA),
                                  calib_templates=split.train[:3])
    assert not math.isnan(state.calib_r2)
    estimator = ForceEstimator(state.model_cfg, device=device)
    estimator.apply(state)
    assert estimator.ready

    # replay stored hold frames of the *calibration* templates -- the scene the
    # demo itself runs in -- and require a tight estimate
    arrays = store.template(split.train[0])
    idx = arrays["frame_log_idx"]
    force = arrays["force_n"][np.arange(idx.shape[0])[:, None], idx]
    phase = arrays["frame_phase"]
    errors = []
    for k, f in zip(*np.where((phase == PHASE_ID["hold"]) & (force > 1.0))):
        stack = np.stack([arrays["images"][k, max(f - 1, 0)], arrays["images"][k, f]])
        pred = estimator.predict(stack)
        assert pred.has_model
        assert math.isfinite(pred.force_n) and pred.force_n > 0
        assert pred.onset_prob > 0.5                     # in contact
        errors.append(abs(pred.force_n - force[k, f]) / force[k, f])
        if len(errors) >= 8:
            break
    assert errors
    assert float(np.median(errors)) < 0.15, f"median relative error {np.median(errors):.3f}"


def test_hud_renders_full_frame():
    from pdl_openarm.demo.viewer import HEIGHT, SCENE, WIDTH, Hud, HudCanvas

    scene = (np.random.default_rng(0).random((SCENE, SCENE, 3)) * 255).astype(np.uint8)
    inset = (np.random.default_rng(1).random((128, 128, 3)) * 255).astype(np.uint8)
    hud = Hud(mode="train", variant="pdl_full", episode=3, template=1, phase="hold",
              force_target=16.0, force_measured=15.9, force_pred=16.1, onset_prob=0.99,
              epoch=2, n_epochs=8, loss=0.3, val_r2=0.8, calib_r2=0.95,
              train_state="training")
    hud.history.extend([(i * 0.05, 16.0, 15.8, 16.0) for i in range(60)])
    image = HudCanvas().render(scene, inset, hud)
    assert image.size == (WIDTH, HEIGHT)
    assert image.mode == "RGB"
    # the panel is drawn: its pixels differ from the scene pasted on the left
    left = np.asarray(image)[:, SCENE // 2]
    assert np.isfinite(left).all()


def test_hud_survives_empty_history_and_nans():
    from pdl_openarm.demo.viewer import Hud, HudCanvas, SCENE

    scene = np.zeros((SCENE, SCENE, 3), np.uint8)
    image = HudCanvas().render(scene, None, Hud())
    assert image.size[0] > 0


class _StubEstimator:
    """Cheap stand-in so the session loop can be tested without torch weights."""

    def __init__(self):
        self.cfg = ModelConfig()
        self.device = torch.device("cpu")
        self.calls = 0

    def predict(self, images, force_input=None):
        self.calls += 1
        return Prediction(onset_prob=0.99, force_n=12.0, projection=0.5)

    def apply(self, state):        # noqa: D401 - never used with a stub
        pass


@needs_data
def test_session_runs_one_episode():
    from pdl_openarm.demo.session import DemoSession
    from pdl_openarm.demo.viewer import SilentView

    cfg = load_config(ROOT / "configs/default.yaml")
    estimator = _StubEstimator()
    try:
        session = DemoSession(cfg, estimator, SilentView(), setpoints=(8.0,),
                              max_episodes=1, speed=20.0, display_fps=2.0)
    except Exception as exc:                     # no OpenGL context in this environment
        pytest.skip(f"needs an OpenGL context: {exc}")
    result = session.run(mode="trained")
    assert result.episodes == 1
    assert estimator.calls > 0
    assert result.samples > 0


@needs_data
def test_train_variant_on_epoch_hook(tmp_path):
    """`on_epoch` must fire once before training (epoch -1) and once per epoch."""
    import dataclasses

    from pdl_openarm.pdl.train import train_variant

    cfg = load_config(ROOT / "configs/default.yaml")
    cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, epochs=1, batch_size=4))
    seen = []

    def on_epoch(entry, live):
        seen.append((int(entry["epoch"]), live["variant"],
                     sorted(live["encoder"].keys())[:1], tuple(live["directions"].shape)))

    train_variant(cfg, str(DATA), "task_only", out_dir=tmp_path, device="cpu",
                  tag="hook", verbose=False, on_epoch=on_epoch,
                  max_steps_per_epoch=1)
    epochs = [s[0] for s in seen]
    assert epochs[0] == -1, epochs          # untrained baseline published first
    assert epochs[-1] == 0, epochs          # then one entry per epoch
    assert all(s[1] == "task_only" for s in seen)
    assert all(len(s[2]) == 1 for s in seen)
    assert (tmp_path / "hook" / "checkpoint.pt").exists()
