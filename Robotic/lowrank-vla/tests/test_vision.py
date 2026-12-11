"""Vision-only path: the model must read the target from the image.

These tests are analytic-arm only (fast, no MuJoCo): they verify the dimension
bookkeeping that the OpenArm Cell vision experiment relies on -- in particular
that ``use_target_pose=false`` builds a trunk whose proprioceptive input is the
base 30-D vector and that a checkpoint can be adapted without silently changing
the model interface.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lowrank_vla.config import load_config
from lowrank_vla.train import build_adapted_policy, run_pretrain


def _vision_cfg(tmp_path: Path):
    return load_config(
        "configs/ci_smoke.yaml",
        overrides={
            "data.dir": str(tmp_path / "data"),
            "data.n_source": 8,
            "data.n_target": 6,
            "data.n_goals_train": 10,
            "data.n_goals_eval": 6,
            "data.eval_episodes": 2,
            "model.use_target_pose": False,
            "pretrain.epochs": 1,
            "pretrain.eval_every": 1,
            "pretrain.eval_episodes": 1,
            "adapt.epochs": 1,
            "adapt.eval_every": 1,
            "adapt.eval_episodes": 1,
            "device": "cpu",
        },
    )


def test_vision_only_pretrain_has_base_proprio_width(tmp_path):
    cfg = _vision_cfg(tmp_path)
    pre = run_pretrain(cfg, tmp_path / "pre")
    import torch

    ckpt = torch.load(pre["checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt["model_cfg"]["use_target_pose"] is False
    assert ckpt["model_cfg"]["proprio_dim"] == 30
    # linear layer width == base proprio only (no target append)
    assert ckpt["state_dict"]["backbone.proprio.0.weight"].shape[1] == 30


def test_pose_checkpoint_rejects_vision_adaptation(tmp_path):
    cfg = _vision_cfg(tmp_path)
    cfg.model.use_target_pose = True
    pre = run_pretrain(cfg, tmp_path / "pre_pose")
    from lowrank_vla.sim.embodiments import S6

    with pytest.raises(ValueError, match="use_target_pose"):
        build_adapted_policy(pre["checkpoint"], S6, rp=2, rl=2, use_target_pose=False)
