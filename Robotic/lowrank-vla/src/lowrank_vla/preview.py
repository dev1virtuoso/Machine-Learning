"""Render a small preview sheet of simulator observations."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config
from .sim.envs import make_env
from .sim.expert import ExpertConfig
from .train import get_arm, get_goals

__all__ = ["render_preview"]


def render_preview(cfg: Config, out_path: str | Path = "results/preview.png") -> str:
    """Save a montage of the source and target embodiments rolling out the expert."""
    from PIL import Image

    rows = []
    for arm_name in (cfg.data.source_arm, cfg.data.target_arm):
        arm = get_arm(arm_name, cfg)
        goals = get_goals(cfg, arm, "train", cfg.data.dir)
        env = make_env(
            arm, goals, cfg.sim,
            horizon=cfg.sim.horizon, seed=cfg.data.seed_eval,
            init_jitter=cfg.sim.init_jitter,
            image_size=cfg.model.image_size,
            use_target_pose=cfg.model.use_target_pose,
            expert_cfg=ExpertConfig(kp=cfg.sim.kp, kw=cfg.sim.kw,
                                    dq_max=cfg.sim.dq_max, grip_dist=cfg.sim.grip_dist),
        )
        obs = env.reset(goal_index=0)
        frames = [obs.image]
        for _ in range(5):
            dq, grip, _ = env.expert_action()
            obs, _ = env.step(dq, grip)
            frames.append(obs.image)
        rows.append(np.concatenate(frames, axis=1))
    montage = np.concatenate(rows, axis=0)
    img = Image.fromarray(montage).resize(
        (montage.shape[1] * 4, montage.shape[0] * 4), Image.NEAREST
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return str(out_path)
