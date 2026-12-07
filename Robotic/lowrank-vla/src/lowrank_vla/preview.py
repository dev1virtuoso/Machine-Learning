"""Render a small preview sheet of simulator observations."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config
from .sim.embodiments import make_arm
from .sim.scene import TabletopEnv, build_goal_pool


def render_preview(cfg: Config, out_path: str | Path = "results/preview.png") -> str:
    """Save a montage of both embodiments rolling out the expert."""
    from PIL import Image

    rows = []
    for arm_name in (cfg.data.source_arm, cfg.data.target_arm):
        arm = make_arm(arm_name)
        goals = build_goal_pool(arm, n_goals=32, seed=cfg.data.seed_goal_train, cache_dir=cfg.data.dir)
        env = TabletopEnv(
            arm,
            goals,
            horizon=cfg.sim.horizon,
            seed=cfg.data.seed_eval,
            init_jitter=cfg.sim.init_jitter,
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
        (montage.shape[1] * 6, montage.shape[0] * 6), Image.NEAREST
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return str(out_path)
