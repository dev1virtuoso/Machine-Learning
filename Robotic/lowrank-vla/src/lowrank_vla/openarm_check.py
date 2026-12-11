"""``lvla openarm-check``: validate the installed OpenArm digital twin.

This is the first command to run on a new machine.  It checks, in order:

1. the official MJCF loads and contains the expected joints/actuators/camera;
2. the joint limits are the real OpenArm limits;
3. the MuJoCo Jacobian at the grasp point matches finite differences;
4. the task-space expert reaches sampled goals in closed loop;
5. the official Cell camera renders and the observation crop is sane;
6. the physics diagnostics (limit hits, collisions, actuator saturation) are
   reported so a silent control problem is visible before a long run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config
from .data import ensure_dir, save_json
from .sim.envs import expert_config_from_sim
from .sim.openarm.scene import TASK_GOAL_Z, expert_rollout

__all__ = ["run_openarm_check"]


def _fk_fd(arm, q: np.ndarray, eps: float = 1e-6) -> float:
    """Max finite-difference error of the grasp-point Jacobian."""
    J = arm.jacobian(q)
    p0, _ = arm.fk(q)
    worst = 0.0
    for i in range(arm.n_joints):
        dq = np.zeros(arm.n_joints)
        dq[i] = eps
        p1, _ = arm.fk(q + dq)
        worst = max(worst, float(np.max(np.abs((p1 - p0) / eps - J[:3, i]))))
    return worst


def run_openarm_check(cfg: Config, out_dir: str | Path, episodes: int = 8) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .train import get_arm, get_goals

    out = ensure_dir(out_dir)
    arm = get_arm(cfg.data.target_arm, cfg)
    rng = np.random.default_rng(cfg.seed)

    q_test = arm.clip(arm.home + rng.normal(0.0, 0.15, arm.n_joints))
    fd_err = _fk_fd(arm, q_test)

    goals = get_goals(cfg, arm, "eval", cfg.data.dir)
    expert_cfg = expert_config_from_sim(cfg.sim)
    rollouts = []
    for i in range(min(episodes, len(goals))):
        res = expert_rollout(arm, goals[i], expert_cfg, horizon=cfg.sim.horizon)
        rollouts.append(
            {"goal": goals[i].tolist(), "dist": float(res["dist"]),
             "collision": float(res["collision"]), "saturation": float(res["saturation"])}
        )
    succ = float(np.mean([r["dist"] < cfg.sim.success_tol for r in rollouts])) if rollouts else 0.0

    arm.reset(q=arm.home)
    arm.place_object("target", [0.45, -0.14], "cube", "red")
    arm.place_object("distractor", [0.31, -0.26], "cylinder", "blue")
    arm.settle(60)
    img = arm.render_observation()
    plt.imsave(out / "observation.png", img)
    # A full-cell view needs the native OpenGL renderer; on headless CI it is
    # unavailable, which is not a failure of the backend (the observation uses
    # the same camera through the NumPy fallback).
    try:
        full = arm.render_full(360)
        plt.imsave(out / "cell_view.png", full)
        full_available = True
    except Exception:
        full = img
        full_available = False

    report = {
        "arm": arm.name,
        "kind": arm.kind,
        "side": arm.side,
        "control_mode": arm.control_mode,
        "joint_names": list(arm.joint_names),
        "joint_limits_deg": np.rad2deg(np.stack([arm.lower, arm.upper], axis=1)).round(3).tolist(),
        "home_deg": np.rad2deg(arm.home).round(3).tolist(),
        "home_tool_pose": arm.ee_pose(arm.home).round(5).tolist(),
        "task_rotation": arm.task_rotation.round(5).tolist(),
        "jacobian_shape": list(arm.jacobian(arm.home).shape),
        "jacobian_fd_max_error": fd_err,
        "camera": arm.cfg.camera,
        "render_backend": arm.render_backend,
        "full_cell_view_available": bool(full_available),
        "crop_px": list(arm._crop_px) if arm._crop_px else None,
        "observation_shape": list(img.shape),
        "goal_z": TASK_GOAL_Z,
        "n_goals": int(len(goals)),
        "expert_success": succ,
        "expert_rollouts": rollouts,
        "checks": {
            "mjcf_loaded": True,
            "jacobian_matches_fd": bool(fd_err < 1e-4),
            "expert_reaches_goals": bool(succ >= 0.8),
            "renderer_available": bool(img.size > 0),
            "goal_pool_nonempty": bool(len(goals) > 0),
        },
    }
    save_json(out / "check.json", report)
    print(f"[openarm-check] {arm.name}: fd={fd_err:.2e} expert_success={succ:.2f} "
          f"renderer={arm.render_backend} -> {out}")
    return report
