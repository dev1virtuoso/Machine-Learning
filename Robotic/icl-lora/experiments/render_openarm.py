#!/usr/bin/env python3
"""Render a short OpenArm tracking clip from the generated MuJoCo model.

Produces (under ``--out``, default ``results/openarm``):

* ``tracking.gif`` -- ~2 s of a rank-4 adapted policy tracking a minimum-jerk
  reference, captured from the generated OpenArm 2.0 model,
* ``fig_render.png`` -- a four-frame contact sheet of the same rollout.

This is a presentation helper; it uses the same simulator and policy code as the
experiments. It needs MuJoCo's offscreen renderer (a GL context; on headless
Linux use ``MUJOCO_GL=osmesa``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icl_lora.openarm.adapt import adapt_head  # noqa: E402
from icl_lora.openarm.controller import ControllerConfig, JointPDController, VelocityIntegrator  # noqa: E402
from icl_lora.openarm.demos import collect_demos, fit_base_priors  # noqa: E402
from icl_lora.openarm.env import OpenArmSim  # noqa: E402
from icl_lora.openarm.evaluation import EvalConfig  # noqa: E402
from icl_lora.openarm.spec import load_arm  # noqa: E402
from icl_lora.openarm.tasks import META_TRAIN_TASKS, get_task  # noqa: E402
from icl_lora.utils import ensure_dir, json_dump  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/openarm")
    parser.add_argument("--task", default="joint_curl")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--demos", type=int, default=6)
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("--stride", type=int, default=3, help="capture every N control steps")
    parser.add_argument("--width", type=int, default=420)
    parser.add_argument("--height", type=int, default=320)
    args = parser.parse_args(argv)

    out = ensure_dir(args.out)
    spec = load_arm("v2", "left")
    task = get_task(args.task)
    sim = OpenArmSim(spec, variant="effort", control_dt=0.01, physics_dt=0.002)
    controller = ControllerConfig.default(spec, soft_start_time=0.0)
    heads, _ = fit_base_priors(
        sim,
        META_TRAIN_TASKS,
        n_episodes=2,
        seed=0,
        duration=1.5,
        control_dt=0.01,
        action_noise=0.05,
        initial_state_noise=0.02,
        controller=controller,
    )
    dataset = collect_demos(
        sim,
        task,
        args.demos,
        seed=11,
        duration=args.duration,
        control_dt=0.01,
        action_noise=0.05,
        initial_state_noise=0.02,
        controller=controller,
    )
    adapted = adapt_head(heads[task.kind.value], dataset.features, dataset.actions, method="rrr", rank=args.rank)
    weight = adapted.effective
    episode = EvalConfig(n_episodes=1, duration=args.duration, control_dt=0.01, seed=7).episodes(spec)[0]
    reference = episode.reference

    sim.reset(episode.initial_q)
    pd = JointPDController(spec, controller)
    integrator = VelocityIntegrator(spec, dt=sim.control_dt, max_velocity_scale=0.75, max_accel_scale=0.6)
    pd.reset()
    integrator.reset(sim.q)
    frames = []
    for step in range(len(reference)):
        features = task.features(spec, sim.q, reference, step)
        action = weight @ features
        joint_velocity = task.action_to_joint_velocity(spec, sim.q, action)
        q_des = integrator.step(joint_velocity, dt=sim.control_dt)
        status = pd.compute(sim.q, sim.qd, q_des, integrator.qd_des, dt=sim.control_dt)
        sim.apply_torque(status.torque)
        sim.advance()
        if step % max(1, args.stride) == 0:
            frames.append(
                sim.render(
                    width=args.width,
                    height=args.height,
                    camera="overview",
                    lookat=(0.20, 0.15, 0.62),
                    distance=0.90,
                    azimuth=122.0,
                    elevation=-11.0,
                )
            )
    print(f"captured {len(frames)} frames ({frames[0].shape})")

    # Animated GIF (PIL is a matplotlib dependency, so it is always available).
    from PIL import Image

    gif_path = out / "tracking.gif"
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=45,
        loop=0,
        optimize=True,
    )
    print(f"wrote {gif_path} ({gif_path.stat().st_size / 1e3:.0f} kB)")

    # Contact sheet.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = np.linspace(0, len(frames) - 1, 4).round().astype(int)
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.4))
    for axis, index in zip(axes, indices):
        axis.imshow(frames[index])
        axis.axis("off")
    fig.suptitle(f"OpenArm 2.0 (left), analytic rank-{args.rank} policy tracking {task.key}", fontsize=10)
    fig.tight_layout()
    sheet_path = out / "fig_render.png"
    fig.savefig(sheet_path, dpi=150)
    plt.close(fig)
    print(f"wrote {sheet_path}")
    json_dump(
        {
            "task": task.key,
            "rank": args.rank,
            "frames": len(frames),
            "gif": str(gif_path),
            "figure": str(sheet_path),
            "note": "generated OpenArm model with primitive geometry proxies",
        },
        out / "media.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
