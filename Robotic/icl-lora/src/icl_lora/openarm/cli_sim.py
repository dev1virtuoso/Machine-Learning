"""``icl-lora sim`` -- OpenArm model inspection, simulation, and adaptation.

Commands
--------
``sim info``      robot summary (joints, limits, inertial totals, model check)
``sim model``     write the generated MJCF to a file
``sim verify``    cheap end-to-end self-checks (FK/Jacobian/RNEA/adaptation)
``sim demo``      one closed-loop tracking demonstration with an adapted head
``sim adapt``     collect demos, adapt analytically, evaluate, save a checkpoint
``sim bench``     run the phase-1 experiment suite
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .adapt import adapt_head, fit_gd_lora_head, zero_adaptation
from .controller import ControllerConfig
from .demos import collect_demos, fit_base_priors
from .env import OpenArmSim, TrackingConfig, oracle_policy_for
from .evaluation import (
    EvalConfig,
    evaluate_head,
    evaluate_policy,
    oracle_rollouts,
    sample_static_poses,
    static_gravity_sag,
)
from .spec import load_arm
from .tasks import HELDOUT_TASKS, META_TRAIN_TASKS, get_task


def _add_robot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--side", default="left", choices=["left", "right"])
    parser.add_argument("--variant", default="effort", choices=["effort", "position"])
    parser.add_argument("--control-dt", type=float, default=0.01)
    parser.add_argument("--physics-dt", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=0)


# ---------------------------------------------------------------------------
# info / model
# ---------------------------------------------------------------------------


def cmd_info(args: argparse.Namespace) -> int:
    spec = load_arm(args.version, args.side)
    print(f"OpenArm {spec.version} {spec.side} arm  ({spec.key})")
    print(f"  joints {spec.n_joints}, total mass {spec.mass_total:.2f} kg")
    print()
    header = f"{'joint':>3} {'name':<26} {'range (rad)':>18} {'tau (Nm)':>9} {'qdmax':>7} {'motor':>8}"
    print(header)
    print("-" * len(header))
    for i, body in enumerate(spec.actuated):
        joint = body.joint
        print(
            f"{i + 1:>3} {joint.name:<26} [{joint.limits[0]:+.3f}, {joint.limits[1]:+.3f}]"
            f"{joint.torque_limit:>10.1f}{joint.velocity_limit:>8.2f} {joint.motor:>8}"
        )
    kp, kd = spec.suggested_gains()
    print()
    print(f"mount {np.round(spec.mount, 4)}  ee offset {np.round(spec.ee_offset, 4)}")
    print(f"home  {np.round(spec.home_q, 4)}")
    print(f"suggested PD gains: kp={np.round(kp, 1)}  kd={np.round(kd, 2)}")
    from .kinematics import ee_position

    print(f"home end-effector position: {np.round(ee_position(spec, spec.home_q), 4)}")
    from .dynamics import gravity_torque

    print(f"home gravity torque: {np.round(gravity_torque(spec, spec.home_q), 3)} N m")
    try:
        from .model import describe_model, load_model

        model = load_model(spec=spec, variant=args.variant)
        info = describe_model(model)
        print()
        print(f"MuJoCo model: nq={info['nq']} nv={info['nv']} nu={info['nu']} "
              f"nbody={info['nbody']} mass={info['total_mass']:.2f} kg")
    except Exception as exc:  # pragma: no cover - depends on optional dependency
        print(f"\nMuJoCo not available ({type(exc).__name__}: {exc}); install the 'sim' extra")
    return 0


def cmd_model(args: argparse.Namespace) -> int:
    from .model import build_mjcf, describe_model, load_model, write_mjcf

    spec = load_arm(args.version, args.side)
    path = Path(args.out)
    write_mjcf(path, spec, variant=args.variant, timestep=args.physics_dt)
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    try:
        model = load_model(spec=spec, variant=args.variant)
        print(json.dumps(describe_model(model), indent=2))
    except Exception as exc:  # pragma: no cover
        print(f"could not validate with MuJoCo: {type(exc).__name__}: {exc}")
    del build_mjcf
    return 0


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def cmd_verify(args: argparse.Namespace) -> int:
    from .dynamics import gravity_torque, inverse_dynamics, mass_matrix
    from .kinematics import ee_position, forward_kinematics, inverse_kinematics, jacobian
    from .model import load_model

    spec = load_arm(args.version, args.side)
    rng = np.random.default_rng(args.seed)
    checks: list[tuple[str, bool, str]] = []

    # 1. Forward kinematics vs MuJoCo body frames.
    model = load_model(spec=spec, variant="effort")
    import mujoco

    data = mujoco.MjData(model)
    max_fk = 0.0
    from .kinematics import body_transforms

    for _ in range(10):
        q = rng.uniform(spec.lower_limits + 0.05, spec.upper_limits - 0.05)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        transforms = body_transforms(spec, q)
        for i, body in enumerate(spec.bodies):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.name)
            max_fk = max(max_fk, float(np.abs(data.xpos[body_id] - transforms[i][:3, 3]).max()))
    checks.append(("FK matches MuJoCo body frames", max_fk < 1e-9, f"max err {max_fk:.2e} m"))

    # 2. Geometric Jacobian vs finite differences of the end-effector position.
    max_jac = 0.0
    for _ in range(5):
        q = rng.uniform(spec.lower_limits + 0.1, spec.upper_limits - 0.1)
        jac = jacobian(spec, q)[:3, :]
        eps = 1e-6
        numeric = np.zeros((3, spec.n_joints))
        for j in range(spec.n_joints):
            qp = q.copy()
            qp[j] += eps
            numeric[:, j] = (ee_position(spec, qp) - ee_position(spec, q)) / eps
        max_jac = max(max_jac, float(np.abs(jac - numeric).max()))
    checks.append(("Jacobian matches finite differences", max_jac < 1e-5, f"max err {max_jac:.2e}"))

    # 3. Inverse kinematics round trip.
    max_ik = 0.0
    for _ in range(5):
        q = rng.uniform(spec.lower_limits + 0.2, spec.upper_limits - 0.2)
        target = ee_position(spec, q)
        solution, converged, error = inverse_kinematics(spec, target, seed=spec.home_q)
        max_ik = max(max_ik, error)
    checks.append(("IK recovers reachable positions", max_ik < 1e-3, f"max err {max_ik:.2e} m"))

    # 4. Inverse dynamics vs MuJoCo's mj_rne.
    max_rne = 0.0
    for _ in range(10):
        q = rng.uniform(spec.lower_limits + 0.05, spec.upper_limits - 0.05)
        qd = rng.normal(0.0, 0.4, spec.n_joints)
        qdd = rng.normal(0.0, 0.6, spec.n_joints)
        data.qpos[:] = q
        data.qvel[:] = qd
        data.qacc[:] = 0.0
        mujoco.mj_forward(model, data)
        data.qacc[:] = qdd
        reference = np.zeros(spec.n_joints)
        mujoco.mj_rne(model, data, 1, reference)
        max_rne = max(max_rne, float(np.abs(reference - inverse_dynamics(spec, q, qd, qdd)).max()))
    checks.append(("inverse dynamics matches mj_rne", max_rne < 1e-8, f"max err {max_rne:.2e} N m"))

    # 5. Mass matrix symmetry and positive definiteness.
    q = rng.uniform(spec.lower_limits + 0.1, spec.upper_limits - 0.1)
    mass = mass_matrix(spec, q)
    sym = float(np.abs(mass - mass.T).max())
    eig_min = float(np.linalg.eigvalsh(mass).min())
    checks.append(("mass matrix symmetric positive definite", sym < 1e-10 and eig_min > 0, f"asym {sym:.1e}, eigmin {eig_min:.2e}"))

    # 6. Analytic RRR reproduces the constrained least-squares optimum.
    d_in, d_out, true_rank, n = 24, 6, 2, 400
    gen = __import__("torch").Generator().manual_seed(0)
    import torch

    h = torch.randn(n, d_in, generator=gen, dtype=torch.float64)
    w0 = 0.1 * torch.randn(d_out, d_in, generator=gen, dtype=torch.float64)
    b = torch.randn(d_out, true_rank, generator=gen, dtype=torch.float64)
    a = torch.randn(true_rank, d_in, generator=gen, dtype=torch.float64)
    delta_true = b @ a
    target = h @ (w0 + delta_true).T
    from ..lora import LinearActionHead
    from ..translation import ICLToLoRATranslator

    head = LinearActionHead(d_in, d_out, weight=w0, dtype=torch.float64)
    translator = ICLToLoRATranslator(head, rank=true_rank, ridge=1e-8, method="rrr")
    result = translator.adapt(h, target)
    residual = float(
        torch.linalg.matrix_norm((head.weight.detach() + result.delta) - (w0 + delta_true)).item()
    )
    checks.append(("RRR recovers a rank-2 target", residual < 1e-6, f"delta err {residual:.2e}"))

    # 7. Gravity compensation removes static droop.
    sim = OpenArmSim(spec, variant="effort", control_dt=0.01, physics_dt=0.002)
    poses = sample_static_poses(spec, 4, seed=1)
    with_gc = static_gravity_sag(sim, poses, gravity_compensation=True, hold_time=0.6)
    without_gc = static_gravity_sag(sim, poses, gravity_compensation=False, hold_time=0.6)
    checks.append(
        (
            "gravity compensation removes static droop",
            with_gc["mean_ee_droop"] < 0.001 and without_gc["mean_ee_droop"] > 5 * with_gc["mean_ee_droop"] + 0.001,
            f"with {with_gc['mean_ee_droop'] * 1000:.2f} mm, without {without_gc['mean_ee_droop'] * 1000:.2f} mm",
        )
    )

    print("OpenArm verification")
    print("=" * 72)
    ok = True
    for name, passed, detail in checks:
        ok &= bool(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name:42s} {detail}")
    print("=" * 72)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# demo / adapt
# ---------------------------------------------------------------------------


def _small_priors(sim, controller, args, episodes: int = 2):
    return fit_base_priors(
        sim,
        META_TRAIN_TASKS,
        n_episodes=episodes,
        seed=args.seed,
        duration=1.5,
        control_dt=args.control_dt,
        action_noise=0.05,
        initial_state_noise=0.02,
        controller=controller,
    )[0]


def _render_frames(sim, task, head, episode, config: TrackingConfig, path: Path) -> str:
    """Render a few frames of a rollout to a PNG (best effort)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .controller import JointPDController, VelocityIntegrator
    from .env import run_tracking

    result = run_tracking(
        sim,
        task,
        lambda features: head @ features,
        episode.reference,
        config=config,
        initial_q=episode.initial_q,
        record=True,
    )
    # The environment ends where the rollout ended; replay to capture frames.
    from .controller import JointPDController as PD
    from .controller import VelocityIntegrator as VI

    sim.reset(episode.initial_q)
    pd = PD(sim.spec, config.controller or ControllerConfig.default(sim.spec))
    integrator = VI(sim.spec, dt=sim.control_dt, max_velocity_scale=0.75, max_accel_scale=0.6)
    pd.reset()
    integrator.reset(sim.q)
    frames = []
    capture = {0, len(episode.reference) // 2, len(episode.reference) - 1}
    for step in range(len(episode.reference)):
        features = task.features(sim.spec, sim.q, episode.reference, step)
        action = head @ features
        qd = task.action_to_joint_velocity(sim.spec, sim.q, action)
        q_des = integrator.step(qd, dt=sim.control_dt)
        status = pd.compute(sim.q, sim.qd, q_des, integrator.qd_des, dt=sim.control_dt)
        sim.apply_torque(status.torque)
        sim.advance()
        if step in capture:
            frames.append(sim.render(width=480, height=360))
    fig, axes = plt.subplots(1, len(frames), figsize=(3.0 * len(frames), 2.4))
    for axis, frame in zip(np.atleast_1d(axes), frames):
        axis.imshow(frame)
        axis.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    del result
    return str(path)


def cmd_demo(args: argparse.Namespace) -> int:
    task = get_task(args.task)
    spec = load_arm(args.version, args.side)
    sim = OpenArmSim(spec, variant=args.variant, control_dt=args.control_dt, physics_dt=args.physics_dt)
    controller = ControllerConfig.default(spec, soft_start_time=0.0)
    tracking = TrackingConfig(controller=controller, control_dt=args.control_dt)
    print(f"task {task.key}: {task.instruction!r} ({task.kind.value}, {task.n_features} features)")
    t0 = time.perf_counter()
    heads = _small_priors(sim, controller, args)
    dataset = collect_demos(
        sim,
        task,
        args.demos,
        seed=args.seed + 11,
        duration=1.5,
        control_dt=args.control_dt,
        action_noise=0.05,
        initial_state_noise=0.02,
        controller=controller,
    )
    print(f"collected {len(dataset)} pairs from {args.demos} demonstrations in {time.perf_counter() - t0:.1f} s")
    episodes = EvalConfig(n_episodes=args.eval_episodes, duration=1.5, control_dt=args.control_dt, seed=args.seed + 3).episodes(spec)
    oracle = oracle_rollouts(sim, task, episodes, tracking=tracking)
    w0 = heads[task.kind.value]
    adapted = adapt_head(w0, dataset.features, dataset.actions, method="rrr", rank=args.rank)
    zero = evaluate_head(sim, task, w0, episodes, oracle, tracking=tracking)
    metrics = evaluate_head(sim, task, adapted.effective, episodes, oracle, tracking=tracking)
    print()
    print(f"zero-shot : EE path ADE {zero['path_ade_ee'] * 1000:7.2f} mm | joint {zero['path_ade_joint']:.4f} rad | success {zero['success_rate']:.2f}")
    print(f"analytic  : EE path ADE {metrics['path_ade_ee'] * 1000:7.2f} mm | joint {metrics['path_ade_joint']:.4f} rad | success {metrics['success_rate']:.2f}")
    print(f"rank {adapted.rank}, delta Frobenius {np.linalg.norm(adapted.delta):.3f}, adapter {adapted.adapter_bytes} bytes")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "demo_dataset.npz",
            features=dataset.features,
            actions=dataset.actions,
            task=task.key,
        )
        (out / "demo_metrics.json").write_text(
            json.dumps({"zero": zero, "adapted": metrics, "task": task.describe()}, indent=2, default=float)
        )
        print(f"wrote {out / 'demo_metrics.json'}")
        if args.render:
            path = _render_frames(sim, task, adapted.effective, episodes[0], tracking, out / "tracking.png")
            print(f"wrote {path}")
    return 0 if metrics["path_ade_ee"] <= zero["path_ade_ee"] + 1e-9 else 1


def cmd_adapt(args: argparse.Namespace) -> int:
    from ..deploy.checkpoint import check_compatibility

    task = get_task(args.task)
    spec = load_arm(args.version, args.side)
    sim = OpenArmSim(spec, variant=args.variant, control_dt=args.control_dt, physics_dt=args.physics_dt)
    controller = ControllerConfig.default(spec, soft_start_time=0.0)
    tracking = TrackingConfig(controller=controller, control_dt=args.control_dt)
    print(f"adapting to {task.key} ({task.instruction!r}) with {args.demos} demonstrations, rank {args.rank}")
    heads = _small_priors(sim, controller, args)
    dataset = collect_demos(
        sim,
        task,
        args.demos,
        seed=args.seed + 11,
        duration=1.5,
        control_dt=args.control_dt,
        action_noise=0.05,
        initial_state_noise=0.02,
        controller=controller,
    )
    w0 = heads[task.kind.value]
    adapted = adapt_head(w0, dataset.features, dataset.actions, method=args.method, rank=args.rank)
    episodes = EvalConfig(n_episodes=args.eval_episodes, duration=1.5, control_dt=args.control_dt, seed=args.seed + 3).episodes(spec)
    oracle = oracle_rollouts(sim, task, episodes, tracking=tracking)
    metrics = evaluate_head(sim, task, adapted.effective, episodes, oracle, tracking=tracking)
    from .adapt import head_to_checkpoint

    checkpoint = head_to_checkpoint(
        adapted,
        task,
        spec=spec,
        metrics={key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))},
        provenance={"command": "icl-lora sim adapt", "seed": args.seed},
    )
    path = Path(args.out)
    checkpoint.save(path)
    ok, message = check_compatibility(checkpoint, spec)
    print(f"checkpoint {path} ({path.stat().st_size} bytes), compatible={ok} ({message})")
    print(f"EE path ADE {metrics['path_ade_ee'] * 1000:.2f} mm | joint {metrics['path_ade_joint']:.4f} rad | success {metrics['success_rate']:.2f}")
    return 0 if ok else 1


def cmd_bench(args: argparse.Namespace) -> int:
    import importlib.util

    root = Path(__file__).resolve().parents[3]
    script = root / "experiments" / "run_phase1_openarm.py"
    if not script.exists():
        print(f"experiment script not found: {script}")
        return 2
    spec = importlib.util.spec_from_file_location("phase1", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    argv = ["--out", args.out, "--seed", str(args.seed)]
    if args.quick:
        argv.append("--quick")
    if args.version:
        argv += ["--version", args.version]
    return int(module.main(argv))


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``sim`` command group."""
    parser = subparsers.add_parser("sim", help="OpenArm model, simulation, and adaptation")
    sub = parser.add_subparsers(dest="sim_command", required=True)

    p = sub.add_parser("info", help="print the robot specification")
    _add_robot_args(p)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("model", help="write the generated MJCF")
    _add_robot_args(p)
    p.add_argument("--out", default="artifacts/openarm_model.xml")
    p.set_defaults(func=cmd_model)

    p = sub.add_parser("verify", help="run OpenArm self-checks")
    _add_robot_args(p)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("demo", help="closed-loop demo with an adapted head")
    _add_robot_args(p)
    p.add_argument("--task", default="joint_curl")
    p.add_argument("--demos", type=int, default=8)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=4)
    p.add_argument("--out", default="results/sim_demo")
    p.add_argument("--render", action="store_true")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("adapt", help="adapt and save a deployment checkpoint")
    _add_robot_args(p)
    p.add_argument("--task", default="joint_curl")
    p.add_argument("--demos", type=int, default=8)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--method", default="rrr", choices=["rrr", "spectral", "full"])
    p.add_argument("--eval-episodes", type=int, default=6)
    p.add_argument("--out", default="artifacts/checkpoint.npz")
    p.set_defaults(func=cmd_adapt)

    p = sub.add_parser("bench", help="run the phase-1 experiment suite")
    p.add_argument("--out", default="results/openarm")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--version", default="", choices=["", "v1", "v2"])
    p.set_defaults(func=cmd_bench)
