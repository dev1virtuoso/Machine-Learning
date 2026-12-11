"""``icl-lora deploy`` command line: run, doctor, calibrate, replay, info.

The module is usable two ways:

    python -m icl_lora.deploy.cli_deploy run --config configs/runtime_mock.yaml

and, once the lead registers it in :mod:`icl_lora.cli`::

    from .deploy.cli_deploy import register
    register(subparsers)          # adds the `deploy` command

Every subcommand returns an integer exit code: ``0`` means success, non-zero
means the run failed, the preflight found a FAIL, or the calibration failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from ..openarm.spec import load_arm
from ..openarm.tasks import CARTESIAN_TASKS, JOINT_TASKS, ControlTask
from .calibrate import CalibrationConfig, format_calibration, run_calibration
from .checkpoint import FeatureConfig, save_checkpoint
from .config import DeployConfig, load_config
from .doctor import run_doctor
from .log import format_report, load_episode, load_run_metadata, summarize
from .runtime import ControlRuntime

_DEFAULT_CHECKPOINT_TASK = "joint_direct"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load(args: argparse.Namespace) -> DeployConfig:
    config = load_config(args.config)
    if getattr(args, "checkpoint", None):
        config.checkpoint = str(args.checkpoint)
    return config


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _summary_spec(spec) -> dict:
    return {
        "spec": spec.key,
        "joint_names": list(spec.joint_names),
        "lower_limits": spec.lower_limits.tolist(),
        "upper_limits": spec.upper_limits.tolist(),
        "velocity_limits": spec.velocity_limits.tolist(),
        "torque_limits": spec.torque_limits.tolist(),
        "home_q": np.asarray(spec.home_q, dtype=float).tolist(),
        "mass_total": spec.mass_total,
    }


def _apply_run_overrides(config: DeployConfig, args: argparse.Namespace) -> DeployConfig:
    if getattr(args, "out", None):
        config.runtime.log_dir = str(args.out)
    if getattr(args, "seed", None) is not None:
        if "seed" not in config.backend.options and config.backend.type != "mock":
            raise SystemExit(
                f"--seed is only meaningful for the mock backend (backend is {config.backend.type!r})"
            )
        config.backend.options["seed"] = int(args.seed)
    if getattr(args, "render_every", None) is not None:
        if config.backend.type != "mujoco":
            raise SystemExit("--render-every requires the mujoco backend")
        config.backend.options["render_every"] = int(args.render_every)
    return config


def _cmd_run(args: argparse.Namespace) -> int:
    config = _apply_run_overrides(_load(args), args)
    spec = config.build_spec()
    config.validate(spec)

    if args.dry_run:
        print("resolved deployment configuration (dry run; backend not connected)")
        print(json.dumps(config.to_dict(), indent=2, sort_keys=True, default=str))
        report = run_doctor(config, spec=spec, dry_run=True)
        print()
        print(report.format())
        return report.exit_code

    backend = config.build_backend(spec)
    policy = config.build_policy(spec)
    reference = config.build_reference(spec)
    runtime = ControlRuntime(config, spec, backend, policy, reference)
    result = runtime.run(duration_s=args.duration, run_name=args.run_name)

    if args.record:
        if not hasattr(backend, "save_video"):
            print("warning: --record is only supported by the mujoco backend", file=sys.stderr)
        else:
            try:
                path = backend.save_video(args.record)
                print(f"recording: {path}")
            except Exception as exc:  # pragma: no cover - optional dependency
                print(f"warning: could not write the recording: {exc}", file=sys.stderr)

    print()
    print("\n".join(result.summary_lines()))
    if args.json:
        _print_json(result.to_dict())
    return result.exit_code


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = _load(args)
    report = run_doctor(config, dry_run=args.dry_run)
    print(report.format())
    if args.json:
        _print_json(report.to_dict())
    return report.exit_code


def _cmd_calibrate(args: argparse.Namespace) -> int:
    config = _load(args)
    spec = config.build_spec()
    config.validate(spec)
    backend = config.build_backend(spec)
    calibrate_config = CalibrationConfig(
        safety=config.safety,
        controller=config.controller.build(spec),
        rate_hz=float(config.runtime.rate_hz),
        real_time=None,
    )
    poses = None
    if args.poses is not None:
        count = max(1, int(args.poses))
        from .calibrate import _default_poses

        base = _default_poses(spec)
        poses = (base * ((count // len(base)) + 1))[:count]
    output = Path(args.out) if args.out else Path(config.runtime.log_dir) / "calibration"
    result = run_calibration(
        backend,
        spec,
        config=calibrate_config,
        poses=poses,
        amplitude=float(args.amplitude),
        procedures=tuple(args.procedures),
        output_path=output,
    )
    print(format_calibration(result))
    if args.json:
        _print_json(result)
    return 0 if result["verdict"] != "fail" else 1


def _cmd_replay(args: argparse.Namespace) -> int:
    log_path = args.log or getattr(args, "log_option", None)
    if not log_path:
        print("error: a log path is required (positional or --log)")
        return 2
    episode = load_episode(log_path)
    metrics = summarize(episode)
    meta = episode.meta or load_run_metadata(log_path)
    print(format_report(metrics, meta))
    timing = meta.get("timing") or {}
    if timing:
        print(
            f"timing       : {timing.get('cycles', '?')} cycles, "
            f"mean jitter {timing.get('mean_jitter_ms', float('nan')):.3f} ms, "
            f"max {timing.get('max_jitter_ms', float('nan')):.3f} ms, "
            f"overruns {timing.get('overruns', '?')}"
        )
    checkpoint = meta.get("checkpoint") or {}
    if checkpoint:
        print(
            f"checkpoint   : {checkpoint.get('path')} "
            f"sha256 {str(checkpoint.get('sha256', ''))[:16]}..."
        )
    if args.json:
        _print_json({"metrics": metrics, "meta": meta})
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    if args.config:
        config = _load(args)
        spec = config.build_spec()
        print("configuration")
        print(json.dumps(config.to_dict(), indent=2, sort_keys=True, default=str))
        backend = None
        try:
            backend = config.build_backend(spec)
        except Exception as exc:
            print(f"backend: could not be built: {exc}")
        if backend is not None:
            print("backend")
            print(json.dumps(backend.describe(), indent=2, sort_keys=True, default=str))
            try:
                backend.connect()
                state = backend.read()
                print(f"first state q = {np.round(state.q, 4).tolist()}")
            except Exception as exc:
                print(f"backend: not connectable: {exc}")
            finally:
                try:
                    backend.disconnect()
                except Exception:
                    pass
    else:
        spec = load_arm("v2", "left")
        if not args.checkpoint and not args.config:
            print("(no --config given; describing the default arm)")
    print("model")
    print(json.dumps(_summary_spec(spec), indent=2, sort_keys=True))
    if args.checkpoint:
        from .checkpoint import AdapterCheckpoint

        path = Path(args.checkpoint)
        if not path.exists():
            print(f"checkpoint: {path} does not exist")
            return 1
        checkpoint = AdapterCheckpoint.load(path)
        info = {
            "path": str(path),
            "n_actions": checkpoint.n_actions,
            "n_features": checkpoint.n_features,
            "rank": checkpoint.rank,
            "delta_fro": checkpoint.delta_fro,
            "feature": checkpoint.feature.to_dict(),
            "robot": checkpoint.meta.get("robot", {}),
            "task": checkpoint.meta.get("task", {}),
        }
        print("checkpoint")
        print(json.dumps(info, indent=2, sort_keys=True, default=str))
    return 0


def _task_from_key(key: str) -> ControlTask:
    for task in (*JOINT_TASKS, *CARTESIAN_TASKS):
        if task.key == key:
            return task
    available = [task.key for task in (*JOINT_TASKS, *CARTESIAN_TASKS)]
    raise SystemExit(f"unknown task {key!r}; available: {available}")


def _cmd_checkpoint(args: argparse.Namespace) -> int:
    """Create a deployment checkpoint (synthetic head; dev/CI convenience)."""
    if args.config:
        spec = load_config(args.config).build_spec()
    else:
        spec = load_arm(args.version, args.side)
    task = _task_from_key(args.task)
    head = task.oracle_head()
    if args.random_delta:
        rng = np.random.default_rng(int(args.seed))
        delta = rng.normal(scale=float(args.random_delta), size=head.shape)
    else:
        delta = np.zeros_like(head)
    feature = FeatureConfig(
        kind=task.kind.value,
        error_scale=np.asarray(task.error_scale, dtype=float),
        velocity_scale=np.asarray(task.velocity_scale, dtype=float),
        include_bias=True,
    )
    path = save_checkpoint(
        args.out,
        head_w0=head,
        delta=delta,
        feature=feature,
        spec=spec,
        task=task.describe(),
        metrics={"synthetic": True},
        method="oracle" if not args.random_delta else "random-delta",
        rank=int(np.linalg.matrix_rank(delta)) if args.random_delta else 0,
    )
    print(f"wrote {path} ({task.key} head, spec {spec.key}, {head.shape[0]} actions)")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _add_run_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        "run",
        help="run one deployment episode",
        description="Run the safety-gated control loop on the configured backend.",
    )
    parser.add_argument("--config", required=True, help="deployment YAML file")
    parser.add_argument("--checkpoint", help="override the checkpoint path from the config")
    parser.add_argument("--duration", type=float, help="override runtime.duration_s")
    parser.add_argument("--out", help="override runtime.log_dir (run directories are created under it)")
    parser.add_argument("--run-name", default="", help="prefix for the run directory name")
    parser.add_argument("--seed", type=int, help="mock backend seed override")
    parser.add_argument("--dry-run", action="store_true", help="validate and print the configuration, do not connect")
    parser.add_argument("--render-every", type=int, help="mujoco: capture an RGB frame every N cycles")
    parser.add_argument("--record", help="mujoco: output MP4/GIF path (or PNG directory) for captured frames")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.set_defaults(func=_cmd_run)
    return parser


def _add_doctor_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        "doctor",
        help="run preflight checks",
        description="Check config, arm spec, gains, checkpoint, backend, and gravity model.",
    )
    parser.add_argument("--config", required=True, help="deployment YAML file")
    parser.add_argument("--checkpoint", help="override the checkpoint path from the config")
    parser.add_argument("--dry-run", action="store_true", help="skip all connection checks")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.set_defaults(func=_cmd_doctor)
    return parser


def _add_calibrate_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        "calibrate",
        help="run the commissioning procedures",
        description="Joint mapping, gravity model, joint signs, and home offset, safety-gated.",
    )
    parser.add_argument("--config", required=True, help="deployment YAML file")
    parser.add_argument("--checkpoint", help="override the checkpoint path (unused by calibration)")
    parser.add_argument("--out", help="output directory for calibration.json")
    parser.add_argument("--poses", type=int, help="number of static poses for the gravity check (default 3)")
    parser.add_argument("--amplitude", type=float, default=0.05, help="joint-sign test amplitude in rad")
    parser.add_argument(
        "--procedures",
        nargs="+",
        default=["mapping", "gravity", "signs", "home_offset"],
        choices=["mapping", "gravity", "signs", "home_offset"],
        help="subset of procedures to run, in order",
    )
    parser.add_argument("--json", action="store_true", help="print the calibration JSON")
    parser.set_defaults(func=_cmd_calibrate)
    return parser


def _add_replay_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        "replay",
        help="recompute metrics from a run log",
        description="Load episode.npz + run.json and print a tracking/timing report.",
    )
    parser.add_argument(
        "log",
        nargs="?",
        default=None,
        help="run directory or episode.npz file (or use --log)",
    )
    parser.add_argument("--log", dest="log_option", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help="print metrics as JSON")
    parser.set_defaults(func=_cmd_replay)
    return parser


def _add_info_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        "info",
        help="print model/config/checkpoint information",
        description="Inspect the arm model, the resolved configuration, and a checkpoint.",
    )
    parser.add_argument("--config", help="deployment YAML file (optional)")
    parser.add_argument("--checkpoint", help="checkpoint to describe")
    parser.set_defaults(func=_cmd_info)
    return parser


def _add_checkpoint_parser(sub) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        "checkpoint",
        help="create a synthetic deployment checkpoint (dev/CI)",
        description=(
            "Write a checkpoint whose frozen head is a built-in task's exact linear law. "
            "This is a development/CI convenience, not a training run."
        ),
    )
    parser.add_argument("--out", required=True, help="output .npz path")
    parser.add_argument("--config", help="take the arm spec from a deployment YAML")
    parser.add_argument("--version", default="v2", choices=["v1", "v2"])
    parser.add_argument("--side", default="left", choices=["left", "right"])
    parser.add_argument("--task", default=_DEFAULT_CHECKPOINT_TASK, help="built-in task key")
    parser.add_argument("--random-delta", type=float, metavar="SIGMA", help="add a random LoRA delta")
    parser.add_argument("--seed", type=int, default=0)
    parser.set_defaults(func=_cmd_checkpoint)
    return parser


def _populate(subparsers, prefix: str = "deploy") -> argparse.ArgumentParser:
    """Add the deploy subcommands and return the deploy parser itself."""
    parser = subparsers.add_parser(
        name=prefix,
        help="deploy an adapted OpenArm controller",
        description=(
            "Run, preflight, calibrate, replay, or inspect an OpenArm deployment. "
            "Use the mock backend for CI, mujoco for a dry run, ros2 for the arm."
        ),
    )
    nested = parser.add_subparsers(dest="deploy_command", required=True)
    _add_run_parser(nested)
    _add_doctor_parser(nested)
    _add_calibrate_parser(nested)
    _add_replay_parser(nested)
    _add_info_parser(nested)
    _add_checkpoint_parser(nested)
    parser.set_defaults(func=lambda _args: parser.print_help() or 0)
    return parser


def register(subparsers, *, name: str = "deploy") -> argparse.ArgumentParser:
    """Register the ``deploy`` command on an existing subparsers object.

    This is the integration hook for :mod:`icl_lora.cli`::

        from .deploy.cli_deploy import register
        register(sub)
    """
    return _populate(subparsers, name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m icl_lora.deploy.cli_deploy",
        description="OpenArm deployment CLI (run / doctor / calibrate / replay / info).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_run_parser(sub)
    _add_doctor_parser(sub)
    _add_calibrate_parser(sub)
    _add_replay_parser(sub)
    _add_info_parser(sub)
    _add_checkpoint_parser(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
