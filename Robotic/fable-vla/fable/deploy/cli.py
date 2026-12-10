"""Deployment CLI: ``fable deploy | preflight | robot-check | latency-bench | ...``.

Registered by :mod:`fable.cli` so there is one ``fable`` entry point.  Everything is
imported lazily: ``fable --help`` and ``fable preflight`` must stay fast on a robot's
boot path, where torch and the full policy stack are not yet needed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import DeployConfig
from ..utils import get_logger, save_json

__all__ = ["add_deploy_commands"]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _load_deploy(args) -> DeployConfig:
    cfg = DeployConfig()
    if getattr(args, "config", None):
        cfg = DeployConfig.load(args.config)
    if getattr(args, "output_dir", None):
        cfg.output_dir = args.output_dir
    if getattr(args, "seed", None) is not None:
        cfg.seed = int(args.seed)
    if getattr(args, "device", None):
        cfg.policy.device = args.device
    if getattr(args, "overrides", None):
        cfg.apply_overrides(args.overrides)
    cfg.validate()
    if getattr(args, "tasks", None):
        pass  # handled by the caller; kept for symmetry
    return cfg


def _deploy_tasks(n: Optional[int] = None) -> List[tuple[int, str, str]]:
    """The default task stream expressed as (instruction slot, name, instruction)."""
    from ..data.spec import STREAM_TASKS

    specs = STREAM_TASKS[: int(n)] if n else STREAM_TASKS
    return [(int(s.slot), s.name, s.description or s.name) for s in specs]


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=float))


def _quiet_logger(name: str = "fable.deploy", quiet: bool = False):
    return get_logger(name, level=40 if quiet else 20)


def _ensure_engineering_safe(args) -> None:
    """Hard stop before anything can move a real arm without explicit consent."""
    cfg_hint = getattr(args, "config", "") or ""
    backend = ""
    try:
        if cfg_hint:
            backend = DeployConfig.load(cfg_hint).robot.backend
    except Exception:
        backend = ""
    if backend and backend != "mock" and not getattr(args, "i_understand_the_robot_moves", False):
        raise SystemExit(
            "Refusing to command a physical arm without explicit confirmation.\n"
            "Re-run with --i-understand-the-robot-moves after completing the safety checklist in\n"
            "docs/SAFETY.md (e-stop within reach, workspace clear, robot-check --execute passed)."
        )


# --------------------------------------------------------------------------------------
# deploy
# --------------------------------------------------------------------------------------
def cmd_deploy(args) -> int:
    from .engine import DeploymentEngine

    cfg = _load_deploy(args)
    logger = _quiet_logger("fable.deploy", getattr(args, "quiet", False))
    n_tasks = int(getattr(args, "tasks", 0) or len(_deploy_tasks()))
    tasks = _deploy_tasks(n_tasks)
    episodes = int(getattr(args, "episodes", 0) or cfg.adaptation.calibration_episodes or 2)
    eval_episodes = int(getattr(args, "eval_episodes", 0) or 2)

    engine = DeploymentEngine(cfg, logger=logger, dry_run=bool(getattr(args, "dry_run", False)))
    try:
        engine.build()
        preflight = engine.preflight()
        print(json.dumps(preflight, indent=2))
        if not preflight["ok"]:
            logger.error("preflight failed; refusing to run")
            return 2
        if getattr(args, "dry_run", False):
            logger.info("dry run: built and preflighted the stack, not commanding anything")
            return 0
        _ensure_engineering_safe(args)
        result = engine.run(tasks, episodes_per_task=episodes, eval_episodes=eval_episodes)
        print(json.dumps(result.summary, indent=2, default=float))
        print(f"\nartifacts: {result.run_dir}")
        return 0
    finally:
        engine.close()


# --------------------------------------------------------------------------------------
# preflight / doctor / robot-check
# --------------------------------------------------------------------------------------
def cmd_preflight(args) -> int:
    from .engine import DeploymentEngine

    cfg = _load_deploy(args)
    engine = DeploymentEngine(cfg)
    report = engine.preflight()
    _print_json(report)
    engine.close()
    return 0 if report["ok"] else 2


def cmd_doctor(args) -> int:
    cfg = _load_deploy(args)
    info: Dict[str, Any] = {
        "config": str(getattr(args, "config", "")),
        "config_fingerprint": cfg.fingerprint(),
        "backend": cfg.robot.backend,
        "policy": cfg.policy.kind,
        "control_hz": cfg.runtime.control_hz,
        "servo_hz": cfg.runtime.servo_hz,
        "deadline_ms": cfg.runtime.deadline_ms,
        "gate": cfg.gate.mode,
        "adaptation": cfg.adaptation.mode,
        "certificate_sketch_rank": cfg.certificate.sketch_rank,
        "python": sys.version.split()[0],
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        info["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception as exc:
        info["torch"] = f"missing: {exc}"
    try:
        import rclpy  # noqa: F401

        info["rclpy"] = "installed"
    except Exception:
        info["rclpy"] = "not installed (fine for mock backends)"
    _print_json(info)
    return 0


def cmd_robot_check(args) -> int:
    """Hardware acceptance: connect, read, limits, and (optionally) tiny motions."""
    from ..robot.base import build_backend

    cfg = _load_deploy(args)
    logger = _quiet_logger("fable.robot-check", getattr(args, "quiet", False))
    robot = build_backend(cfg.robot)
    report: Dict[str, Any] = {"backend": cfg.robot.backend, "checks": []}
    try:
        t0 = time.time()
        robot.connect()
        report["connect_s"] = round(time.time() - t0, 3)
        caps = robot.capabilities
        report["capabilities"] = {
            "name": caps.name,
            "dof": caps.dof,
            "joint_names": list(caps.joint_names),
            "control_modes": [str(m) for m in caps.control_modes],
            "update_rate_hz": caps.update_rate_hz,
            "eef_frame": caps.eef_frame,
        }
        # -- read rate / freshness -------------------------------------------------
        stamps = []
        states = []
        for _ in range(int(getattr(args, "reads", 20))):
            st = robot.read()
            stamps.append(st.timestamp_ns)
            states.append(st)
            time.sleep(float(getattr(args, "period", 0.02)))
        ages = [(time.monotonic_ns() - ts) / 1e6 for ts in stamps]
        report["read"] = {
            "n": len(stamps),
            "median_age_ms": round(float(np.median(ages)), 2),
            "max_age_ms": round(float(np.max(ages)), 2),
            "fresh": bool(max(ages) <= cfg.robot.read_timeout_ms),
        }
        # -- joint limit margin ----------------------------------------------------
        last = states[-1]
        margin = np.minimum(last.joints - caps.joint_lower, caps.joint_upper - last.joints)
        report["joint_margin_rad"] = {name: round(float(m), 4) for name, m in zip(caps.joint_names, margin)}
        report["joint_margin_ok"] = bool(np.min(margin) > 0.0)
        # -- optional motion test --------------------------------------------------
        if getattr(args, "execute", False):
            _ensure_engineering_safe(args) if cfg.robot.backend != "mock" else None
            step = float(getattr(args, "step_rad", 0.02))
            moves = []
            for idx in range(caps.dof):
                target = last.joints.copy()
                target[idx] = np.clip(
                    target[idx] + step,
                    caps.joint_lower[idx] + cfg.safety.joint_margin_rad,
                    caps.joint_upper[idx] - cfg.safety.joint_margin_rad,
                )
                from .api import ControlMode, RobotCommand

                robot.send(
                    RobotCommand(
                        timestamp_ns=time.monotonic_ns(),
                        mode=ControlMode.JOINT_POSITION,
                        joints=target,
                        velocity_scale=cfg.safety.max_joint_velocity_scale,
                        source="robot-check",
                    )
                )
                time.sleep(float(getattr(args, "step_wait", 0.5)))
                now = robot.read()
                moves.append({"joint": idx, "commanded": float(target[idx]), "reached": float(now.joints[idx])})
            report["motion"] = moves
        report["healthy"] = bool(robot.healthy)
    except Exception as exc:
        report["error"] = repr(exc)
        logger.error("robot-check failed: %s", exc)
        return 2
    finally:
        try:
            robot.close()
        except Exception:
            pass
    _print_json(report)
    ok = report.get("healthy", False) and report.get("read", {}).get("fresh", False) and report.get("joint_margin_ok", False)
    return 0 if ok else 2


# --------------------------------------------------------------------------------------
# latency-bench
# --------------------------------------------------------------------------------------
def _synthetic_certificate(dim: int, out_dim: int, rank: int, n_tasks: int = 3, seed: int = 0):
    """A certificate holding `n_tasks` synthetic task summaries (latency measurement only)."""
    from ..certify.certificate import Certificate, TaskCertificate
    from ..certify.conformal import AdaptiveConformal, ConformalState
    from ..certify.predictor import TaskStats
    from ..certify.sketch import SpectralSketch

    rng = np.random.default_rng(seed)
    tasks = []
    for t in range(n_tasks):
        U, _ = np.linalg.qr(rng.normal(size=(dim, rank)))
        lam = np.sort(rng.uniform(0.5, 1.5, size=rank))[::-1]
        trace = float(lam.sum() * 1.05)
        sketch = SpectralSketch(
            U=U.astype(np.float32), lam=lam, trace=trace, n=4096, storage_dtype="float16"
        )
        sketch = sketch.quantized() if hasattr(sketch, "quantized") else sketch
        stats = TaskStats(
            task_id=t,
            layer="head_out",
            W_ref=rng.normal(scale=1e-3, size=(out_dim, dim)).astype(np.float32),
            G=rng.normal(scale=1e-5, size=(out_dim, dim)).astype(np.float32),
            sketch=sketch,
            ref_loss=float(rng.uniform(0.02, 0.08)),
            n=4096,
        )
        tasks.append(
            TaskCertificate(
                task_id=t,
                instruction=f"synthetic-{t}",
                ref_loss=stats.ref_loss,
                budget=float(stats.ref_loss),
                stats=stats,
                created_ns=0,
                n_samples=4096,
            )
        )
    state = ConformalState(alpha=0.1, gamma=0.005, q=0.0, n=40, coverage=0.9, residuals=[], updated_ns=0, status="calibrated")
    return Certificate.build(tasks=tasks, alpha=0.1, budget_frac=1.0, gate_mode="conformal", conformal=state, now_ns=0)


def cmd_latency_bench(args) -> int:
    from .adapt.gate import AdmissionGate
    from .config import GateConfig

    dim = int(getattr(args, "dim", 4096))
    out_dim = int(getattr(args, "out_dim", 56))
    rank = int(getattr(args, "rank", 64))
    n_tasks = int(getattr(args, "n_tasks", 5))
    repeats = int(getattr(args, "repeats", 30))
    rng = np.random.default_rng(0)
    logger = _quiet_logger("fable.latency")

    cert = _synthetic_certificate(dim, out_dim, rank, n_tasks=n_tasks)
    gate = AdmissionGate(
        GateConfig(
            mode="conformal",
            budget_frac=float(getattr(args, "budget_frac", 1.0)),
            rank_ladder=[16, 8, 4, 2, 1],
            safe_projection=not bool(getattr(args, "no_projection", False)),
            safe_dims=8,
        )
    )
    gate.set_certificate(cert)
    delta = {"head_out": rng.normal(scale=1e-4, size=(out_dim, dim)).astype(np.float64)}
    for _ in range(3):  # warm-up
        gate.decide(delta, now_ns=0)
    timings = []
    for _ in range(repeats):
        out = gate.decide(delta, now_ns=0)
        timings.append(out.elapsed_ms)
    timings_arr = np.asarray(timings)
    storage = cert.storage_report()

    report: Dict[str, Any] = {
        "device": "cpu",
        "shape": {"d": dim, "m": out_dim, "sketch_rank": rank, "tasks": n_tasks},
        "gate_ms": {
            "p50": round(float(np.percentile(timings_arr, 50)), 3),
            "p95": round(float(np.percentile(timings_arr, 95)), 3),
            "p99": round(float(np.percentile(timings_arr, 99)), 3),
            "max": round(float(timings_arr.max()), 3),
            "n": int(timings_arr.size),
        },
        "accepted": bool(out.accepted),
        "utilisation": float(out.utilisation),
        "storage": storage,
    }

    if not getattr(args, "no_loop", False):
        report["control_loop"] = _sync_vs_async_experiment(args, logger)
    if not getattr(args, "no_policy", False):
        try:
            from .policy.registry import build_policy
            from .config import PolicyConfig

            policy = build_policy(
                PolicyConfig(kind="toy", feature_dim=dim, action_dim=4, chunk_size=int(getattr(args, "chunk_size", 8)), device="cpu")
            )
            from .api import Observation, RobotState

            st = RobotState(
                timestamp_ns=0,
                joints=np.zeros(7),
                joint_velocity=np.zeros(7),
                joint_effort=np.zeros(7),
                eef_position=np.zeros(3),
                eef_rotation=np.eye(3),
            )
            img = (rng.uniform(0, 255, size=(64, 64, 3))).astype(np.uint8)
            obs = Observation(images={"wrist": img}, state=st, instruction="bench")
            policy.warmup(obs)
            lat = []
            for _ in range(max(repeats // 2, 3)):
                t0 = time.perf_counter_ns()
                policy.act(obs, task_index=0)
                lat.append((time.perf_counter_ns() - t0) / 1e6)
            lat_a = np.asarray(lat)
            report["policy_forward_ms"] = {
                "p50": round(float(np.percentile(lat_a, 50)), 2),
                "p95": round(float(np.percentile(lat_a, 95)), 2),
                "note": "ToyVLAPolicy on CPU: plumbing cost, NOT VLA inference latency",
            }
        except Exception as exc:  # pragma: no cover - optional
            report["policy_forward_ms"] = {"error": repr(exc)}

    _print_json(report)
    if getattr(args, "out", None):
        save_json(report, args.out)
    return 0


def _sync_vs_async_experiment(args, logger) -> Dict[str, Any]:
    """Measure deadline misses with the gate on the control path vs in the background.

    This is the empirical answer to "can you gate at 10-50 Hz?": the deferred
    architecture keeps the servo deadline while a gate costing tens of ms runs in the
    adaptation worker; the synchronous architecture does not, and the measurement
    shows by how much.
    """
    from .adapt.gate import AdmissionGate
    from .api import Health
    from .config import DeployConfig, GateConfig
    from .ops.telemetry import NullTelemetry
    from .policy.registry import build_policy
    from ..robot.base import build_backend
    from .runtime.loop import ControlLoop
    from .runtime.swap import AdapterBank
    from ..robot.safety import SafetySupervisor

    cfg = DeployConfig().validate()
    cfg.runtime.control_hz = float(getattr(args, "control_hz", 20.0))
    cfg.runtime.servo_hz = 100.0
    cfg.runtime.max_episode_steps = int(float(args.control_hz) * float(getattr(args, "seconds", 2.0)))
    cfg.policy.kind = "toy"
    cfg.policy.action_dim = 4
    cfg.policy.chunk_size = 8
    cfg.policy.feature_dim = 256
    cfg.policy.max_action_step = 4.0   # normalised sanity bound, not metres
    cfg.robot.mock.image_size = 64
    cfg.safety.enabled = True
    robot = build_backend(cfg.robot)
    robot.connect()
    results: Dict[str, Any] = {}
    try:
        policy = build_policy(cfg.policy, robot.capabilities)
        cert = _synthetic_certificate(256, 32, 16, n_tasks=3)
        gate = AdmissionGate(GateConfig(rank_ladder=[4, 2, 1]))
        gate.set_certificate(cert)
        delta = {"head_out": np.random.default_rng(0).normal(scale=1e-4, size=(32, 256))}
        gate_ms = float(getattr(args, "gate_ms", 25.0))
        for mode in ("async", "sync"):
            cfg.runtime.sync_gate = mode == "sync"
            bank = AdapterBank()
            bank.publish(policy.export_adapter())
            supervisor = SafetySupervisor(cfg.safety, robot.capabilities)
            loop = ControlLoop(
                robot,
                policy,
                cfg,
                bank,
                supervisor,
                action_space=policy.action_space if hasattr(policy, "action_space") else None,
                telemetry=NullTelemetry(),
                gate_fn=(lambda: time.sleep(gate_ms / 1000.0)) if mode == "sync" else None,
            )
            loop.set_context(0, "bench")
            res = loop.run(max_ticks=cfg.runtime.max_episode_steps)
            lat = res.latency.to_dict() if hasattr(res, "latency") and res.latency is not None else {}
            results[mode] = {
                "ticks": int(getattr(res, "ticks", 0)),
                "missed": int(getattr(res, "ticks_missed", 0)),
                "health": str(getattr(res, "health", "")),
                "p99_tick_ms": lat.get("tick", {}).get("p99") if isinstance(lat, dict) else None,
                "control_hz": cfg.runtime.control_hz,
                "gate_ms_injected": gate_ms,
                "watchdog_ms": cfg.runtime.watchdog_ms,
                "stop_reason": str(getattr(res, "stop_reason", "")),
            }
            logger.info("control-loop mode=%s -> %s", mode, results[mode])
    finally:
        robot.close()
    misses_async = results.get("async", {}).get("missed", 0)
    misses_sync = results.get("sync", {}).get("missed", 0)
    results["verdict"] = (
        "deferred gating keeps the servo deadline; synchronous gating misses it at this cost"
        if misses_async == 0 and misses_sync > 0
        else "inconclusive at this gate cost/rate (see numbers)"
    )
    return results


# --------------------------------------------------------------------------------------
# audit / calibrate / decide-gate
# --------------------------------------------------------------------------------------
def cmd_audit(args) -> int:
    from ..certify.certificate import Certificate

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit(f"run dir not found: {run_dir}")
    summary = run_dir / "summary.json"
    payload: Dict[str, Any] = {}
    if summary.exists():
        raw = json.loads(summary.read_text())
        payload["deployment_summary"] = raw.get("summary", {})
        payload["task_audits"] = [
            {"task": t.get("name"), "audit": t.get("audit")} for t in raw.get("tasks", []) if t.get("audit")
        ]
    cert_path = args.certificate or str(run_dir / "certificate.json")
    if Path(cert_path).exists():
        cert = Certificate.load(cert_path)
        payload["certificate"] = {
            "certificate_id": cert.certificate_id,
            "status": cert.status,
            "version": cert.version,
            "alpha": cert.alpha,
            "budget_frac": cert.budget_frac,
            "n_tasks": len(cert.tasks),
            "conformal": cert.conformal.to_dict() if hasattr(cert.conformal, "to_dict") else cert.conformal,
            "drift": cert.last_drift.to_dict() if cert.last_drift is not None else None,
            "storage": cert.storage_report(),
            "integrity_ok": cert.verify(),
        }
    if not payload:
        raise SystemExit(f"nothing to audit in {run_dir}")
    _print_json(payload)
    return 0


def cmd_calibrate(args) -> int:
    """Offline conformal calibration from a run's decision log."""
    run_dir = Path(args.run_dir)
    decisions = run_dir / "decisions.jsonl"
    if not decisions.exists():
        raise SystemExit(f"no decisions.jsonl in {run_dir}")
    residuals: List[float] = []
    for line in decisions.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        for value in (rec.get("residuals") or {}).values():
            residuals.append(float(value))
    if not residuals:
        raise SystemExit("no conformal residuals recorded; run with gate.mode=conformal and enough labelled samples")
    alpha = float(getattr(args, "alpha", 0.1))
    from ..certify.conformal import SplitConformal

    q = SplitConformal(alpha=alpha).calibrate(residuals)
    report = {
        "n": len(residuals),
        "alpha": alpha,
        "q": q,
        "residual_mean": float(np.mean(residuals)),
        "residual_p90": float(np.percentile(residuals, 90)),
        "residual_max": float(np.max(residuals)),
        "note": "static split-conformal quantile for offline auditing; the deployment uses the "
        "adaptive (ACI) update online",
    }
    _print_json(report)
    if getattr(args, "out", None):
        save_json(report, args.out)
    return 0


def cmd_decide_gate(args) -> int:
    from .adapt.mode import run_gate_necessity_probe

    logger = _quiet_logger("fable.mode", getattr(args, "quiet", False))
    verdict = run_gate_necessity_probe(
        seeds=[int(s) for s in str(getattr(args, "seeds", "0,1")).split(",")],
        methods=tuple(str(getattr(args, "methods", "fable_no_gate,fable")).split(",")),
        logger=logger,
    )
    print(verdict.to_markdown())
    if getattr(args, "out", None):
        save_json(verdict.to_dict(), args.out)
    return 0


# --------------------------------------------------------------------------------------
# register
# --------------------------------------------------------------------------------------
def add_deploy_commands(sub) -> None:
    """Register the deployment subcommands on an argparse subparsers object."""

    def common(p):
        p.add_argument("--config", type=str, default="configs/deploy/mock.yaml")
        p.add_argument("--set", dest="overrides", nargs="*", default=[])
        p.add_argument("--output-dir", type=str, default=None)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--device", type=str, default=None)
        p.add_argument("--quiet", action="store_true")

    p = sub.add_parser("deploy", help="run a deployment on the configured robot (mock or OpenArm)")
    common(p)
    p.add_argument("--tasks", type=int, default=0, help="number of stream tasks (default: all)")
    p.add_argument("--episodes", type=int, default=0, help="closed-loop episodes per task")
    p.add_argument("--eval-episodes", type=int, default=2, help="episodes when re-evaluating past tasks")
    p.add_argument("--dry-run", action="store_true", help="build + preflight only, never command")
    p.add_argument("--i-understand-the-robot-moves", action="store_true", help="required for non-mock backends")
    p.set_defaults(func=cmd_deploy)

    p = sub.add_parser("preflight", help="static checks for a deployment config (no hardware)")
    common(p)
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("doctor", help="environment report")
    common(p)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("robot-check", help="hardware acceptance test (dry-run unless --execute)")
    common(p)
    p.add_argument("--execute", action="store_true", help="actually command small joint moves")
    p.add_argument("--step-rad", type=float, default=0.02)
    p.add_argument("--step-wait", type=float, default=0.5)
    p.add_argument("--reads", type=int, default=20)
    p.add_argument("--period", type=float, default=0.02)
    p.add_argument("--i-understand-the-robot-moves", action="store_true")
    p.set_defaults(func=cmd_robot_check)

    p = sub.add_parser("latency-bench", help="measure gate / policy latency and sync-vs-async deadline misses")
    p.add_argument("--dim", type=int, default=4096)
    p.add_argument("--out-dim", type=int, default=56)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--n-tasks", type=int, default=5)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--budget-frac", type=float, default=1.0)
    p.add_argument("--control-hz", type=float, default=20.0)
    p.add_argument("--gate-ms", type=float, default=25.0)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--no-projection", action="store_true")
    p.add_argument("--no-loop", action="store_true")
    p.add_argument("--no-policy", action="store_true")
    p.add_argument("--out", type=str, default=None)
    p.set_defaults(func=cmd_latency_bench)

    p = sub.add_parser("audit", help="predicted-vs-measured certificate audit for a run")
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--certificate", type=str, default=None)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("calibrate", help="offline conformal calibration from a run's decision log")
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--out", type=str, default=None)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("decide-gate", help="measure whether the gate pays for itself (sim probe)")
    p.add_argument("--seeds", type=str, default="0,1")
    p.add_argument("--methods", type=str, default="fable_no_gate,fable")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_decide_gate)
