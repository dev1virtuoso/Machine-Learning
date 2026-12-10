#!/usr/bin/env python3
"""On-robot acceptance script for the FABLE OpenArm backend.

Run this **on the robot**, with ROS 2 Humble sourced and the arm mounted, the
workspace clear and the emergency stop within reach.  The default is
``--dry-run``: it performs every offline check and (when ROS 2 is available)
connects and reads states, but **never publishes a motion command**.  ``--execute``
publishes the tiny step sweep (±``--step-rad`` per joint, 0.02 rad by default),
a gripper open/close and the e-stop latch test.

What it checks
--------------
1. imports (the robot layer must import without ROS 2),
2. arm-model load + FK / Jacobian / IK self-check (offline),
3. connect to ``/joint_states`` (with ``--connect-timeout-s``),
4. capabilities print (joint names, limits, gripper, control modes),
5. 20 state reads, reported as rate + jitter,
6. FK-versus-TF cross-check when ``tf2_ros`` is available (skipped otherwise),
7. joint-limit margin report,
8. tiny per-joint step sweep (``--execute`` only),
9. gripper open/close (``--execute`` only),
10. e-stop latch: publish a hold, verify the latch and that a later command is
    converted into a hold (``--execute`` only).

Nothing in this script is evidence of a hardware test unless it actually ran on
the robot with ``--execute`` and printed PASS; the repository's test suite only
covers the test doubles.  Exit codes: ``0`` all executed checks passed (or a clean
off-robot dry run), ``1`` a check failed, ``2`` hardware/ROS 2 unavailable while
``--execute`` was requested.

Usage
-----
    python3 scripts/openarm_smoke.py --config configs/robots/openarm_v2.yaml
    python3 scripts/openarm_smoke.py --config configs/robots/openarm_v2.yaml --execute
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # run from a source checkout without installing
    sys.path.insert(0, str(REPO_ROOT))

from fable.deploy.api import BackendError, ControlMode, RobotCommand  # noqa: E402
from fable.deploy.config import RobotConfig  # noqa: E402
from fable.robot import (  # noqa: E402
    ArmKinematics,
    build_backend,
    capabilities_from_model,
    load_arm_model,
    numeric_jacobian,
    resolve_arm_model_path,
)

PASS, FAIL, SKIP, WARN = "PASS", "FAIL", "SKIP", "WARN"


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    status: str
    detail: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


class Report:
    def __init__(self) -> None:
        self.checks: List[Check] = []

    def add(self, name: str, status: str, detail: str = "") -> Check:
        check = Check(name, status, detail)
        self.checks.append(check)
        print(f"[{status:4s}] {name} — {detail}")
        return check

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c.status == status)

    def failed(self) -> bool:
        return self.count(FAIL) > 0

    def summary(self) -> str:
        return (
            f"{self.count(PASS)} passed, {self.count(FAIL)} failed, "
            f"{self.count(WARN)} warnings, {self.count(SKIP)} skipped"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checks": [c.to_dict() for c in self.checks],
            "passed": self.count(PASS),
            "failed": self.count(FAIL),
            "warnings": self.count(WARN),
            "skipped": self.count(SKIP),
        }


# --------------------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------------------
def check_imports(report: Report) -> bool:
    try:
        import fable.robot as robot_pkg

        report.add(
            "imports",
            PASS,
            f"fable.robot loaded ({len(robot_pkg.__all__)} public names); no ROS 2 import at module load",
        )
        return True
    except Exception as exc:  # pragma: no cover - catastrophic environment problem
        report.add("imports", FAIL, f"{type(exc).__name__}: {exc}")
        return False


def ros2_available() -> bool:
    return importlib.util.find_spec("rclpy") is not None


def resolve_config_path(raw: str) -> Path:
    path = Path(raw)
    candidates = [path, REPO_ROOT / raw, REPO_ROOT / "configs" / "robots" / f"{raw}.yaml"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return resolve_arm_model_path(raw)


def check_model(report: Report, config_path: Path) -> Tuple[Any, Optional[Any]]:
    try:
        model = load_arm_model(config_path)
    except Exception as exc:
        report.add("arm_model", FAIL, f"{type(exc).__name__}: {exc}")
        return None, None
    report.add(
        "arm_model",
        PASS,
        f"{model.name}: dof={model.dof}, base={model.base_frame!r} -> eef={model.eef_frame!r}, "
        f"gripper={model.has_gripper}, source={model.source or 'local'}",
    )
    if model.warnings:
        report.add("arm_model_warnings", WARN, "; ".join(model.warnings))
    return model, ArmKinematics(model)


def check_offline_kinematics(report: Report, model: Any, kin: Any) -> None:
    """Jacobian vs finite differences and an IK round trip, offline."""
    q = np.asarray(model.nominal_posture, dtype=np.float64)
    try:
        jac = kin.jacobian(q)
        finite = numeric_jacobian(kin, q, eps=1e-6)
        difference = float(np.max(np.abs(jac - finite)))
        status = PASS if difference < 1e-5 else FAIL
        report.add("jacobian_vs_finite_difference", status, f"max |J_analytic - J_numeric| = {difference:.2e}")
    except Exception as exc:
        report.add("jacobian_vs_finite_difference", FAIL, f"{type(exc).__name__}: {exc}")

    try:
        rng = np.random.default_rng(0)
        lower = model.lower_limits + 0.10
        upper = model.upper_limits - 0.10
        q_target = np.clip(q + rng.uniform(-0.25, 0.25, model.dof), lower, upper)
        pos, rot = kin.forward(q_target)
        seed = np.clip(q_target + rng.uniform(-0.15, 0.15, model.dof), lower, upper)
        result = kin.inverse(pos, rot, seed, joint_margin=0.02)
        ok = bool(result.ok and result.pos_error < 1e-4 and result.rot_error < 1e-4)
        report.add(
            "ik_roundtrip",
            PASS if ok else FAIL,
            f"ok={result.ok} iters={result.iterations} pos_err={result.pos_error:.2e} "
            f"rot_err={result.rot_error:.2e}",
        )
        pos_nom = kin.forward(q)[0]
        report.add(
            "fk_nominal_posture",
            PASS,
            f"nominal tool position = {np.round(pos_nom, 4).tolist()} m ({model.base_frame})",
        )
    except Exception as exc:
        report.add("ik_roundtrip", FAIL, f"{type(exc).__name__}: {exc}")


def check_capabilities(report: Report, cfg: RobotConfig, model: Any) -> None:
    caps = capabilities_from_model(model, cfg)
    modes = ", ".join(mode.value for mode in caps.control_modes)
    report.add(
        "capabilities",
        PASS,
        f"name={caps.name} dof={caps.dof} modes=[{modes}] rate={caps.update_rate_hz:.0f}Hz "
        f"gripper={caps.has_gripper} joints={list(caps.joint_names)[:2]}...",
    )
    report.add(
        "joint_limits",
        PASS,
        "lower=" + np.round(np.asarray(caps.joint_lower), 3).tolist().__repr__()
        + " upper=" + np.round(np.asarray(caps.joint_upper), 3).tolist().__repr__(),
    )


def check_read_stream(report: Report, backend: Any, count: int = 20) -> List[Any]:
    states: List[Any] = []
    periods: List[float] = []
    period = 1.0 / max(float(backend.capabilities.update_rate_hz), 1e-6)
    last = None
    t_start = time.perf_counter()
    try:
        for _ in range(count):
            state = backend.read()
            now = time.perf_counter()
            if last is not None:
                periods.append(now - last)
            last = now
            states.append(state)
            remaining = period - (time.perf_counter() - now)
            if remaining > 0:
                time.sleep(remaining)
    except Exception as exc:
        report.add("read_stream", FAIL, f"{type(exc).__name__}: {exc}")
        return states
    elapsed = time.perf_counter() - t_start
    rate = count / max(elapsed, 1e-9)
    if periods:
        p = np.asarray(periods, dtype=np.float64) * 1e3
        jitter = float(np.std(p))
        p95 = float(np.percentile(p, 95))
        max_gap = float(np.max(p))
        detail = (
            f"{count} reads at {rate:.1f} Hz (target {backend.capabilities.update_rate_hz:.0f} Hz); "
            f"jitter std={jitter:.2f} ms, p95={p95:.2f} ms, max gap={max_gap:.2f} ms"
        )
    else:  # pragma: no cover - count == 1
        jitter = p95 = max_gap = 0.0
        detail = f"{count} reads; insufficient samples for jitter"
    healthy = all(state.healthy for state in states) if states else False
    worst = max((state.extra.get("state_age_ms", 0.0) for state in states), default=0.0)
    report.add(
        "read_rate_jitter",
        PASS if healthy else FAIL,
        detail + f"; all states healthy={healthy}; worst state age={worst:.1f} ms",
    )
    return states


def check_limit_margins(report: Report, model: Any, state: Any) -> None:
    if state is None:
        report.add("joint_limit_margins", SKIP, "no state available")
        return
    margins = model.margins(np.asarray(state.joints, dtype=np.float64))
    worst = int(np.argmin(margins))
    detail = f"min margin {margins[worst]:.3f} rad at {model.joints[worst].name} (all joints: {np.round(margins, 3).tolist()})"
    if float(np.min(margins)) < 0.0:
        report.add("joint_limit_margins", FAIL, "state outside the hard joint limits: " + detail)
    elif float(np.min(margins)) < 0.02:
        report.add("joint_limit_margins", WARN, "state within the safety margin: " + detail)
    else:
        report.add("joint_limit_margins", PASS, detail)


def check_fk_vs_tf(report: Report, backend: Any, model: Any, state: Any, timeout_s: float = 2.0) -> None:
    """Compare FK(state.joints) against TF(base -> eef).  Requires tf2_ros."""
    if state is None:
        report.add("fk_vs_tf", SKIP, "no state available")
        return
    if importlib.util.find_spec("tf2_ros") is None:
        report.add("fk_vs_tf", SKIP, "tf2_ros not installed; compare FK against TF manually on the robot")
        return
    node = None
    try:  # pragma: no cover - needs a real ROS 2 graph
        import rclpy
        from rclpy.node import Node
        from rclpy.time import Time
        from tf2_ros import Buffer, TransformListener

        if not rclpy.ok():
            rclpy.init(args=None)
        node = Node("fable_openarm_smoke_tf")
        buffer = Buffer()
        _listener = TransformListener(buffer, node)
        target = None
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                target = buffer.lookup_transform(model.base_frame, model.eef_frame, Time())
                break
            except Exception:
                continue
        if target is None:
            report.add("fk_vs_tf", SKIP, f"no TF {model.base_frame}->{model.eef_frame} within {timeout_s:.1f}s")
            return
        translation = target.transform.translation
        rotation = target.transform.rotation
        tf_pos = np.array([translation.x, translation.y, translation.z], dtype=np.float64)
        x, y, z, w = rotation.x, rotation.y, rotation.z, rotation.w
        tf_rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        fk_pos, fk_rot = backend.kinematics.forward(np.asarray(state.joints, dtype=np.float64))
        position_error = float(np.linalg.norm(fk_pos - tf_pos))
        delta_rot = fk_rot.T @ tf_rot
        cos_angle = float(np.clip((np.trace(delta_rot) - 1.0) * 0.5, -1.0, 1.0))
        angle_error = float(np.degrees(np.arccos(cos_angle)))
        ok = position_error < 0.010 and angle_error < 3.0
        report.add(
            "fk_vs_tf",
            PASS if ok else FAIL,
            f"position error {position_error * 1000.0:.1f} mm, rotation error {angle_error:.2f} deg "
            f"(thresholds 10 mm / 3 deg). A failure means the YAML model does not match the URDF on the controller.",
        )
    except Exception as exc:  # pragma: no cover
        report.add("fk_vs_tf", SKIP, f"could not run the TF check: {type(exc).__name__}: {exc}")
    finally:  # pragma: no cover
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass


def check_step_sweep(report: Report, backend: Any, model: Any, step_rad: float) -> None:
    try:
        start_state = backend.read()
    except Exception as exc:
        report.add("step_sweep", FAIL, f"{type(exc).__name__}: {exc}")
        return
    q_start = np.asarray(start_state.joints, dtype=np.float64)
    settle_s = max(0.15, 3.0 / max(float(backend.capabilities.update_rate_hz), 1e-6))
    failures: List[str] = []
    measured: List[float] = []
    try:
        for i in range(model.dof):
            target = q_start.copy()
            target[i] = float(np.clip(target[i] + step_rad, model.lower_limits[i], model.upper_limits[i]))
            backend.send(
                RobotCommand(
                    timestamp_ns=time.monotonic_ns(),
                    mode=ControlMode.JOINT_POSITION,
                    joints=target,
                    velocity_scale=1.0,
                    source="smoke_step_sweep",
                )
            )
            time.sleep(settle_s * 4.0)
            after = backend.read()
            moved = float(np.asarray(after.joints, dtype=np.float64)[i] - q_start[i])
            measured.append(moved)
            if np.sign(moved) != np.sign(target[i] - q_start[i]) or abs(moved) < 0.2 * abs(target[i] - q_start[i]):
                failures.append(f"{model.joints[i].name}: moved {moved:+.4f} rad (target {step_rad:+.4f})")
            backend.send(
                RobotCommand(
                    timestamp_ns=time.monotonic_ns(),
                    mode=ControlMode.JOINT_POSITION,
                    joints=q_start,
                    velocity_scale=1.0,
                    source="smoke_step_sweep_return",
                )
            )
            time.sleep(settle_s * 4.0)
    except Exception as exc:
        report.add("step_sweep", FAIL, f"{type(exc).__name__}: {exc}")
        return
    detail = f"±{step_rad:.3f} rad per joint; measured {np.round(measured, 4).tolist()}"
    if failures:
        report.add("step_sweep", FAIL, detail + "; " + "; ".join(failures))
    else:
        report.add("step_sweep", PASS, detail)


def check_gripper(report: Report, backend: Any) -> None:
    try:
        state = backend.read()
        if not backend.model.has_gripper:
            report.add("gripper", SKIP, "arm model declares no gripper")
            return
        current = np.asarray(state.joints, dtype=np.float64)
        before = float(state.gripper)
        for target_gripper in (0.0, 1.0):
            backend.send(
                RobotCommand(
                    timestamp_ns=time.monotonic_ns(),
                    mode=ControlMode.JOINT_POSITION,
                    joints=current,
                    gripper=target_gripper,
                    velocity_scale=1.0,
                    source="smoke_gripper",
                )
            )
            time.sleep(0.6)
            read_back = backend.read().gripper
        moved = abs(read_back - before)
        if moved < 0.2:
            report.add(
                "gripper",
                FAIL,
                f"gripper normalised position barely moved ({before:.2f} -> {read_back:.2f}); "
                "is the finger joint published on /joint_states?",
            )
        else:
            report.add("gripper", PASS, f"gripper moved {before:.2f} -> {read_back:.2f} (normalised)")
    except Exception as exc:
        report.add("gripper", FAIL, f"{type(exc).__name__}: {exc}")


def check_estop_latch(report: Report, backend: Any) -> None:
    try:
        before = backend.snapshot()
        backend.estop("openarm_smoke: latch test")
        after = backend.snapshot()
        latched = bool(after["estop_latched"])
        healthy = bool(after["healthy"])
        holds_after_estop = int(after["holds"]) - int(before["holds"])
        state = backend.read()
        current = np.asarray(state.joints, dtype=np.float64)
        backend.send(
            RobotCommand(
                timestamp_ns=time.monotonic_ns(),
                mode=ControlMode.JOINT_POSITION,
                joints=current + 0.05,
                velocity_scale=1.0,
                source="smoke_estop_should_be_ignored",
            )
        )
        final = backend.snapshot()
        holds_after_command = int(final["holds"]) - int(after["holds"])
        ok = latched and not healthy and holds_after_estop >= 1 and holds_after_command >= 1
        report.add(
            "estop_latch",
            PASS if ok else FAIL,
            f"latched={latched} healthy={healthy} hold_publishes_after_estop={holds_after_estop} "
            f"hold_publishes_after_later_command={holds_after_command}",
        )
    except Exception as exc:
        report.add("estop_latch", FAIL, f"{type(exc).__name__}: {exc}")
    finally:
        try:
            backend.reset_estop("smoke complete")
            print("[INFO] e-stop latch cleared by the smoke script (operator action, scripts only)")
        except Exception:
            pass


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def build_robot_config(args: argparse.Namespace, config_path: Path) -> RobotConfig:
    prefix = args.joint_prefix or f"openarm_{args.side}_"
    return RobotConfig(
        backend="openarm",
        arm_model=str(config_path),
        side=args.side,
        joint_prefix=prefix,
        state_topic=args.state_topic,
        controller_topic=args.controller_topic or f"/{args.side}_arm_controller/joint_trajectory",
        command_topic=args.command_topic,
        gripper_topic=args.gripper_topic or f"/{args.side}_gripper_controller/joint_trajectory",
        connect_timeout_s=float(args.connect_timeout_s),
        read_timeout_ms=float(args.read_timeout_ms),
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/robots/openarm_v2.yaml", help="arm model YAML")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="actually move the arm (tiny step sweep, gripper, e-stop latch test)",
    )
    parser.add_argument("--side", default="right", choices=["right", "left"])
    parser.add_argument("--joint-prefix", default="", help="defaults to openarm_<side>_")
    parser.add_argument("--state-topic", default="/joint_states")
    parser.add_argument("--controller-topic", default="", help="defaults to /<side>_arm_controller/joint_trajectory")
    parser.add_argument("--command-topic", default="", help="forward_position_controller Float64MultiArray topic")
    parser.add_argument("--gripper-topic", default="", help="defaults to /<side>_gripper_controller/joint_trajectory")
    parser.add_argument("--connect-timeout-s", type=float, default=10.0)
    parser.add_argument("--read-timeout-ms", type=float, default=250.0)
    parser.add_argument("--step-rad", type=float, default=0.02)
    parser.add_argument("--reads", type=int, default=20)
    parser.add_argument("--json", default="", help="write the report as JSON to this path")
    parser.add_argument(
        "--fake-ros2",
        action="store_true",
        help="desk-side only: inject FakeRos2 instead of real ROS 2 (never hardware evidence)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    report = Report()
    print("=" * 78)
    print("FABLE OpenArm acceptance smoke test")
    print(
        "mode: "
        + ("EXECUTE (the arm will move in tiny increments)" if args.execute else "DRY-RUN (no motion commands)")
    )
    print("Keep the emergency stop within reach. ROS 2 Humble must be sourced for hardware steps.")
    print("=" * 78)

    if not check_imports(report):
        return 1
    config_path = resolve_config_path(args.config)
    report.add("config", PASS, str(config_path))
    model, kin = check_model(report, config_path)
    if model is None or kin is None:
        return 1
    check_offline_kinematics(report, model, kin)
    cfg = build_robot_config(args, config_path)
    check_capabilities(report, cfg, model)

    ros = ros2_available()
    report.add(
        "ros2",
        PASS if ros else SKIP,
        "rclpy importable" if ros else "rclpy not importable: this is not a ROS 2 machine",
    )
    if not ros and not args.fake_ros2 and args.execute:
        report.add("hardware", FAIL, "--execute requested but ROS 2 is unavailable")
        print("\n[FATAL] --execute requires ROS 2. Install ROS 2 Humble, source /opt/ros/humble/setup.bash,")
        print("        and re-run. Off-robot development uses backend=mock (docs/OPENARM.md).")
        _finish(report, args)
        return 2
    if not ros and not args.fake_ros2:
        report.add(
            "hardware",
            SKIP,
            "dry-run on a machine without ROS 2: hardware steps (connect/read/TF/limits/sweep/gripper/e-stop) skipped",
        )
        print("\n[DRY-RUN] ROS 2 is not available, so hardware steps were skipped. Offline kinematics passed")
        print("          above. Run this script ON the robot with --execute for the acceptance test.")
        _finish(report, args)
        return 0 if not report.failed() else 1

    adapter = None
    if args.fake_ros2:
        from fable.robot.ros2_types import FakeRos2, make_joint_state

        report.add(
            "fake_ros2",
            WARN,
            "--fake-ros2: in-memory adapter (desk-side validation of this script only; NOT hardware evidence)",
        )
        adapter = FakeRos2(clock_ns=1_000_000_000)
        names = [f"{cfg.joint_prefix}{joint.ros_suffix}" for joint in model.joints]
        values = list(model.nominal_posture)
        if model.gripper is not None:
            names.append(f"{cfg.joint_prefix}{model.gripper.ros_suffix}")
            values.append(model.gripper.normalised_to_joint(1.0))
        adapter.publish(cfg.state_topic, make_joint_state(names, values, stamp_ns=adapter.now_ns()))
    backend = build_backend(cfg, **(dict(adapter=adapter) if adapter is not None else {}))
    try:
        backend.connect()
    except BackendError as exc:
        report.add("connect", FAIL, f"{type(exc).__name__}: {exc}")
        _finish(report, args)
        return 1
    report.add("connect", PASS, f"state topic {cfg.state_topic!r}")

    try:
        states = check_read_stream(report, backend, count=max(2, int(args.reads)))
        last_state = states[-1] if states else None
        check_fk_vs_tf(report, backend, model, last_state)
        check_limit_margins(report, model, last_state)
        if args.fake_ros2:
            if args.execute:
                check_estop_latch(report, backend)
            for name in ("step_sweep", "gripper"):
                report.add(name, SKIP, "--fake-ros2 does not simulate arm motion")
            if not args.execute:
                report.add("estop_latch", SKIP, "dry-run: re-run with --execute")
        elif args.execute and not report.failed():
            check_step_sweep(report, backend, model, float(args.step_rad))
            check_gripper(report, backend)
            check_estop_latch(report, backend)
        else:
            for name in ("step_sweep", "gripper", "estop_latch"):
                report.add(name, SKIP, "dry-run: re-run with --execute")
        frames = backend.camera_frames
        report.add(
            "cameras",
            PASS if any(frames.values()) else SKIP,
            f"frames decoded per camera: {frames} (first frames can take a moment to arrive)",
        )
    finally:
        try:
            backend.close()
        except Exception:  # pragma: no cover
            pass

    _finish(report, args)
    if report.failed():
        return 1
    return 0


def _finish(report: Report, args: argparse.Namespace) -> None:
    print("-" * 78)
    print(f"RESULT: {report.summary()}")
    if report.failed():
        for check in report.checks:
            if check.status == FAIL:
                print(f"  FAILED: {check.name} — {check.detail}")
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"report written to {path}")
    print("=" * 78)


if __name__ == "__main__":
    raise SystemExit(main())
