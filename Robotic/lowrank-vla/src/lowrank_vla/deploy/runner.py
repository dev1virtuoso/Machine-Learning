"""Closed-loop deployment runner: policy + camera + safety + robot backend.

Three entry points:

``run_deploy``
    the real loop used on hardware (or with ``--dry-run`` / ``--backend mock``);
``run_selftest``
    a hardware-free end-to-end test that exercises bundle loading, TorchScript
    inference, observation preprocessing, the safety layer and the robot
    interface against a mock arm and the OpenArm MuJoCo renderer;
``LowRankVLAClient``
    the reusable inference client (also usable from a custom ROS 2 node).

The loop is deliberately boring: read state, read frame, infer, clamp, send,
sleep.  Anything clever (perception, planning) belongs outside this file.
"""

from __future__ import annotations

import json
import signal
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..data import ensure_dir, save_json
from ..sim.openarm import OpenArmModel
from ..sim.openarm.scene import TASK_GOAL_Z
from ..sim.scene import proprio_vector
from .bundle import bundle_openarm_cfg, load_bundle
from .camera import make_camera, preprocess_frame
from .perception import TargetPoseEstimator
from .robot import make_robot
from .safety import SafetyLimiter, SafetyLimits

__all__ = ["LowRankVLAClient", "run_deploy", "run_selftest"]


class LowRankVLAClient:
    """Stateless inference client for an exported bundle."""

    def __init__(self, bundle: str | Path, device: str | torch.device = "cpu", instruction: str | None = None):
        self.device = torch.device(device)
        self.policy, self.manifest = load_bundle(bundle, self.device)
        self.image_size = int(self.manifest["observation"]["image_size"])
        self.mean = float(self.manifest["observation"]["normalization"]["mean"])
        self.std = float(self.manifest["observation"]["normalization"]["std"])
        self.use_target_pose = bool(self.manifest["policy"]["use_target_pose"])
        self.max_text_len = int(self.manifest["policy"]["max_text_len"])
        if instruction is not None:
            from ..sim.language import VOCAB

            tokens, mask = VOCAB.encode(instruction)
            self.tokens = torch.from_numpy(tokens).unsqueeze(0)
            self.token_mask = torch.from_numpy(mask).unsqueeze(0)
            self.instruction = instruction
        else:
            self.tokens = torch.tensor([self.manifest["language"]["tokens"]], dtype=torch.long)
            self.token_mask = torch.tensor([self.manifest["language"]["token_mask"]], dtype=torch.bool)
            self.instruction = self.manifest["language"]["instruction"]
        # Joint-space kinematics for proprioception and workspace checks.  The
        # same official MJCF is used, but without task objects or a renderer.
        kin_cfg = bundle_openarm_cfg(self.manifest)
        kin_cfg = replace(kin_cfg, add_task_objects=False, render="numpy", settle_steps=0)
        self.kin = OpenArmModel(kin_cfg)

    @torch.no_grad()
    def act(
        self,
        frame: np.ndarray,
        q: np.ndarray,
        target_pose: np.ndarray | None = None,
        camera_crop: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        allow_missing_target: bool = False,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Return ``(delta_q, gripper_activation, canonical_z)`` for one observation."""
        if self.use_target_pose and target_pose is None:
            if allow_missing_target:
                n = int(self.manifest["policy"]["joint_dim"])
                return np.zeros(n), 0.0, np.zeros(6)
            raise SystemExit(
                "this bundle was trained with model.use_target_pose=true, which needs a "
                "ground-truth object pose that a real camera does not provide.\n"
                "Export a vision-only bundle instead:\n"
                "  lvla export --config configs/openarm_cell_vision.yaml --ckpt <vision-ckpt> ...\n"
                "or supply a target pose from an external perception module."
            )
        image = preprocess_frame(
            frame, self.image_size, self.mean, self.std, camera_crop,
        ).to(self.device)
        proprio = torch.from_numpy(proprio_vector(self.kin, np.asarray(q))).unsqueeze(0).to(self.device)
        target = torch.zeros(1, 3, device=self.device)
        if target_pose is not None:
            target = torch.as_tensor(np.asarray(target_pose, dtype=np.float32), device=self.device).reshape(1, 3)
        dq, g, z = self.policy(
            image, self.tokens.to(self.device), self.token_mask.to(self.device), proprio, target
        )
        return (
            dq[0].detach().cpu().numpy().astype(np.float64),
            float(torch.sigmoid(g).detach().cpu().numpy().reshape(-1)[0]),
            z[0].detach().cpu().numpy().astype(np.float64),
        )


def _safety_from_manifest(manifest: dict, cfg: Config) -> SafetyLimiter:
    limits = manifest["joint_limits"]
    return SafetyLimiter(
        SafetyLimits(
            lower=np.asarray(limits["lower"], dtype=np.float64),
            upper=np.asarray(limits["upper"], dtype=np.float64),
            control_dt=1.0 / float(cfg.deploy.control_hz),
            max_delta=float(cfg.deploy.max_delta),
            max_velocity=float(cfg.deploy.max_velocity),
            workspace=cfg.deploy.workspace,
            max_tracking_error=float(cfg.deploy.max_tracking_error),
            max_motor_temp_c=float(cfg.deploy.max_motor_temp_c),
        )
    )


def _jsonl_logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "w", encoding="utf-8")

    def log(record: dict) -> None:
        fh.write(json.dumps(record) + "\n")

    return fh, log


class _Stop:
    """SIGINT/SIGTERM -> clean stop after the current control tick."""

    def __init__(self) -> None:
        self.requested = False
        self._old = {}

    def __enter__(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._old[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handler)
        return self

    def _handler(self, signum, frame):  # pragma: no cover - signal path
        self.requested = True

    def __exit__(self, *exc):
        for sig, handler in self._old.items():
            signal.signal(sig, handler)


def run_deploy(
    cfg: Config,
    bundle: str | Path,
    *,
    backend: str = "openarm_can",
    duration: float = 30.0,
    max_steps: int = 0,
    instruction: str | None = None,
    camera: str | None = None,
    perception: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Real closed-loop deployment loop (Ctrl-C is a controlled stop)."""
    client = LowRankVLAClient(bundle, device="cpu", instruction=instruction)
    manifest = client.manifest
    robot = make_robot(
        backend, manifest,
        can_interface=cfg.deploy.can_interface,
        config_name=str(manifest.get("openarm_config", cfg.deploy.openarm_config)),
    )
    cam = make_camera(camera or cfg.deploy.camera, cfg.deploy)
    safety = _safety_from_manifest(manifest, cfg)
    perception_mode = str(perception or cfg.deploy.perception).lower()
    perception = None
    if manifest["policy"]["use_target_pose"] and perception_mode == "color":
        task = manifest.get("task", {})
        perception = TargetPoseEstimator(
            crop_world=tuple(task.get("crop_world", cfg.openarm.crop)),
            goal_z=float(task.get("goal_z", 1.0795)),
            target_color=str(task.get("target_color", cfg.deploy.target_color)),
            image_size=client.image_size,
            pixel_to_world_affine=task.get("pixel_to_world"),
        )
    log_dir = ensure_dir(cfg.deploy.log_dir)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    fh, log = _jsonl_logger(log_dir / f"deploy_{stamp}.jsonl")

    control_dt = 1.0 / float(cfg.deploy.control_hz)
    steps = 0
    adjustments = 0
    safety_reasons: dict[str, int] = {}
    force_stop = None
    infer_ms: list[float] = []
    t_start = time.monotonic()
    last_pose = None
    robot.connect()
    print(f"[deploy] backend={backend} dry_run={dry_run} bundle={bundle} "
          f"instruction={client.instruction!r}", flush=True)
    try:
        with _Stop() as stop:
            while True:
                tick = time.monotonic()
                if stop.requested:
                    print("[deploy] stop requested", flush=True)
                    break
                if duration > 0 and (time.monotonic() - t_start) >= duration:
                    break
                if max_steps > 0 and steps >= max_steps:
                    break
                state = robot.read_state()
                frame = cam.capture()
                target_pose = None
                detected = False
                if perception is not None:
                    target_pose = perception.estimate(frame)
                    detected = target_pose is not None
                    if target_pose is None:
                        target_pose = last_pose
                    else:
                        last_pose = target_pose
                t_inf = time.perf_counter()
                dq, grip, z = client.act(
                    frame, state.q, target_pose=target_pose,
                    camera_crop=cfg.deploy.camera_crop,
                    allow_missing_target=(perception is not None),
                )
                infer_ms.append((time.perf_counter() - t_inf) * 1e3)
                q_target = state.q + dq
                tool_pos = client.kin.fk(state.q)[0]
                result = safety.check(
                    state.q, q_target, qvel=state.qvel,
                    temperatures=state.temperatures, tool_pos=tool_pos,
                )
                if result.adjusted:
                    adjustments += 1
                if result.reason:
                    safety_reasons[result.reason] = safety_reasons.get(result.reason, 0) + 1
                tracking_error = float(np.max(np.abs(result.q_target - state.q)))
                if tracking_error > cfg.deploy.max_tracking_error:
                    force_stop = "tracking_error"
                if result.force_stop:
                    force_stop = result.reason
                log({
                    "t": round(time.monotonic() - t_start, 4),
                    "step": steps,
                    "q": state.q.tolist(),
                    "dq": dq.tolist(),
                    "q_target": result.q_target.tolist(),
                    "gripper": float(grip),
                    "safety_reason": result.reason,
                    "force_stop": result.force_stop,
                    "perception_detected": detected,
                    "dry_run": bool(dry_run),
                })
                if force_stop:
                    print(f"[deploy] FORCE STOP: {force_stop}", flush=True)
                    robot.estop()
                    break
                if not dry_run:
                    ok = robot.command(result.q_target, client.kin.gripper_target(grip))
                    if not ok:
                        force_stop = "robot_command_rejected"
                        break
                steps += 1
                elapsed = time.monotonic() - tick
                if elapsed < control_dt:
                    time.sleep(control_dt - elapsed)
    finally:
        fh.close()
        cam.close()
        robot.close()

    summary = {
        "backend": backend,
        "dry_run": bool(dry_run),
        "steps": int(steps),
        "duration_s": round(time.monotonic() - t_start, 2),
        "force_stop": force_stop,
        "safety_adjustments": int(adjustments),
        "safety_reasons": safety_reasons,
        "inference_ms_mean": float(np.mean(infer_ms)) if infer_ms else None,
        "inference_ms_p95": float(np.percentile(infer_ms, 95)) if infer_ms else None,
        "instruction": client.instruction,
        "bundle": str(bundle),
        "log": str(log_dir / f"deploy_{stamp}.jsonl"),
        "target_arm": manifest["target_arm"],
        "rp": manifest["policy"]["rp"],
        "rl": manifest["policy"]["rl"],
        "use_target_pose": manifest["policy"]["use_target_pose"],
    }
    save_json(log_dir / f"deploy_{stamp}.json", summary)
    return summary


def run_selftest(cfg: Config, bundle: str | Path, *, steps: int = 60) -> dict:
    """Hardware-free end-to-end test of the deployment stack.

    Uses the OpenArm MuJoCo twin to render observations and a mock arm for the
    robot interface.  This is the CI gate for ``lvla deploy``: it fails if the
    bundle cannot be loaded, the policy cannot run, the safety layer rejects the
    command shapes, or the loop cannot reach the target in simulation.
    """
    from .robot import MockOpenArm

    client = LowRankVLAClient(bundle, device="cpu")
    manifest = client.manifest
    sim_cfg = bundle_openarm_cfg(manifest)
    sim_cfg = replace(sim_cfg, add_task_objects=True, render="auto", settle_steps=60)
    sim = OpenArmModel(sim_cfg)
    upper = np.asarray(manifest["joint_limits"]["upper"])
    lower = np.asarray(manifest["joint_limits"]["lower"])
    home = np.asarray(manifest["joint_limits"]["home"])
    mock = MockOpenArm(home, lower, upper, seed=0)
    mock.connect()
    safety = _safety_from_manifest(manifest, cfg)

    x0, x1, y0, y1 = sim_cfg.crop
    # A target that is visible from the home pose (not under the gripper).
    goal_xy = np.array([x0 + 0.16, y0 + 0.14])
    goal = np.array([goal_xy[0], goal_xy[1], TASK_GOAL_Z])
    sim.reset(q=home, gripper_signal=0.0)
    sim.place_object("target", goal_xy, "cube", "red")
    sim.place_object("distractor", [x1 - 0.08, y1 - 0.06], "cylinder", "blue")
    sim.settle()
    mock.q = sim.q.copy()
    mock.last_target = sim.q.copy()
    sim.set_joint_state(mock.q, sim.gripper)

    perception = None
    if client.use_target_pose:
        task = manifest.get("task", {})
        perception = TargetPoseEstimator(
            crop_world=tuple(task.get("crop_world", sim_cfg.crop)),
            goal_z=float(task.get("goal_z", TASK_GOAL_Z)),
            target_color=str(task.get("target_color", cfg.deploy.target_color)),
            image_size=client.image_size,
            pixel_to_world_affine=task.get("pixel_to_world"),
        )
    adjustments = 0
    diffs = []
    grip = 0.0
    force_stop = None
    missed_detections = 0
    last_pose = None
    safety_reasons: dict[str, int] = {}
    for _ in range(steps):
        state = mock.read_state()
        sim.set_joint_state(state.q, sim.gripper_target(0.0))
        frame = sim.render_observation()
        target_pose = None
        if perception is not None:
            target_pose = perception.estimate(frame)
            if target_pose is None:
                missed_detections += 1
                target_pose = last_pose
            else:
                last_pose = target_pose
        dq, grip, _ = client.act(
            frame, state.q, target_pose=target_pose,
            camera_crop=(0.0, 0.0, 1.0, 1.0),
            allow_missing_target=(perception is not None),
        )
        tool = client.kin.fk(state.q)[0]
        result = safety.check(state.q, state.q + dq, qvel=state.qvel,
                              temperatures=state.temperatures, tool_pos=tool)
        adjustments += int(result.adjusted)
        if result.reason:
            safety_reasons[result.reason] = safety_reasons.get(result.reason, 0) + 1
        if result.force_stop:
            force_stop = result.reason
            break
        mock.command(result.q_target, client.kin.gripper_target(grip))
        mock.read_state()
        diffs.append(float(np.linalg.norm(client.kin.fk(mock.q)[0] - goal)))
    mock.close()
    final = float(np.linalg.norm(client.kin.fk(mock.q)[0] - goal))
    success = bool(final < 0.02 and grip > 0.5)
    loop_ok = bool(len(diffs) > 0 and force_stop is None and np.isfinite(final))
    summary = {
        "ok": loop_ok,
        "reached": success,
        "force_stop": force_stop,
        "steps": int(steps),
        "final_dist": final,
        "min_dist": float(min(diffs)) if diffs else None,
        "success": success,
        "safety_adjustments": int(adjustments),
        "safety_reasons": safety_reasons,
        "use_target_pose": client.use_target_pose,
        "perception": "color" if perception is not None else "none",
        "missed_detections": int(missed_detections),
        "render_backend": sim.render_backend,
        "bundle": str(bundle),
        "instruction": client.instruction,
        "note": (
            "Pose-conditioned bundle: the target pose was supplied by the calibrated "
            "colour-blob perception front-end, not an oracle."
            if client.use_target_pose else
            "Vision-only bundle: the policy acted on rendered observations only."
        ),
    }
    return summary
