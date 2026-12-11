"""MuJoCo environment for the OpenArm arm and closed-loop tracking rollouts.

The environment supports two control paths, which share the same action->setpoint
integration:

``variant="effort"``
    Direct joint torque.  The PD controller with gravity compensation in
    :mod:`icl_lora.openarm.controller` computes the torque.  This is the path
    used for the gravity-compensation ablation and for tuning.

``variant="position"``
    Position actuators with a fast internal PD loop, exactly the structure the
    vendor firmware exposes through ros2_control's position interface.  The
    policy's integrated position setpoint is written as the actuator command.
    This is the simulation parity path for hardware deployment.

Rollouts record joint and end-effector trajectories, from which joint-space and
task-space tracking errors are computed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .controller import ControllerConfig, JointPDController, VelocityIntegrator
from .kinematics import ee_position
from .reference import Reference
from .spec import ArmSpec, load_arm
from .tasks import ControlTask, TaskKind

PolicyFn = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class OpenArmSim:
    """A thin, deterministic MuJoCo wrapper for one OpenArm arm."""

    def __init__(
        self,
        spec: ArmSpec | None = None,
        *,
        variant: str = "effort",
        physics_dt: float = 0.001,
        control_dt: float = 0.01,
        self_collision: bool = False,
        base_height: float | None = None,
        scene: bool = True,
        xml_path: str | None = None,
    ):
        if variant not in ("effort", "position"):
            raise ValueError(f"unknown variant {variant!r}")
        if control_dt < physics_dt:
            raise ValueError("control_dt must be >= physics_dt")
        self.spec = spec or load_arm()
        self.variant = variant
        self.physics_dt = float(physics_dt)
        self.control_dt = float(control_dt)
        self.substeps = max(1, int(round(control_dt / physics_dt)))
        self._renderer = None
        self._render_size: tuple[int, int] | None = None

        import mujoco  # lazy: the deployment runtime does not need MuJoCo

        self._mujoco = mujoco
        if xml_path is not None:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
        else:
            from .model import load_model

            self.model = load_model(
                spec=self.spec,
                variant=variant,
                timestep=physics_dt,
                scene=scene,
                self_collision=self_collision,
                base_height=base_height,
            )
        self.model.opt.timestep = physics_dt
        self.data = mujoco.MjData(self.model)
        self._ee_site = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, f"{self.spec.key}_ee"
        )
        self._ctrl_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(self.model.nu)
        ]
        if self.model.nq != self.spec.n_joints:
            raise ValueError(
                "the loaded MuJoCo model does not expose exactly the 7 arm joints; "
                "use the generated model or one of the official single-arm scenes"
            )

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def reset(self, q: np.ndarray | None = None, qd: np.ndarray | None = None) -> None:
        """Reset the simulator to ``(q, qd)`` (default: the home configuration)."""
        q = np.asarray(self.spec.home_q if q is None else q, dtype=float).reshape(-1)
        if q.size != self.spec.n_joints:
            raise ValueError("q has the wrong size")
        q = self.spec.clamp_joints(q)
        qd = np.zeros(self.spec.n_joints) if qd is None else np.asarray(qd, dtype=float).reshape(-1)
        self._mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = q
        self.data.qvel[:] = qd
        self.data.ctrl[:] = 0.0
        self._mujoco.mj_forward(self.model, self.data)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos.copy()

    @property
    def qd(self) -> np.ndarray:
        return self.data.qvel.copy()

    @property
    def tau(self) -> np.ndarray:
        return self.data.qfrc_actuator.copy()

    @property
    def ee_position(self) -> np.ndarray:
        return self.data.site_xpos[self._ee_site].copy()

    def ee_pose(self) -> np.ndarray:
        """4x4 world pose of the end-effector site."""
        pose = np.eye(4)
        pose[:3, :3] = self.data.site_xmat[self._ee_site].reshape(3, 3)
        pose[:3, 3] = self.data.site_xpos[self._ee_site]
        return pose

    def time(self) -> float:
        return float(self.data.time)

    # ------------------------------------------------------------------
    # Actuation
    # ------------------------------------------------------------------

    def apply_torque(self, tau: np.ndarray) -> None:
        if self.variant != "effort":
            raise RuntimeError("apply_torque is only valid for variant='effort'")
        tau = np.asarray(tau, dtype=float).reshape(-1)
        limits = self.spec.torque_limits
        self.data.ctrl[:] = np.clip(tau, -limits, limits)

    def apply_position(self, q_des: np.ndarray) -> None:
        if self.variant != "position":
            raise RuntimeError("apply_position is only valid for variant='position'")
        self.data.ctrl[:] = self.spec.clamp_joints(np.asarray(q_des, dtype=float).reshape(-1))

    def advance(self, substeps: int | None = None) -> None:
        """Advance the physics by ``substeps`` simulation steps."""
        n = self.substeps if substeps is None else int(substeps)
        for _ in range(n):
            self._mujoco.mj_step(self.model, self.data)

    # ------------------------------------------------------------------
    # Extras
    # ------------------------------------------------------------------

    def gravity_torque(self, q: np.ndarray | None = None) -> np.ndarray:
        """Gravity torque computed by MuJoCo's ``mj_rne`` (for cross-checks)."""
        if q is not None:
            previous = self.q
            self.data.qpos[:] = np.asarray(q, dtype=float)
            self._mujoco.mj_forward(self.model, self.data)
        zero = np.zeros(self.model.nv)
        result = np.zeros(self.model.nv)
        self._mujoco.mj_rne(self.model, self.data, 0, result)
        if q is not None:
            self.data.qpos[:] = previous
            self._mujoco.mj_forward(self.model, self.data)
        del zero
        return result

    def set_damping_scale(self, scale: float) -> None:
        """Scale joint damping (used to emulate a less/more backdrivable robot)."""
        self.model.dof_damping[:] = scale * np.asarray(
            [self.spec.damping[b.joint.index - 1] for b in self.spec.actuated], dtype=float
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(
        self,
        *,
        width: int = 640,
        height: int = 480,
        camera: str = "overview",
        azimuth: float | None = None,
        elevation: float | None = None,
        distance: float | None = None,
        lookat: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Render one RGB frame (H, W, 3), uint8."""
        mujoco = self._mujoco
        size = (int(height), int(width))
        if self._renderer is None or self._render_size != size:
            self._renderer = mujoco.Renderer(self.model, height=size[0], width=size[1])
            self._render_size = size
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        if camera in ("overview", "") or camera is None:
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = (
                np.array(lookat, dtype=float)
                if lookat is not None
                else np.array([self.spec.mount[0], self.spec.mount[1], self.spec.mount[2] * 0.55])
            )
            cam.distance = float(distance) if distance is not None else 1.7
            cam.azimuth = float(azimuth) if azimuth is not None else 135.0
            cam.elevation = float(elevation) if elevation is not None else -20.0
        else:
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ---------------------------------------------------------------------------
# Tracking rollouts
# ---------------------------------------------------------------------------


@dataclass
class TrackingConfig:
    """Controller configuration for a tracking rollout."""

    controller: ControllerConfig | None = None
    gravity_compensation: bool = True
    control_dt: float = 0.01
    command_scale: float = 1.0
    max_velocity_scale: float = 0.75
    max_accel_scale: float = 0.6
    limit_margin: float = 0.05
    soft_start_time: float = 0.0
    warmup_steps: int = 0


@dataclass
class TrackingResult:
    """Recorded closed-loop trajectory plus tracking metrics."""

    task_key: str
    variant: str
    q: np.ndarray
    qd: np.ndarray
    tau: np.ndarray
    p_ee: np.ndarray
    q_ref: np.ndarray
    p_ref: np.ndarray
    actions: np.ndarray
    features: np.ndarray
    dt: float
    metrics: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.q.shape[0])

    @property
    def ade_joint(self) -> float:
        return float(self.metrics["ade_joint"])

    @property
    def ade_ee(self) -> float:
        return float(self.metrics["ade_ee"])


def tracking_metrics(
    q: np.ndarray,
    p_ee: np.ndarray,
    q_ref: np.ndarray,
    p_ref: np.ndarray,
    *,
    settled_fraction: float = 0.5,
    success_joint: float = 0.03,
    success_ee: float = 0.02,
    kind: str = "joint",
    tau: np.ndarray | None = None,
) -> dict:
    """Joint-space and task-space tracking metrics for one rollout."""
    from .tasks import wrap_angle

    error_joint = np.linalg.norm(wrap_angle(q - q_ref), axis=-1)
    error_ee = np.linalg.norm(p_ee - p_ref, axis=-1)
    start = int(len(q) * (1.0 - settled_fraction))
    out = {
        "ade_joint": float(np.mean(error_joint)),
        "ade_ee": float(np.mean(error_ee)),
        "ade_joint_settled": float(np.mean(error_joint[start:])),
        "ade_ee_settled": float(np.mean(error_ee[start:])),
        "final_joint_error": float(error_joint[-1]),
        "final_ee_error": float(error_ee[-1]),
        "max_joint_error": float(np.max(error_joint)),
        "max_ee_error": float(np.max(error_ee)),
        # A redundant 7-DOF arm can move a lot in the null space while keeping
        # the end-effector exact, so Cartesian tasks are judged on the
        # end-effector error only.
        "success": bool(
            error_ee[-1] < success_ee
            and (kind == "cartesian" or error_joint[-1] < success_joint)
        ),
        "n_steps": int(len(q)),
    }
    if tau is not None:
        out["mean_abs_torque"] = float(np.mean(np.abs(tau)))
        out["peak_abs_torque"] = float(np.max(np.abs(tau)))
    return out


def run_tracking(
    sim: OpenArmSim,
    task: ControlTask,
    policy: PolicyFn,
    reference: Reference,
    *,
    config: TrackingConfig | None = None,
    initial_q: np.ndarray | None = None,
    record: bool = True,
) -> TrackingResult:
    """Run one closed-loop tracking episode.

    ``policy`` receives the normalised feature vector and returns a task-space
    action; the task maps it to a joint-velocity command (identity for joint
    tasks, resolved-rate for Cartesian tasks).  The velocity command is
    integrated into a position setpoint and tracked by the PD controller
    (effort variant) or sent to the position actuators (position variant).
    """
    config = config or TrackingConfig(control_dt=sim.control_dt)
    spec = sim.spec
    if abs(reference.dt - sim.control_dt) > 1e-12:
        # The reference must live on the control grid; resample instead of
        # silently comparing against a different time base.
        reference = reference.resampled(sim.control_dt)
    if config.controller is None:
        controller_config = ControllerConfig.default(
            spec,
            gravity_compensation=config.gravity_compensation,
            soft_start_time=config.soft_start_time,
        )
    else:
        controller_config = config.controller
    controller = JointPDController(spec, controller_config)
    controller.reset()
    integrator = VelocityIntegrator(
        spec,
        dt=sim.control_dt,
        command_scale=config.command_scale,
        max_velocity_scale=config.max_velocity_scale,
        max_accel_scale=config.max_accel_scale,
        limit_margin=config.limit_margin,
    )

    q0 = reference.q[0] if initial_q is None else np.asarray(initial_q, dtype=float)
    sim.reset(q0)
    integrator.reset(sim.q)

    steps = len(reference)
    q_hist = np.zeros((steps, spec.n_joints))
    qd_hist = np.zeros((steps, spec.n_joints))
    tau_hist = np.zeros((steps, spec.n_joints))
    p_hist = np.zeros((steps, 3))
    action_hist = np.zeros((steps, task.n_actions))
    feature_hist = np.zeros((steps, task.n_features))

    for step in range(steps):
        state_q = sim.q
        state_qd = sim.qd
        features = task.features(spec, state_q, reference, step)
        action = np.asarray(policy(features), dtype=float).reshape(-1)
        if action.size != task.n_actions:
            raise ValueError(
                f"policy returned {action.size} actions, task {task.key} expects {task.n_actions}"
            )
        joint_velocity = task.action_to_joint_velocity(spec, state_q, action)

        if sim.variant == "effort":
            q_des = integrator.step(joint_velocity, dt=sim.control_dt)
            status = controller.compute(
                state_q, state_qd, q_des, integrator.qd_des, dt=sim.control_dt
            )
            tau = status.torque
            sim.apply_torque(tau)
        else:
            integrator.step(joint_velocity, dt=sim.control_dt)
            tau = np.zeros(spec.n_joints)
            sim.apply_position(integrator.q_des)

        q_hist[step] = state_q
        qd_hist[step] = state_qd
        tau_hist[step] = tau
        p_hist[step] = sim.ee_position
        action_hist[step] = action
        feature_hist[step] = features

        sim.advance()

    metrics = tracking_metrics(
        q_hist,
        p_hist,
        reference.q[:steps],
        reference.p[:steps],
        kind=task.kind.value,
        tau=tau_hist,
    )
    metrics["task"] = task.key
    metrics["variant"] = sim.variant
    if not record:
        empty = np.zeros((0,))
        return TrackingResult(
            task_key=task.key,
            variant=sim.variant,
            q=empty,
            qd=empty,
            tau=empty,
            p_ee=empty,
            q_ref=empty,
            p_ref=empty,
            actions=empty,
            features=empty,
            dt=sim.control_dt,
            metrics=metrics,
        )
    return TrackingResult(
        task_key=task.key,
        variant=sim.variant,
        q=q_hist,
        qd=qd_hist,
        tau=tau_hist,
        p_ee=p_hist,
        q_ref=reference.q[:steps].copy(),
        p_ref=reference.p[:steps].copy(),
        actions=action_hist,
        features=feature_hist,
        dt=sim.control_dt,
        metrics=metrics,
    )


def oracle_policy_for(task: ControlTask) -> PolicyFn:
    """The exact task law as a policy callable (used for demos and references)."""

    def policy(features: np.ndarray) -> np.ndarray:
        return task.oracle_action(features)

    return policy


def linear_policy(head: np.ndarray) -> PolicyFn:
    """A frozen linear action head ``a = W h`` as a policy callable."""
    weight = np.asarray(head, dtype=float)

    def policy(features: np.ndarray) -> np.ndarray:
        return weight @ np.asarray(features, dtype=float)

    return policy


def simulate_tracking_batch(
    sim: OpenArmSim,
    tasks: Sequence[ControlTask],
    policy: PolicyFn,
    references: Sequence[Reference],
    *,
    config: TrackingConfig | None = None,
) -> list[TrackingResult]:
    """Run one tracking episode per task (paired evaluation)."""
    return [
        run_tracking(sim, task, policy, reference, config=config)
        for task, reference in zip(tasks, references)
    ]
