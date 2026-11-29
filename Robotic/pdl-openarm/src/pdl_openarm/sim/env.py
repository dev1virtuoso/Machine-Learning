"""The contact episode: approach, press a vertical force plate, hold, retract.

Each episode is one *force setpoint* execution of a fixed task template (plate
pose, approach trajectory, camera and lighting).  Executing the same template at
several setpoints yields Tier-1 dimensional pairs by construction: the two
observations differ only by the force-induced compression of the compliant tool
(report Section 4.4).  Ground-truth force is the contact wrench on the tool tip,
i.e. what a six-axis wrist force/torque sensor measures; the encoder never sees
it.

Geometry
--------
The tool points along the gripper axis (+x in the home posture) and the plate
faces the arm, so an episode is a straight horizontal push.  The nominal tool
tip (``pdl_tool_tcp``) starts ``hover_gap`` in front of the plate face and is
driven into it; the foam compresses, and the compression is exactly the axial
force divided by the tool stiffness.

Phase timeline (control rate 500 Hz)::

    settle  -> home keyframe
    traverse-> straight-line TCP move to the hover pose in front of the plate
    advance -> hover pose to the pre-contact pose (pregrasp_gap from the plate)
    touch   -> constant-rate advance until contact is detected (F > 1.5 N)
    press   -> admittance force loop ramping F_target from 0 to the setpoint
    hold    -> admittance regulation at the setpoint (the labelled regime)
    retract -> straight-line TCP move back to the hover pose
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from pdl_openarm.config import EnvConfig, SceneConfig
from pdl_openarm.sim.controller import AdmittanceForceController, CartesianMinJerk
from pdl_openarm.sim.kinematics import ArmKinematics
from pdl_openarm.sim.scene import (
    GEOM_TIP,
    TOOL_JOINT,
    build_model,
    set_pad_pose,
    set_scene_variation,
    update_foam_visual,
)

PHASES = ("settle", "traverse", "advance", "touch", "press", "hold", "retract")
PHASE_ID = {name: idx for idx, name in enumerate(PHASES)}
ID_PHASE = {idx: name for name, idx in PHASE_ID.items()}

CONTACT_THRESHOLD = 1.5   # N, force at which touch hands over to press
WORLD_X = np.array([1.0, 0.0, 0.0])


@dataclass
class Episode:
    """One execution of a template at one force setpoint."""

    template: int
    force_sp: float
    pad_offset: np.ndarray
    valid: bool
    log: dict[str, np.ndarray]
    images: np.ndarray = field(default_factory=lambda: np.zeros((0, 1, 1, 3), np.uint8))
    frame_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    camera: str = "cam_side"
    notes: str = ""

    @property
    def n_frames(self) -> int:
        return int(self.images.shape[0])

    def hold_force(self) -> np.ndarray:
        mask = self.log["phase"] == PHASE_ID["hold"]
        return self.log["force_n"][mask]


class PressEnv:
    """MuJoCo environment around the OpenArm cell + series-elastic tool."""

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        scene: SceneConfig | None = None,
        render: bool = True,
        camera: str | None = None,
    ):
        self.cfg = cfg or EnvConfig()
        if scene is not None:
            self.cfg = EnvConfig(**{**self.cfg.__dict__, "scene": scene})
        self.model = build_model(self.cfg.scene)
        self.data = mujoco.MjData(self.model)
        self.kin = ArmKinematics(self.model, self.data)
        self.key_home = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.tip_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, GEOM_TIP)
        tool_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, TOOL_JOINT)
        self.tool_qadr = self.model.jnt_qposadr[tool_joint]
        self.tool_dof = self.model.jnt_dofadr[tool_joint]
        self.camera = camera or self.cfg.scene.primary_camera
        self._renderer: mujoco.Renderer | None = None
        self._render_enabled = render
        #: optional hook ``fn(env, phase)`` called after every control step
        self.step_callback = None
        self.admittance = AdmittanceForceController(
            gain=self.cfg.admittance_gain,
            max_speed=self.cfg.max_descend_speed,
            dt=self.cfg.control_dt,
        )
        self._steps_per_control = max(int(round(self.cfg.control_dt / self.model.opt.timestep)), 1)
        self._frame_every = max(int(round(1.0 / (self.cfg.record_hz * self.cfg.control_dt))), 1)

        # -- low level control ------------------------------------------------
        # The stock cell drives the arm with soft position servos (kp = 200).
        # Under a contact load they deflect by more than 10 cm, which makes a
        # position-controlled force loop unusable.  In "pd_torque" mode the arm
        # joints are driven by a computed-torque PD (gravity feed-forward +
        # joint-space PD), i.e. the torque-level interface the real OpenArm
        # exposes.  The fingers and the lifter keep their stock servos.
        self._torque_mode = self.cfg.control_mode == "pd_torque"
        self.q_des = self.kin.joint_positions()
        if self._torque_mode:
            limits = []
            for act in self.kin.actuators:
                self.model.actuator_gainprm[act, 0] = 0.0
                self.model.actuator_biasprm[act, 1] = 0.0
                self.model.actuator_biasprm[act, 2] = 0.0
                limits.append(float(np.abs(self.model.actuator_forcerange[act]).max()))
            self.tau_limit = np.array(limits)
            self.kp_joint = self.cfg.stiffness_scale * self.tau_limit
            self.kd_joint = self.cfg.damping_ratio * self.kp_joint
        else:
            self.tau_limit = np.zeros(self.kin.dofs.size)
            self.kp_joint = self.kd_joint = np.zeros(self.kin.dofs.size)

    # -- rendering ---------------------------------------------------------
    def renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            size = self.cfg.render_size
            self._renderer = mujoco.Renderer(self.model, size, size)
        return self._renderer

    def render(self, camera: str | None = None) -> np.ndarray:
        renderer = self.renderer()
        renderer.update_scene(self.data, camera=camera or self.camera)
        return renderer.render().copy()

    def step_physics(self, n: int | None = None) -> None:
        """Advance one control period with the configured low-level controller."""
        data = self.data
        if self._torque_mode:
            q = data.qpos[self.kin.qadr]
            qd = data.qvel[self.kin.dofs]
            bias = data.qfrc_bias[self.kin.dofs]
            tau = self.kp_joint * (self.q_des - q) - self.kd_joint * qd + bias
            tau = np.clip(tau, -self.tau_limit, self.tau_limit)
            if self.cfg.gravity_compensation:
                data.qfrc_applied[:] = data.qfrc_bias
            else:
                data.qfrc_applied[:] = 0.0
            data.qfrc_applied[self.kin.dofs] = tau
        elif self.cfg.gravity_compensation:
            data.qfrc_applied[:] = data.qfrc_bias
        # the tool joint is unactuated: never feed forward its own weight
        data.qfrc_applied[self.tool_dof] = 0.0
        for _ in range(n or self._steps_per_control):
            mujoco.mj_step(self.model, data)

    # -- sensing -----------------------------------------------------------
    def contact_force(self) -> np.ndarray:
        """Force acting **on the tool tip**, world frame (N).

        MuJoCo's ``mj_contactForce`` returns the wrench acting on ``geom2``
        along the contact normal (which points from ``geom1`` to ``geom2``).
        When the tip is ``geom1`` the wrench on the tip is therefore negated.
        """
        force = np.zeros(3)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.geom1 != self.tip_geom and contact.geom2 != self.tip_geom:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            if contact.geom1 == self.tip_geom:
                wrench = -wrench
            force += contact.frame.reshape(3, 3) @ wrench[:3]
        return force

    def normal_force(self) -> float:
        """Axial pressing force (N), positive while pressing into the plate."""
        return float(-np.dot(self.contact_force(), self.kin.press_axis()))

    def compression(self) -> float:
        return float(self.data.qpos[self.tool_qadr])

    def sea_force(self) -> float:
        """Force implied by the series-elastic deflection (independent check)."""
        tool = self.cfg.scene.tool
        return float(
            tool.stiffness * self.compression()
            + tool.damping * float(self.data.qvel[self.tool_dof])
        )

    # -- reset -------------------------------------------------------------
    def reset(
        self,
        pad_offset: tuple[float, float] | None = None,
        yaw: float = 0.0,
        variation: dict | None = None,
    ) -> None:
        """Reset the episode; ``variation`` applies per-template scene nuisance."""
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_home)
        set_pad_pose(self.model, self.cfg.scene, pad_offset or (0.0, 0.0), yaw)
        if variation is not None:
            set_scene_variation(
                self.model,
                self.cfg.scene,
                camera_jitter_pos=variation.get("camera_jitter_pos", 0.0),
                camera_jitter_deg=variation.get("camera_jitter_deg", 0.0),
                light_jitter=variation.get("light_jitter", 0.0),
                distractor_xy=tuple(variation.get("distractor_xy", (0.30, 0.22))),
                rng=np.random.default_rng(int(variation.get("seed", 0))),
            )
        mujoco.mj_forward(self.model, self.data)
        self.q_des = self.kin.joint_positions()
        self.command(self.q_des)
        update_foam_visual(self.model, self.cfg.scene.tool, self.compression())

    # -- kinematic helpers --------------------------------------------------
    def command(self, q: np.ndarray) -> None:
        """Joint position reference for the low-level controller."""
        self.q_des = np.clip(np.asarray(q, dtype=float), self.kin.lower, self.kin.upper).copy()
        if not self._torque_mode:
            self.kin.set_command(self.q_des)

    def _follow(self, p_des: np.ndarray, r_des: np.ndarray, q_ref: np.ndarray, iters: int = 4) -> np.ndarray:
        q = self.kin.ik(q_ref, p_des, r_des, iters=iters, damping=0.02, max_step=0.05)
        self.command(q)
        return q

    def _move_axis(self, q_ref: np.ndarray, axis: np.ndarray, target: float) -> np.ndarray:
        """Command the configuration whose TCP projection on ``axis`` is ``target``.

        The correction is computed from the FK of the *command* (not the lagging
        measured state), so the commanded configuration converges to the right
        position even while the joint servos trail behind.
        """
        p_ref, _ = self.kin.forward(q_ref)
        jac = self.kin.jacobian_at(q_ref)[:3]        # 3x7 translational rows
        row = axis @ jac                              # scalar row along the axis
        err = float(np.clip(target - float(axis @ p_ref), -0.01, 0.01))
        q = q_ref + row / (float(row @ row) + 1e-8) * err
        q = np.clip(q, self.kin.lower, self.kin.upper)
        self.command(q)
        return q

    # -- episode ------------------------------------------------------------
    def run_episode(
        self,
        force_sp: float,
        record_frames: bool = True,
        camera: str | None = None,
        template: int = 0,
        max_control_steps: int = 6000,
    ) -> Episode:
        cfg = self.cfg
        dt = cfg.control_dt
        cam = camera or self.camera
        scene = cfg.scene
        pad = scene.pad
        face = np.array(pad.face_center, dtype=float)

        for _ in range(int(round(cfg.settle_time / dt))):
            self.step_physics()

        q_home = self.kin.joint_positions()
        p_home, r_home = self.kin.pose()
        r_press = r_home.copy()
        axis = self.kin.press_axis().copy()          # ~ +x, measured at home
        axis /= np.linalg.norm(axis)
        update_foam_visual(self.model, scene.tool, self.compression())

        p_hover = face - axis * cfg.hover_gap
        p_pre = face - axis * cfg.pregrasp_gap
        q_hover = self.kin.ik(q_home, p_hover, r_press, iters=500, damping=0.02, max_step=0.05)
        ep_h, er_h = self.kin.ik_error(q_hover, p_hover, r_press)
        if ep_h > 5e-3 or er_h > 0.02:
            raise RuntimeError(f"hover IK did not converge (pos {ep_h:.4f} m, rot {er_h:.3f} rad)")

        log: dict[str, list] = {k: [] for k in (
            "t", "phase", "force", "force_n", "compression", "sea_force",
            "qpos", "qvel", "tcp", "cmd", "ik_err", "target",
        )}
        frame_records: list[tuple[int, np.ndarray]] = []
        state = {"next_frame": 0, "steps": 0, "t": 0.0, "target": 0.0}

        def record(phase: str, p_des: np.ndarray) -> None:
            force = self.contact_force()
            p_meas, _ = self.kin.pose()
            log["t"].append(state["t"])
            log["phase"].append(PHASE_ID[phase])
            log["force"].append(force)
            log["force_n"].append(float(-np.dot(force, self.kin.press_axis())))
            log["compression"].append(self.compression())
            log["sea_force"].append(self.sea_force())
            log["qpos"].append(self.kin.joint_positions())
            log["qvel"].append(self.kin.joint_velocities())
            log["tcp"].append(p_meas)
            log["cmd"].append(float(axis @ np.asarray(p_des)))
            log["ik_err"].append(float(np.linalg.norm(np.asarray(p_des) - p_meas)))
            log["target"].append(float(state["target"]))
            if (
                record_frames
                and self._render_enabled
                and state["steps"] >= state["next_frame"]
            ):
                frame_records.append((len(log["t"]) - 1, self.render(cam)))
                state["next_frame"] = state["steps"] + self._frame_every
            state["t"] += dt
            state["steps"] += 1
            if self.step_callback is not None:
                self.step_callback(self, phase)

        def run_segment(name: str, segment: CartesianMinJerk, q0: np.ndarray) -> np.ndarray:
            q = q0.copy()
            while not segment.done() and state["steps"] < max_control_steps:
                p_des, r_des = segment.step()
                q = self._follow(p_des, r_des, q, iters=4)
                self.step_physics()
                record(name, p_des)
            return q

        # --- approach -----------------------------------------------------
        q_ref = run_segment(
            "traverse",
            CartesianMinJerk(p_home, r_press, p_hover, r_press, int(cfg.traverse_time / dt)),
            q_home,
        )
        q_ref = run_segment(
            "advance",
            CartesianMinJerk(p_hover, r_press, p_pre, r_press, int(cfg.descend_time / dt)),
            q_ref,
        )

        # --- touch ----------------------------------------------------------
        # From here on the tool is driven along a single world direction (the
        # pressing axis) while the lateral position and the orientation stay
        # pinned to the plate centre.  Tracking the *full* pose (rather than
        # only the axial coordinate) is what stops the redundant 7-DOF arm from
        # drifting along the null space of the axial Jacobian row.
        q_ref = self.kin.ik(q_ref, p_pre, r_press, iters=200)
        x_cmd = float(axis @ p_pre)

        def pose_at(x: float) -> np.ndarray:
            return face + axis * (x - float(axis @ face))

        for _ in range(int(round(0.8 / dt))):
            x_cmd += cfg.approach_speed * dt
            q_ref = self._follow(pose_at(x_cmd), r_press, q_ref, iters=4)
            self.step_physics()
            record("touch", pose_at(x_cmd))
            if self.normal_force() > CONTACT_THRESHOLD:
                break

        # --- press: force ramp ----------------------------------------------
        n_press = int(round(cfg.press_time / dt))
        force_start = max(self.normal_force(), 0.0)
        x_hi = float(axis @ face) + scene.tool.stroke
        x_lo = float(axis @ face) - 0.01
        for k in range(n_press):
            frac = float(min(1.0, (k + 1) / max(int(0.35 * n_press), 1)))
            state["target"] = force_start + (force_sp - force_start) * frac
            dz = self.admittance.step(self.normal_force(), state["target"])
            x_cmd = float(np.clip(x_cmd + dz, x_lo, x_hi))
            q_ref = self._follow(pose_at(x_cmd), r_press, q_ref, iters=4)
            self.step_physics()
            record("press", pose_at(x_cmd))

        # --- hold ------------------------------------------------------------
        state["target"] = force_sp
        for _ in range(int(round(cfg.hold_time / dt))):
            dz = self.admittance.step(self.normal_force(), force_sp)
            x_cmd = float(np.clip(x_cmd + dz, x_lo, x_hi))
            q_ref = self._follow(pose_at(x_cmd), r_press, q_ref, iters=4)
            self.step_physics()
            record("hold", pose_at(x_cmd))

        # --- retract ----------------------------------------------------------
        p_now, _ = self.kin.pose()
        q_ref = run_segment(
            "retract",
            CartesianMinJerk(p_now, r_press, p_hover, r_press, int(cfg.retract_time / dt)),
            q_ref,
        )

        arrays = {k: np.asarray(v, dtype=np.float64) for k, v in log.items()}
        arrays["force"] = arrays["force"].reshape(-1, 3)
        arrays["qpos"] = arrays["qpos"].reshape(-1, 7)
        arrays["qvel"] = arrays["qvel"].reshape(-1, 7)
        arrays["tcp"] = arrays["tcp"].reshape(-1, 3)
        arrays["phase"] = arrays["phase"].astype(np.int8)
        arrays["axis"] = axis

        frame_idx = np.array([i for i, _ in frame_records], dtype=int)
        images = (
            np.stack([img for _, img in frame_records]).astype(np.uint8)
            if frame_records
            else np.zeros((0, cfg.render_size, cfg.render_size, 3), np.uint8)
        )

        hold_mask = arrays["phase"] == PHASE_ID["hold"]
        hold_force = arrays["force_n"][hold_mask]
        steady = hold_force[int(0.4 * len(hold_force)):] if len(hold_force) else np.array([0.0])
        mean_hold = float(np.mean(steady)) if len(steady) else 0.0
        rel_err = abs(mean_hold - force_sp) / force_sp
        peak = float(np.max(np.abs(arrays["force_n"])))
        late = arrays["phase"] >= PHASE_ID["advance"]
        ik_err = float(np.max(arrays["ik_err"][late])) if np.any(late) else 0.0
        hold_ik = float(np.max(arrays["ik_err"][hold_mask])) if np.any(hold_mask) else 0.0
        saturated = float(np.max(arrays["compression"])) >= scene.tool.stroke * 0.95
        valid = bool(
            rel_err <= 0.12
            and peak < cfg.max_force
            and hold_ik < 0.02
            and not saturated
        )
        notes = (
            f"rel_err={rel_err:.3f} peak={peak:.1f} ik_err_hold={hold_ik:.4f} "
            f"ik_err_max={ik_err:.4f} n={state['steps']}"
        )

        return Episode(
            template=template,
            force_sp=float(force_sp),
            pad_offset=np.asarray(pad_offset_of(scene, self.model), dtype=float),
            valid=valid,
            log=arrays,
            images=images,
            frame_idx=frame_idx,
            camera=cam,
            notes=notes,
        )


def pad_offset_of(scene: SceneConfig, model: mujoco.MjModel) -> tuple[float, float]:
    """Current plate displacement relative to its nominal pose."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pdl_pad")
    return (float(model.body_pos[bid][1] - scene.pad.y), float(model.body_pos[bid][2] - scene.pad.z))


def select_frames(episode: Episode, n_advance: int, n_press: int, n_hold: int) -> np.ndarray:
    """Pick a balanced frame subset from an episode.

    Frames are chosen by phase so that two episodes executed at different
    setpoints are compared at the same phase (and, for press/hold, at the same
    normalised progress through the phase).
    """
    phase_of = episode.log["phase"][episode.frame_idx]
    choices: list[np.ndarray] = []
    for name, count in (("advance", n_advance), ("press", n_press), ("hold", n_hold)):
        idx = np.where(phase_of == PHASE_ID[name])[0]
        if len(idx) == 0:
            continue
        if name == "advance":
            # spread the stored pre-contact frames over the whole approach: a
            # mix of far and near negatives keeps the onset task non-trivial
            take = np.linspace(0, len(idx) - 1, min(count, len(idx))).round().astype(int)
            idx = idx[take]
        else:
            take = np.linspace(0, len(idx) - 1, min(count, len(idx))).round().astype(int)
            idx = idx[take]
        choices.append(idx)
    if not choices:
        return np.zeros(0, dtype=int)
    return np.sort(np.concatenate(choices))
