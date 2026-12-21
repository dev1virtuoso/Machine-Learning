"""The grasp episode: approach the object, close the Galbot gripper on it, lift,
lower, release.

Each episode is one *grip-force setpoint* execution of a fixed task template
(object pose / radius, camera, lighting).  The two silicone pads bonded to the
inner faces of the Galbot fingers are the only compliant element: the gripper
closes until the pads are compressed by ``x`` and the resulting grip force is
``F = k * (x_left + x_right)``.  Two independent measurements are logged, exactly
as a real cell would:

* ``force_n``  — contact wrench between the pads and the object (what a wrist
  F/T sensor reports); this is the ground-truth label.
* ``sea_force`` — force implied by the pad deflection (``k x + c xdot``), an
  independent check that the silicone is really the transducer.

Phase timeline (control rate 500 Hz)::

    settle  -> home keyframe (gripper open)
    traverse-> straight-line TCP move to the pre-grasp pose (pregrasp_gap before the object)
    approach-> pre-grasp to the grasp pose (TCP at the object centre, gripper still open)
    close   -> grip-force servo ramps F from 0 to the setpoint (pads compress)
    hold    -> regulate the grip force at the setpoint (the labelled regime)
    lift    -> TCP rises by lift_height while the force servo holds the setpoint
    lower   -> TCP back down to the grasp pose
    release -> gripper opens, pads decompress, object is left on the table
    retract -> TCP back to the pre-grasp pose
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from pdl_openarm.config import EnvConfig, SceneConfig
from pdl_openarm.sim.controller import CartesianMinJerk, GripForceServo
from pdl_openarm.sim.kinematics import ArmKinematics
from pdl_openarm.sim.scene import (
    GRIP_ACTUATOR,
    GRIP_JOINT,
    OBJECT_BODY,
    OBJECT_GEOM,
    OBJECT_JOINT,
    PAD_GEOM,
    PAD_JOINT,
    TOOL_TCP,
    build_model,
    set_object_pose,
    set_scene_variation,
    update_silicone_visual,
)

PHASES = ("settle", "traverse", "approach", "close", "hold", "lift", "lower",
          "release", "retract")
PHASE_ID = {name: idx for idx, name in enumerate(PHASES)}
ID_PHASE = {idx: name for name, idx in PHASE_ID.items()}

CONTACT_THRESHOLD = 0.5   # N, force at which the pads count as touching


@dataclass
class Episode:
    """One execution of a template at one grip-force setpoint."""

    template: int
    force_sp: float
    pad_offset: np.ndarray
    valid: bool
    log: dict[str, np.ndarray]
    images: np.ndarray = field(default_factory=lambda: np.zeros((0, 1, 1, 3), np.uint8))
    frame_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    camera: str = "cam_grasp"
    notes: str = ""

    @property
    def n_frames(self) -> int:
        return int(self.images.shape[0])

    def hold_force(self) -> np.ndarray:
        mask = self.log["phase"] == PHASE_ID["hold"]
        return self.log["force_n"][mask]


class GraspEnv:
    """MuJoCo environment around the OpenArm cell + Galbot gripper with silicone pads."""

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
        self.kin = ArmKinematics(self.model, self.data, tcp_site=TOOL_TCP)
        self.key_home = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.camera = camera or self.cfg.scene.primary_camera
        self._renderer: mujoco.Renderer | None = None
        self._render_enabled = render

        self.grip_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, GRIP_JOINT)
        self.grip_qadr = int(self.model.jnt_qposadr[self.grip_joint])
        self.grip_dof = int(self.model.jnt_dofadr[self.grip_joint])
        self.grip_act = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIP_ACTUATOR)
        self.pad_joint = {s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, PAD_JOINT[s])
                          for s in ("r", "l")}
        self.pad_qadr = {s: int(self.model.jnt_qposadr[j]) for s, j in self.pad_joint.items()}
        self.pad_dof = {s: int(self.model.jnt_dofadr[j]) for s, j in self.pad_joint.items()}
        self.pad_geom = {s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, PAD_GEOM[s])
                         for s in ("r", "l")}
        self.pad_geoms = set(self.pad_geom.values())
        self.object_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY)
        self.object_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, OBJECT_GEOM)
        self.object_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, OBJECT_JOINT)
        self.object_qadr = int(self.model.jnt_qposadr[self.object_joint])

        #: optional hook ``fn(env, phase)`` called after every control step
        self.step_callback = None
        self.grip_servo = GripForceServo(
            gain=self.cfg.grip_servo_gain,
            max_rate=self.cfg.grip_servo_max_rate,
            free_rate=self.cfg.free_close_rate,
            open_rate=self.cfg.open_rate,
            open_angle=self.cfg.scene.gripper.open_angle,
            close_angle=self.cfg.scene.gripper.close_angle,
            dt=self.cfg.control_dt,
        )
        self._steps_per_control = max(int(round(self.cfg.control_dt / self.model.opt.timestep)), 1)
        self._frame_every = max(int(round(1.0 / (self.cfg.record_hz * self.cfg.control_dt))), 1)
        self._grip_cmd = self.cfg.scene.gripper.open_angle
        self._obj_z0 = 0.0

        # -- low level control (arm only; the gripper has its own stock servo) --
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
        # the pad sliders are unactuated: never feed forward their own weight
        for dof in self.pad_dof.values():
            data.qfrc_applied[dof] = 0.0
        if self._torque_mode:
            for dof in self.pad_dof.values():
                data.qfrc_applied[dof] = 0.0
        for _ in range(n or self._steps_per_control):
            mujoco.mj_step(self.model, data)
        self._sync_pad_visual()

    # -- sensing -----------------------------------------------------------
    def grip_force(self) -> float:
        """Measured grip force: normal contact wrench on the two pads (N).

        Sum of the normal components of every pad-object contact, so it is the
        force a wrist F/T sensor (or a pad load cell) would report, independent
        of the silicone spring model used to render the deformation.
        """
        total = 0.0
        contact = self.data.contact
        ncon = int(self.data.ncon)
        for i in range(ncon):
            c = contact[i]
            if c.geom1 not in self.pad_geoms and c.geom2 not in self.pad_geoms:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            total += abs(float(wrench[0]))
        return total

    def pad_force(self, side: str) -> float:
        """Force implied by the silicone spring on one side (N)."""
        sil = self.cfg.scene.silicone
        x = float(self.data.qpos[self.pad_qadr[side]])
        xd = float(self.data.qvel[self.pad_dof[side]])
        return sil.stiffness * x + sil.damping * xd

    def spring_force(self) -> float:
        return self.pad_force("r") + self.pad_force("l")

    def pad_compression(self) -> dict[str, float]:
        return {s: float(self.data.qpos[self.pad_qadr[s]]) for s in ("r", "l")}

    def compression(self) -> float:
        return sum(self.pad_compression().values())

    def grip_angle(self) -> float:
        return float(self.data.qpos[self.grip_qadr])

    def grip_opening(self) -> float:
        """Distance between the unloaded finger faces at the current angle (m)."""
        g = self.cfg.scene.gripper
        return g.open_width + (g.close_width - g.open_width) * (
            self.grip_angle() - g.open_angle) / (g.close_angle - g.open_angle)

    def object_z(self) -> float:
        return float(self.data.xpos[self.object_body][2])

    def object_pose(self) -> np.ndarray:
        return self.data.xpos[self.object_body].copy()

    # -- reset -------------------------------------------------------------
    def reset(
        self,
        pad_offset: tuple[float, float] | None = None,
        yaw: float = 0.0,
        variation: dict | None = None,
        radius: float | None = None,
    ) -> None:
        """Reset the episode; ``variation`` applies per-template scene nuisance."""
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_home)
        set_object_pose(self.model, self.data, self.cfg.scene,
                        pad_offset or (0.0, 0.0), radius=radius)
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
        # gripper starts open, pads unloaded
        self.data.qpos[self.grip_qadr] = self.cfg.scene.gripper.open_angle
        self.data.qvel[self.grip_dof] = 0.0
        for s in ("r", "l"):
            self.data.qpos[self.pad_qadr[s]] = 0.0
            self.data.qvel[self.pad_dof[s]] = 0.0
        self.grip_servo.reset(self.cfg.scene.gripper.open_angle)
        self._grip_cmd = self.cfg.scene.gripper.open_angle
        self.data.ctrl[self.grip_act] = self._grip_cmd
        mujoco.mj_forward(self.model, self.data)
        self.q_des = self.kin.joint_positions()
        self.command(self.q_des)
        update_silicone_visual(self.model, self.cfg.scene, {"r": 0.0, "l": 0.0})
        self._obj_z0 = self.object_z()
        adr = self.object_qadr
        obj = self.cfg.scene.object
        self._obj_offset = (float(self.data.qpos[adr]) - obj.x,
                            float(self.data.qpos[adr + 1]) - obj.y,
                            float(self.model.geom_size[self.object_geom, 1]))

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

    # -- grip force servo ---------------------------------------------------
    def _update_grip(self, target: float, open_loop: bool = False) -> None:
        """Advance the grip-force servo one control step and write the command."""
        g = self.cfg.scene.gripper
        # feedback on the silicone spring force: it is smooth, whereas the
        # contact wrench flickers when the cylinder micro-slips
        self._grip_cmd = self.grip_servo.step(
            target, self.spring_force(), self._grip_cmd, angle=self.grip_angle(),
            open_loop=open_loop,
        )
        self._grip_cmd = float(np.clip(self._grip_cmd, g.open_angle, g.close_angle))
        self.data.ctrl[self.grip_act] = self._grip_cmd

    def _sync_pad_visual(self) -> None:
        update_silicone_visual(self.model, self.cfg.scene, self.pad_compression())

    # -- episode ------------------------------------------------------------
    def run_episode(
        self,
        force_sp: float,
        record_frames: bool = True,
        camera: str | None = None,
        template: int = 0,
        max_control_steps: int = 9000,
    ) -> Episode:
        cfg = self.cfg
        dt = cfg.control_dt
        cam = camera or self.camera
        scene = cfg.scene
        sil = scene.silicone

        for _ in range(int(round(cfg.settle_time / dt))):
            self.step_physics()

        q_home = self.kin.joint_positions()
        p_home, r_home = self.kin.pose()
        axis = self.kin.press_axis().copy()
        axis /= np.linalg.norm(axis)
        obj_pose = self.object_pose()
        # grasp the upper part of the standing cylinder: the lower finger has to
        # clear the table (half the 0.125 m opening is below the TCP)
        # the pad centre is `grasp_offset` behind the TCP: put the TCP that far
        # ahead so the pads are centred on the cylinder's widest point
        p_grasp = np.array([obj_pose[0], obj_pose[1],
                            scene.table_top + scene.object.grasp_height]) + axis * cfg.grasp_offset
        p_pre = p_grasp - axis * cfg.pregrasp_gap

        q_pre = self.kin.ik(q_home, p_pre, r_home, iters=500, damping=0.02, max_step=0.05)
        ep_pre, er_pre = self.kin.ik_error(q_pre, p_pre, r_home)
        if ep_pre > 5e-3 or er_pre > 0.02:
            raise RuntimeError(f"pre-grasp IK did not converge (pos {ep_pre:.4f} m, rot {er_pre:.3f} rad)")
        q_grasp = self.kin.ik(q_pre, p_grasp, r_home, iters=500, damping=0.02, max_step=0.05)
        ep_g, er_g = self.kin.ik_error(q_grasp, p_grasp, r_home)
        if ep_g > 5e-3 or er_g > 0.02:
            raise RuntimeError(f"grasp IK did not converge (pos {ep_g:.4f} m, rot {er_g:.3f} rad)")

        log: dict[str, list] = {k: [] for k in (
            "t", "phase", "force", "force_n", "compression", "sea_force",
            "qpos", "qvel", "tcp", "cmd", "ik_err", "target", "grip_cmd",
            "grip_angle", "object_z", "pad_r", "pad_l",
        )}
        frame_records: list[tuple[int, np.ndarray]] = []
        state = {"next_frame": 0, "steps": 0, "t": 0.0, "target": 0.0, "object_z_peak": self._obj_z0}

        def record(phase: str, p_des: np.ndarray) -> None:
            p_meas, _ = self.kin.pose()
            comp = self.pad_compression()
            log["t"].append(state["t"])
            log["phase"].append(PHASE_ID[phase])
            log["force"].append([0.0, self.grip_force(), 0.0])
            log["force_n"].append(self.grip_force())
            log["compression"].append(comp["r"] + comp["l"])
            log["sea_force"].append(self.spring_force())
            log["qpos"].append(self.kin.joint_positions())
            log["qvel"].append(self.kin.joint_velocities())
            log["tcp"].append(p_meas)
            log["cmd"].append(float(axis @ np.asarray(p_des)))
            log["ik_err"].append(float(np.linalg.norm(np.asarray(p_des) - p_meas)))
            log["target"].append(float(state["target"]))
            log["grip_cmd"].append(self._grip_cmd)
            log["grip_angle"].append(self.grip_angle())
            log["object_z"].append(self.object_z())
            log["pad_r"].append(comp["r"])
            log["pad_l"].append(comp["l"])
            state["object_z_peak"] = max(state["object_z_peak"], self.object_z())
            if (
                record_frames
                and self._render_enabled
                and state["steps"] >= state["next_frame"]
            ):
                self._sync_pad_visual()
                frame_records.append((len(log["t"]) - 1, self.render(cam)))
                state["next_frame"] = state["steps"] + self._frame_every
            state["t"] += dt
            state["steps"] += 1
            if self.step_callback is not None:
                self.step_callback(self, phase)

        def run_segment(name: str, segment: CartesianMinJerk, q0: np.ndarray,
                        target: float | None = None,
                        grip_to: float | None = None) -> np.ndarray:
            q = q0.copy()
            while not segment.done() and state["steps"] < max_control_steps:
                p_des, r_des = segment.step()
                q = self._follow(p_des, r_des, q, iters=4)
                if target is not None:
                    state["target"] = target
                    self._update_grip(target)
                if grip_to is not None:
                    # open-loop pre-close: the fingers close while the arm
                    # approaches, stopping short of the object
                    self._grip_cmd = min(grip_to, self._grip_cmd + cfg.preclose_rate * dt)
                    self.data.ctrl[self.grip_act] = self._grip_cmd
                self.step_physics()
                record(name, p_des)
            return q

        def hold_position(name: str, n_steps: int, q_ref: np.ndarray,
                          target_fn) -> np.ndarray:
            q = q_ref.copy()
            for k in range(n_steps):
                if state["steps"] >= max_control_steps:
                    break
                p_des, r_des = self.kin.forward(q)
                self.command(q)
                target = float(target_fn(k, n_steps))
                state["target"] = target
                self._update_grip(target)
                self.step_physics()
                record(name, p_des)
            return q

        # --- approach -----------------------------------------------------
        q_ref = run_segment(
            "traverse",
            CartesianMinJerk(p_home, r_home, p_pre, r_home, int(cfg.traverse_time / dt)),
            q_home,
        )
        # angle at which the pad surfaces just touch the object, from the
        # measured linear relation gap(q) = gap0 - slope * q
        g = scene.gripper
        gap0 = g.open_width - 2.0 * sil.thickness
        radius = float(self.model.geom_size[self.object_geom, 1])
        q_touch = (gap0 - 2.0 * radius) / g.pad_gap_slope
        q_preclose = float(np.clip(q_touch - cfg.preclose_margin / g.pad_gap_slope,
                                   g.open_angle, g.close_angle))
        q_ref = run_segment(
            "approach",
            CartesianMinJerk(p_pre, r_home, p_grasp, r_home, int(cfg.approach_time / dt)),
            q_ref, grip_to=q_preclose,
        )

        # --- close: ramp the grip force to the setpoint --------------------
        n_close = int(round(cfg.close_time / dt))
        n_ramp = max(int(round(cfg.grip_ramp_fraction * n_close)), 1)
        q_ref = hold_position("close", n_close, q_ref,
                              lambda k, n: force_sp * min(1.0, (k + 1) / n_ramp))

        # --- hold: regulate at the setpoint ---------------------------------
        q_ref = hold_position("hold", int(round(cfg.hold_time / dt)), q_ref,
                              lambda k, n: force_sp)

        # --- lift: carry the object up --------------------------------------
        p_lift = p_grasp + np.array([0.0, 0.0, cfg.lift_height])
        q_ref = run_segment(
            "lift",
            CartesianMinJerk(p_grasp, r_home, p_lift, r_home, int(cfg.lift_time / dt)),
            q_ref, target=force_sp,
        )

        # --- lower ------------------------------------------------------------
        q_ref = run_segment(
            "lower",
            CartesianMinJerk(p_lift, r_home, p_grasp, r_home, int(cfg.lower_time / dt)),
            q_ref, target=force_sp,
        )

        # --- release: open the gripper ----------------------------------------
        def released(k: int, n: int) -> float:
            return 0.0
        q_ref = hold_position("release", int(round(cfg.release_time / dt)), q_ref,
                              released)

        # --- retract ----------------------------------------------------------
        q_ref = run_segment(
            "retract",
            CartesianMinJerk(p_grasp, r_home, p_pre, r_home, int(cfg.retract_time / dt)),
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
        late = arrays["phase"] >= PHASE_ID["approach"]
        ik_err = float(np.max(arrays["ik_err"][late])) if np.any(late) else 0.0
        hold_ik = float(np.max(arrays["ik_err"][hold_mask])) if np.any(hold_mask) else 0.0
        per_pad = np.maximum(arrays["pad_r"], arrays["pad_l"])
        saturated = float(np.max(per_pad)) >= sil.stroke * 0.95
        lifted = float(state["object_z_peak"] - self._obj_z0)
        carry = lifted >= cfg.object_lift_tolerance
        valid = bool(
            rel_err <= 0.12
            and peak < cfg.max_grip_force
            and hold_ik < 0.02
            and not saturated
            and carry
        )
        notes = (
            f"rel_err={rel_err:.3f} peak={peak:.1f} ik_err_hold={hold_ik:.4f} "
            f"ik_err_max={ik_err:.4f} lift={lifted * 1000:.1f}mm n={state['steps']}"
        )

        return Episode(
            template=template,
            force_sp=float(force_sp),
            pad_offset=np.asarray(self._obj_offset, dtype=float),
            valid=valid,
            log=arrays,
            images=images,
            frame_idx=frame_idx,
            camera=cam,
            notes=notes,
        )


def select_frames(episode: Episode, n_approach: int, n_close: int, n_hold: int) -> np.ndarray:
    """Pick a balanced frame subset from an episode (by phase)."""
    phase_of = episode.log["phase"][episode.frame_idx]
    choices: list[np.ndarray] = []
    for name, count in (("approach", n_approach), ("close", n_close), ("hold", n_hold)):
        idx = np.where(phase_of == PHASE_ID[name])[0]
        if len(idx) == 0:
            continue
        take = np.linspace(0, len(idx) - 1, min(count, len(idx))).round().astype(int)
        choices.append(idx[take])
    if not choices:
        return np.zeros(0, dtype=int)
    return np.sort(np.concatenate(choices))
