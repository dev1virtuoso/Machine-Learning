"""OpenArm v2 MuJoCo digital twin: kinematics, actuation, contacts, rendering.

The class implements the :class:`~lowrank_vla.sim.base.Embodiment` protocol on
top of the official ``enactic/openarm_mujoco`` MJCF (v2, 7-DoF per arm).  It is
the single place where the project touches real robot description data:

* joint limits, inertias, collision meshes and actuator force ranges come from
  the official model;
* the Jacobian is computed by MuJoCo at the grasp point (``mj_jacSite``), not
  from idealised link lengths;
* the environment can be stepped with position control (the official actuator
  model) or with torque control (converted to MuJoCo motors, the hardware's MIT
  mode), both respecting the official force limits;
* observations are rendered from the official OpenArm Cell camera and lighting.

Only the named arm is driven; the other arm is held at its home keyframe.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ...config import OpenArmCfg
from ..base import Embodiment
from ..kinematics import _matrix_to_quat, damped_pinv

__all__ = ["OpenArmModel"]


def _mj():
    try:
        import mujoco  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "The OpenArm backend requires MuJoCo. Install with: pip install -e '.[openarm]'"
        ) from exc
    return mujoco


class OpenArmModel(Embodiment):
    """A single OpenArm v2 arm inside the official MuJoCo Cell environment."""

    kind = "mujoco"

    #: Gripper joint targets for the right/left finger (metres of finger travel).
    GRIPPER_OPEN = 0.0
    GRIPPER_CLOSED = -0.70

    def __init__(self, cfg: OpenArmCfg | None = None) -> None:
        from .spec import OpenArmSpecOptions, build_spec  # noqa: PLC0415

        self.cfg = cfg or OpenArmCfg()
        self.mj = _mj()
        self.side = self.cfg.arm_side.lower()
        if self.side not in ("right", "left"):
            raise ValueError(f"openarm.arm_side must be right|left, got {self.side!r}")
        self.name = f"OPENARM_{self.side.upper()}"
        self.damping = 0.05
        self.n_joints = 7
        self.action_dim = 7

        self.spec = build_spec(OpenArmSpecOptions.from_config(self.cfg))
        self.model = self.spec.compile()
        self.data = self.mj.MjData(self.model)
        self._scratch = self.mj.MjData(self.model)

        if self.cfg.timestep is not None:
            self.model.opt.timestep = float(self.cfg.timestep)
        self.timestep = float(self.model.opt.timestep)
        self.substeps = max(1, int(round(float(self.cfg.control_dt) / self.timestep)))

        self._resolve_indices()
        self._load_home()
        self._setup_actuators()
        self._crop_px: tuple[int, int, int, int] | None = None
        self._renderer = None
        self.render_backend: str = "uninitialised"
        self.last_render_size = int(self.cfg.render_size)

        # Initial state: home pose, task objects at their default positions.
        self.mj.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        self.mj.mj_forward(self.model, self.data)
        self._compute_crop()

        self._object_shape: dict[str, str] = {"target": "cube", "distractor": "cube"}
        self._last_tau: np.ndarray | None = None
        self._last_tau_sat = 0.0
        self._last_act_sat = 0.0

    # ------------------------------------------------------------------ setup
    def _resolve_indices(self) -> None:
        mj, m, sd = self.mj, self.model, self.side

        def jid(name: str) -> int:
            i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            if i < 0:
                raise RuntimeError(f"joint {name!r} not found in OpenArm MJCF")
            return int(i)

        def aid(name: str) -> int:
            i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, name)
            if i < 0:
                raise RuntimeError(f"actuator {name!r} not found in OpenArm MJCF")
            return int(i)

        self.joint_names = [f"openarm_{sd}_joint{i}" for i in range(1, 8)]
        self.joint_ids = np.array([jid(n) for n in self.joint_names], dtype=np.intp)
        self.qpos_idx = m.jnt_qposadr[self.joint_ids].astype(np.intp)
        self.dof_idx = m.jnt_dofadr[self.joint_ids].astype(np.intp)
        self.actuator_names = [f"{sd}_joint{i}_ctrl" for i in range(1, 8)]
        self.actuator_ids = np.array([aid(n) for n in self.actuator_names], dtype=np.intp)

        self.finger_joint = jid(f"openarm_{sd}_finger_joint1")
        self.finger_qpos = int(m.jnt_qposadr[self.finger_joint])
        self.finger_actuator = aid(f"{sd}_finger1_ctrl")
        self.finger_range = (
            float(m.jnt_range[self.finger_joint, 0]),
            float(m.jnt_range[self.finger_joint, 1]),
        )

        site_name = f"openarm_{sd}_tool_point"
        sid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, site_name)
        if sid < 0:
            raise RuntimeError(f"tool site {site_name!r} missing from the compiled scene")
        self.site_id = int(sid)

        self.body_ids = []
        for i in range(1, 7):
            bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f"openarm_{sd}_link{i}")
            if bid >= 0:
                self.body_ids.append(int(bid))
        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f"openarm_{sd}_ee_base_link")
        if bid >= 0:
            self.body_ids.append(int(bid))

        self.camera_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, self.cfg.camera)
        if self.camera_id < 0:
            names = [
                mj.mj_id2name(m, mj.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)
            ]
            raise RuntimeError(
                f"camera {self.cfg.camera!r} not in the OpenArm MJCF; available: {names}"
            )

        # Cache collision-class geometry ids so the per-step contact
        # classification is O(contacts) instead of string lookups.
        self._table_geom_ids: set[int] = set()
        self._arm_geom_ids: set[int] = set()
        self._finger_geom_ids: set[int] = set()
        self._object_geom_ids: set[int] = set()
        for gid in range(m.ngeom):
            name = mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, gid) or ""
            if name in ("cell_table_col", "cell_white_sheet_col", "table_left_ramp",
                        "table_right_ramp", "table_front_ramp"):
                self._table_geom_ids.add(gid)
            elif name.startswith(("openarm_task_",)):
                self._object_geom_ids.add(gid)
            elif "finger" in name:
                self._finger_geom_ids.add(gid)
            elif name.startswith(("link", "ee_base_link", "base_link")):
                self._arm_geom_ids.add(gid)

        # Arm self-collision is disabled for speed and scope: the task is a
        # reach-to-pre-grasp on a table, not contact-rich manipulation, and the
        # Cell arm has many convex collision meshes per link.  Table and task
        # object collisions are still resolved.  Arm geoms get contype=2 so
        # arm-arm pairs never match, while arm-table/object pairs still do.
        for gid in self._arm_geom_ids | self._finger_geom_ids:
            m.geom_contype[gid] = 2
            m.geom_conaffinity[gid] = 1

        self.object_layout: dict[str, dict[str, Any]] = {}
        for slot in ("target", "distractor"):
            body_name = f"openarm_task_{slot}"
            bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body_name)
            if bid < 0:
                continue
            # Free joint: MuJoCo names it "<body>_joint" by default.
            jid_free = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{body_name}_joint")
            if jid_free < 0:
                for j in range(m.njnt):
                    if int(m.jnt_bodyid[j]) == int(bid) and m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
                        jid_free = j
                        break
            if jid_free < 0:
                continue
            geoms = {}
            for shape in ("box", "cyl"):
                gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, f"{body_name}_{shape}")
                if gid >= 0:
                    geoms[shape] = int(gid)
            self.object_layout[slot] = {
                "body": int(bid),
                "qpos": int(m.jnt_qposadr[jid_free]),
                "dof": int(m.jnt_dofadr[jid_free]),
                "geoms": geoms,
            }

    def _load_home(self) -> None:
        mj, m = self.mj, self.model
        self.home_key_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_KEY, "home")
        if self.home_key_id < 0:
            self.home_key_id = -1
            self.home = np.zeros(self.n_joints)
        else:
            self.home = np.asarray(m.key_qpos[self.home_key_id][self.qpos_idx], dtype=np.float64)
        self.lower = np.asarray(m.jnt_range[self.joint_ids, 0], dtype=np.float64)
        self.upper = np.asarray(m.jnt_range[self.joint_ids, 1], dtype=np.float64)
        self.home = self.clip(self.home)

    def _setup_actuators(self) -> None:
        mj, m = self.mj, self.model
        self._pd_kp = np.array(m.actuator_gainprm[self.actuator_ids, 0], dtype=np.float64)
        self._pd_kv = np.array(-m.actuator_biasprm[self.actuator_ids, 1], dtype=np.float64)
        self._force_lo = np.array(m.actuator_forcerange[self.actuator_ids, 0], dtype=np.float64)
        self._force_hi = np.array(m.actuator_forcerange[self.actuator_ids, 1], dtype=np.float64)
        self.control_mode = self.cfg.control_mode.lower()
        if self.control_mode not in ("position", "effort"):
            raise ValueError(f"openarm.control_mode must be position|effort, got {self.control_mode!r}")
        if self.control_mode == "effort":
            # Convert the official position actuators into torque motors at
            # runtime (same actuator set, same force limits). The PD law then
            # lives in software, mirroring the hardware's MIT controller.
            for i in self.actuator_ids:
                m.actuator_gaintype[i] = int(mj.mjtGain.mjGAIN_FIXED)
                m.actuator_biastype[i] = int(mj.mjtBias.mjBIAS_NONE)
                m.actuator_dyntype[i] = int(mj.mjtDyn.mjDYN_NONE)
                m.actuator_gainprm[i, :] = 0.0
                m.actuator_gainprm[i, 0] = 1.0
                m.actuator_biasprm[i, :] = 0.0
                m.actuator_ctrllimited[i] = 1
                m.actuator_ctrlrange[i] = m.actuator_forcerange[i]
            mj.mj_setConst(m, self.data) if hasattr(mj, "mj_setConst") else None

    def _compute_crop(self) -> None:
        from .render import crop_window  # noqa: PLC0415
        from .spec import TASK_GRASP_OFFSET, TASK_OBJECT_HALF_HEIGHT, TASK_SURFACE_Z

        plane_z = TASK_SURFACE_Z + TASK_OBJECT_HALF_HEIGHT + TASK_GRASP_OFFSET
        try:
            self._crop_px = crop_window(
                self.model,
                self.data,
                self.camera_id,
                tuple(float(v) for v in self.cfg.crop),
                plane_z,
                int(self.cfg.render_size),
            )
        except Exception:
            # A broken crop should not make kinematics unusable; rendering will
            # raise a clear error later if it is actually requested.
            self._crop_px = None

    # ---------------------------------------------------------------- protocol
    @property
    def task_rotation(self) -> np.ndarray:
        """Natural grasp orientation of this arm (fingers forward at home)."""
        return self.fk(self.home)[1].copy()

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64), self.lower, self.upper)

    def in_limits(self, q: np.ndarray) -> bool:
        q = np.asarray(q, dtype=np.float64)
        return bool(np.all(q >= self.lower - 1e-9) and np.all(q <= self.upper + 1e-9))

    def _kinematics(self, q: np.ndarray) -> Any:
        d = self._scratch
        d.qpos[self.qpos_idx] = self.clip(q)
        self.mj.mj_kinematics(self.model, d)
        self.mj.mj_comPos(self.model, d)
        return d

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self._kinematics(q)
        return (
            np.asarray(d.site_xpos[self.site_id], dtype=np.float64).copy(),
            np.asarray(d.site_xmat[self.site_id], dtype=np.float64).reshape(3, 3).copy(),
        )

    def ee_pose(self, q: np.ndarray) -> np.ndarray:
        p, R = self.fk(q)
        w, x, y, z = _matrix_to_quat(R)
        return np.concatenate([p, [w, x, y, z]])

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        d = self._kinematics(q)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        self.mj.mj_jacSite(self.model, d, jacp, jacr, self.site_id)
        return np.vstack([jacp[:, self.dof_idx], jacr[:, self.dof_idx]])

    def twist_to_joint_velocity(self, q: np.ndarray, twist: np.ndarray) -> np.ndarray:
        return damped_pinv(self.jacobian(q), self.damping) @ np.asarray(twist, dtype=np.float64)

    def joint_positions(self, q: np.ndarray) -> np.ndarray:
        d = self._kinematics(q)
        pts = [np.asarray(d.xpos[bid], dtype=np.float64) for bid in self.body_ids]
        pts.append(np.asarray(d.site_xpos[self.site_id], dtype=np.float64))
        return np.stack(pts)

    # ------------------------------------------------------------------- state
    @property
    def q(self) -> np.ndarray:
        return np.asarray(self.data.qpos[self.qpos_idx], dtype=np.float64).copy()

    @property
    def qvel(self) -> np.ndarray:
        return np.asarray(self.data.qvel[self.dof_idx], dtype=np.float64).copy()

    @property
    def gripper(self) -> float:
        return float(self.data.qpos[self.finger_qpos])

    def gripper_target(self, signal: float) -> float:
        """Map a policy gripper activation in [0, 1] to a finger joint target."""
        s = float(np.clip(signal, 0.0, 1.0))
        lo = min(self.GRIPPER_OPEN, self.GRIPPER_CLOSED)
        hi = max(self.GRIPPER_OPEN, self.GRIPPER_CLOSED)
        return float(np.clip(self.GRIPPER_OPEN + s * (self.GRIPPER_CLOSED - self.GRIPPER_OPEN), lo, hi))

    def reset(self, q: np.ndarray | None = None, gripper_signal: float = 0.0) -> None:
        """Reset the arm (objects keep their current free-joint state)."""
        mj, m, d = self.mj, self.model, self.data
        if self.home_key_id >= 0:
            mj.mj_resetDataKeyframe(m, d, self.home_key_id)
        else:
            mj.mj_resetData(m, d)
        if q is not None:
            d.qpos[self.qpos_idx] = self.clip(q)
        d.qpos[self.finger_qpos] = self.gripper_target(gripper_signal)
        d.qvel[:] = 0.0
        d.ctrl[self.actuator_ids] = d.qpos[self.qpos_idx]
        d.ctrl[self.finger_actuator] = d.qpos[self.finger_qpos]
        mj.mj_forward(m, d)

    def set_joint_state(self, q: np.ndarray, gripper: float | None = None) -> None:
        """Overwrite the arm state (used by the deployment self-test / replay)."""
        d = self.data
        d.qpos[self.qpos_idx] = self.clip(q)
        if gripper is not None:
            d.qpos[self.finger_qpos] = float(gripper)
        d.qvel[:] = 0.0
        self.mj.mj_forward(self.model, d)

    def settle(self, steps: int | None = None) -> None:
        """Hold the current targets so objects/contacts relax before observation."""
        steps = int(self.cfg.settle_steps if steps is None else steps)
        if steps <= 0:
            return
        q_hold = self.q
        g_hold = self.gripper
        for _ in range(steps):
            self.data.ctrl[self.actuator_ids] = q_hold
            self.data.ctrl[self.finger_actuator] = g_hold
            self.mj.mj_step(self.model, self.data)

    def place_object(
        self,
        slot: str,
        xy: np.ndarray | tuple[float, float],
        shape: str,
        color: str,
        z: float | None = None,
    ) -> None:
        """Position a task object and select its visible/colliding shape."""
        from .spec import COLORS, TASK_OBJECT_HALF_HEIGHT, TASK_SURFACE_Z  # noqa: PLC0415

        if slot not in self.object_layout:
            return
        layout = self.object_layout[slot]
        z = float(TASK_SURFACE_Z + TASK_OBJECT_HALF_HEIGHT if z is None else z)
        a = int(layout["qpos"])
        self.data.qpos[a : a + 3] = [float(xy[0]), float(xy[1]), z]
        self.data.qpos[a + 3 : a + 7] = [1.0, 0.0, 0.0, 0.0]
        dof = int(layout["dof"])
        self.data.qvel[dof : dof + 6] = 0.0
        rgba = COLORS[color]
        # Collision always uses the box geom: a cylinder-vs-sheet contact is
        # soft under the Cell contact parameters and slowly sinks, while the
        # box is stable.  The cylinder geom is toggled for *appearance* only,
        # which is all the language grounding needs.
        for name, gid in layout["geoms"].items():
            visible = name == ("box" if shape == "cube" else "cyl")
            self.model.geom_rgba[gid] = rgba if visible else (*rgba[:3], 0.0)
            if name == "box":
                self.model.geom_contype[gid] = 1
                self.model.geom_conaffinity[gid] = 1
            else:
                self.model.geom_contype[gid] = 0
                self.model.geom_conaffinity[gid] = 0
        self._object_shape[slot] = shape

    def object_position(self, slot: str) -> np.ndarray:
        layout = self.object_layout[slot]
        return np.asarray(self.data.qpos[int(layout["qpos"]) : int(layout["qpos"]) + 3]).copy()

    # ----------------------------------------------------------------- control
    def step_targets(
        self,
        q_target: np.ndarray,
        gripper_target: float,
        substeps: int | None = None,
    ) -> dict[str, float]:
        """Advance the physics by one control period toward joint targets."""
        mj, m, d = self.mj, self.model, self.data
        q_target = self.clip(q_target)
        g_target = float(
            np.clip(gripper_target, min(self.finger_range), max(self.finger_range))
        )
        n = int(self.substeps if substeps is None else substeps)
        sat = 0.0
        collision_force = 0.0
        if self.control_mode == "position":
            d.ctrl[self.actuator_ids] = q_target
            d.ctrl[self.finger_actuator] = g_target
            for _ in range(n):
                mj.mj_step(m, d)
            force = np.abs(np.asarray(d.actuator_force[self.actuator_ids], dtype=np.float64))
            span = np.maximum(np.abs(self._force_hi), np.abs(self._force_lo)) + 1e-9
            sat = float(np.max(force / span))
            self._last_act_sat = float(np.max(np.abs(d.actuator_force[self.actuator_ids])))
        else:
            for _ in range(n):
                q = self.q
                qv = self.qvel
                tau = self._pd_kp * (q_target - q) - self._pd_kv * qv
                tau = np.clip(tau, self._force_lo, self._force_hi)
                sat = max(sat, float(np.max(np.abs(tau) / (np.maximum(np.abs(self._force_hi), np.abs(self._force_lo)) + 1e-9))))
                q_act = q + (self._pd_kv / np.maximum(self._pd_kp, 1e-9)) * qv
                d.ctrl[self.actuator_ids] = q_act
                d.ctrl[self.finger_actuator] = g_target
                mj.mj_step(m, d)
            self._last_tau = tau
            self._last_tau_sat = sat
            self._last_act_sat = float(np.max(np.abs(tau)))
        mj.mj_forward(m, d)
        if collision_force == 0.0:
            collision_force = self._max_contact_force()
        info = self.contact_info()
        info.update(
            {
                "actuator_saturation": sat,
                "max_contact_force": collision_force,
                "limit_hits": float(
                    np.sum((self.q - self.lower < 0.01) | (self.upper - self.q < 0.01))
                ),
            }
        )
        return info

    def _max_contact_force(self) -> float:
        d = self.data
        best = 0.0
        for i in range(d.ncon):
            f = np.zeros(6)
            self.mj.mj_contactForce(self.model, d, i, f)
            best = max(best, float(np.linalg.norm(f[:3])))
        return best

    def contact_info(self) -> dict[str, float]:
        """Classify contacts into table / unintended-object collisions."""
        d = self.data
        table = 0
        objects = 0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            table += int((g1 in self._table_geom_ids and g2 in self._arm_geom_ids)
                         or (g2 in self._table_geom_ids and g1 in self._arm_geom_ids))
            if (g1 in self._object_geom_ids and g2 in self._arm_geom_ids
                    and g2 not in self._finger_geom_ids):
                objects += 1
            if (g2 in self._object_geom_ids and g1 in self._arm_geom_ids
                    and g1 not in self._finger_geom_ids):
                objects += 1
        return {
            "table_contacts": float(table),
            "object_contacts": float(objects),
            "collision": float(table > 0),
        }

    # --------------------------------------------------------------- rendering
    def _ensure_renderer(self) -> None:
        if self._renderer is not None:
            return
        from .render import make_renderer  # noqa: PLC0415
        from .spec import TASK_GRASP_OFFSET, TASK_OBJECT_HALF_HEIGHT, TASK_SURFACE_Z

        if self._crop_px is None:
            self._compute_crop()
        if self._crop_px is None:
            raise RuntimeError("cannot build the observation crop; check openarm.crop")
        plane_z = TASK_SURFACE_Z + TASK_OBJECT_HALF_HEIGHT + TASK_GRASP_OFFSET
        self._renderer, self.render_backend = make_renderer(
            self.model,
            self.cfg,
            self.cfg.camera,
            int(self.cfg.render_size),
            int(self.camera_id),
            self.data,
            tuple(float(v) for v in self.cfg.crop),
            plane_z,
        )

    def render_observation(self, image_size: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
        """Return the cropped Cell-camera observation as ``H x W x 3`` uint8."""
        from .render import resize_bilinear  # noqa: PLC0415

        self._ensure_renderer()
        assert self._crop_px is not None
        if self.render_backend == "native":
            full = self._renderer.render(self.data)
        else:
            full = self._renderer.render(self.data)
        u0, v0, u1, v1 = self._crop_px
        img = full[v0:v1, u0:u1]
        out = int(self.cfg.image_size if image_size is None else image_size)
        img = resize_bilinear(img, out)
        if rng is not None and self.cfg.randomize_lighting:
            img = _photometric_jitter(img, rng)
        return img

    def render_full(self, size: int = 480, camera: str | None = None) -> np.ndarray:
        """Full (uncropped) Cell view, useful for documentation and sanity checks."""
        from .render import NativeRenderer  # noqa: PLC0415

        r = NativeRenderer(self.model, int(size), camera or self.cfg.camera)
        try:
            return r.render(self.data)
        finally:
            r.close()

    def close(self) -> None:
        if self._renderer is not None and hasattr(self._renderer, "close"):
            self._renderer.close()
        self._renderer = None


def _photometric_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light brightness / contrast / colour jitter for the vision-domain ablation."""
    out = img.astype(np.float32) / 255.0
    gain = rng.uniform(0.85, 1.15)
    bias = rng.uniform(-0.06, 0.06)
    tint = rng.uniform(0.97, 1.03, size=3)
    out = out * gain * tint + bias
    out = np.clip(out, 0.0, 1.0)
    return (out * 255.0).astype(np.uint8)
