"""Compose the PDL grasp scene from the official OpenArm cell + Galbot gripper.

The scene is the official OpenArm v2 *cell* (bimanual arms on a vertical
lifter, workspace table at z = 1.005 m, lighting), with four additions applied
through the MuJoCo ``MjSpec`` API so the vendored descriptions stay untouched:

1. **Galbot gripper** — the official Galbot parallel-jaw gripper
   (``vendor/galbot_gripper``) replaces the OpenArm stock fingers on the right
   flange.  Its driven hinge and the five coupling equalities are the official
   ones; only the mount is ours.
2. **silicone pads** — one soft pad bonded to the inner face of each finger
   (``pdl_silicone_*``).  Each pad is a box on a prismatic spring joint along
   the closing axis: closing on an object compresses the pad by ``x`` and
   ``F = k * (x_left + x_right)`` is the grip force.  The pad geometry is
   re-scaled every control step (volume preserving), so *the grip force is
   visible* in the camera.
3. **grasp object** — a rigid cylinder standing on the cell table; it is picked
   up by closing the pads on it and friction, then lifted, lowered and
   released.
4. **cameras** — an elevated side view of the grasp (``cam_grasp``, primary),
   a second side view (``cam_side``) and a wide context view (``cam_wide``).

Frame conventions (MuJoCo, Z up, metres).  The gripper is mounted so that at
the home posture it points along world +x and the fingers open along world ±y::

    flange (openarm_right_ee_base_link)
      gripper base +x  -> flange -z  (approach direction)
      gripper base +y  -> flange +y  (finger opening axis)
    galbot_tcp          : nominal grasp point (between the two pads), 0.1465 m
                          along the approach axis from the gripper flange
    pdl_silicone_r/l    : pads, children of right_gripper_r/l_finger_link
    pdl_object          : table top + height/2 at ``ObjectSpec.x/y``
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from pdl_openarm.config import CameraSpec, SceneConfig

# --------------------------------------------------------------------------- #
# asset resolution
# --------------------------------------------------------------------------- #
_VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendor" / "openarm_v2"
_GRIPPER_DIR = Path(__file__).resolve().parent.parent / "vendor" / "galbot_gripper"

#: names used throughout the code base
FLANGE_BODY = "openarm_right_ee_base_link"
#: prefix MuJoCo's MjSpec.attach gives to every element of the attached gripper
GRIPPER_PREFIX = "pdlg_"
GRIPPER_ROOT = GRIPPER_PREFIX + "galbot_gripper_flange_link"
FINGER_R = GRIPPER_PREFIX + "right_gripper_r_finger_link"
FINGER_L = GRIPPER_PREFIX + "right_gripper_l_finger_link"
GRIP_JOINT = GRIPPER_PREFIX + "right_gripper_joint"
GRIP_ACTUATOR = GRIPPER_PREFIX + "galbot_gripper_ctrl"
TOOL_TCP = GRIPPER_PREFIX + "galbot_tcp"      # grasp point site (official tcp_link)

PAD_BODY = {"r": "pdl_silicone_r", "l": "pdl_silicone_l"}
PAD_JOINT = {"r": "pdl_silicone_joint_r", "l": "pdl_silicone_joint_l"}
PAD_GEOM = {"r": "pdl_silicone_geom_r", "l": "pdl_silicone_geom_l"}
PAD_VISUAL = {"r": "pdl_silicone_visual_r", "l": "pdl_silicone_visual_l"}

OBJECT_BODY = "pdl_object"
OBJECT_GEOM = "pdl_object_geom"
OBJECT_JOINT = "pdl_object_free"
DISTRACTOR_BODY = "pdl_distractor"
DISTRACTOR_GEOM = "pdl_distractor_geom"

#: side of each pad: (finger body, sign of the closing axis in the finger frame)
_SIDES = (("r", FINGER_R, +1.0), ("l", FINGER_L, -1.0))


def openarm_asset(relative: str) -> str:
    """Absolute path of an OpenArm v2 asset (vendored copy, else installed pkg)."""
    path = _VENDOR_DIR / relative
    if path.exists():
        return str(path)
    try:  # pragma: no cover - only when the vendored tree is missing
        import openarm_mujoco.v2 as installed

        return installed.asset_path(relative)
    except Exception as exc:  # pragma: no cover
        raise FileNotFoundError(
            f"OpenArm asset {relative!r} not found in {_VENDOR_DIR} and no "
            f"installed openarm_mujoco package is available ({exc})"
        ) from exc


def galbot_gripper_asset(relative: str) -> str:
    """Absolute path of a vendored Galbot gripper asset."""
    path = _GRIPPER_DIR / relative
    if not path.exists():
        raise FileNotFoundError(f"Galbot gripper asset {relative!r} not found in {_GRIPPER_DIR}")
    return str(path)


def _look_at_quat(
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> list[float]:
    """Quaternion orienting a MuJoCo camera at ``pos`` to look at ``target``."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, _look_at_matrix(pos, target, up).flatten())
    return [float(v) for v in quat]


def _look_at_matrix(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, dtype=float), z)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


# --------------------------------------------------------------------------- #
# scene construction
# --------------------------------------------------------------------------- #
def _remove_stock_gripper(spec: mujoco.MjSpec) -> None:
    """Delete the OpenArm right fingers so the Galbot gripper can take over."""
    # deleting the fingers also drops their actuator and mimic equality
    for name in ("openarm_right_ee_inner_finger", "openarm_right_ee_outer_finger"):
        spec.delete(spec.body(name))
    act = spec.actuator("right_finger1_ctrl")
    if act is not None:
        spec.delete(act)
    for eq in list(spec.equalities):
        if eq is not None and eq.name and "right" in eq.name and "finger" in eq.name:
            spec.delete(eq)


def _attach_gripper(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    flange = spec.body(FLANGE_BODY)
    gripper = mujoco.MjSpec.from_file(galbot_gripper_asset("gripper.xml"))
    mount = flange.add_frame(name="pdl_gripper_mount")
    mount.pos = [0.0, 0.0, -cfg.gripper.standoff]
    mount.quat = list(cfg.gripper.mount_quat)
    # attach() prefixes every name (bodies, joints, geoms, sites, actuators and
    # the equality references) with GRIPPER_PREFIX, which keeps the vendored
    # element names traceable in the composed model.
    spec.attach(child=gripper, prefix=GRIPPER_PREFIX, frame=mount)
    # keep the vendored position servo (kp 200, kv 0.35) but honour the
    # configured angle range and torque limit
    act = spec.actuator(GRIP_ACTUATOR)
    act.forcerange = [-cfg.gripper.torque_limit, cfg.gripper.torque_limit]
    act.ctrlrange = [cfg.gripper.open_angle, cfg.gripper.close_angle]


def _exclude_from_arm(spec: mujoco.MjSpec) -> None:
    """Bolted parts do not collide: gripper bodies vs the OpenArm right arm."""
    arm = [b.name for b in spec.bodies if b.name and b.name.startswith("openarm_right")]
    moving = [b.name for b in spec.bodies
              if b.name and (b.name.startswith(GRIPPER_PREFIX) or b.name.startswith("pdl_silicone_"))]
    for a in moving:
        for b in arm:
            spec.add_exclude(name=f"pdl_no_self_{len(spec.excludes)}", bodyname1=a, bodyname2=b)


def _add_pads(spec: mujoco.MjSpec, cfg: SceneConfig, mat_silicone) -> None:
    """Bond one spring-mounted silicone pad to the inner face of each finger."""
    sil = cfg.silicone
    for side, finger_name, sign in _SIDES:
        finger = spec.body(finger_name)
        # pad centre at rest: |y| = face_y + thickness/2, on the inward side
        centre_y = -sign * (sil.face_y + sil.thickness / 2.0)
        pad = finger.add_body(name=PAD_BODY[side], pos=[sil.center_x, centre_y, 0.0])
        joint = pad.add_joint()
        joint.name = PAD_JOINT[side]
        joint.type = mujoco.mjtJoint.mjJNT_SLIDE
        joint.axis = [0.0, sign, 0.0]          # +axis = compressed into the finger
        joint.range = [0.0, sil.stroke]
        joint.stiffness = [sil.stiffness] * 3
        joint.damping = [sil.damping] * 3
        joint.armature = 0.0005
        joint.frictionloss = 0.0

        geom = pad.add_geom()
        geom.name = PAD_GEOM[side]
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [sil.length / 2.0, sil.thickness / 2.0, sil.width / 2.0]
        geom.friction = list(sil.friction)
        geom.contype = 1
        geom.conaffinity = 1
        geom.rgba = [0.0, 0.0, 0.0, 0.0]        # collision body: invisible proxy
        geom.mass = 0.002
        # stiff contact: the default 20 ms time constant lets the gripper crush
        # ~20 mm into the object before the constraint takes the load
        geom.solref = np.array([0.002, 1.0])
        geom.solimp = np.array([0.95, 0.99, 0.001, 0.5, 2.0])

        # Visible pad: lives on the finger (does not move with the slider), its
        # geometry is re-scaled every step to show the compression.
        visual = finger.add_geom()
        visual.name = PAD_VISUAL[side]
        visual.type = mujoco.mjtGeom.mjGEOM_BOX
        visual.size = [sil.length / 2.0, sil.thickness / 2.0, sil.width / 2.0]
        visual.pos = [sil.center_x, centre_y, 0.0]
        visual.material = mat_silicone.name
        visual.contype = 0
        visual.conaffinity = 0
        visual.group = 2

        # the pad is glued on the finger: it must never collide with the
        # gripper's own links (it sits proud of the blade and overlaps the
        # knuckle geometry at rest)
        for other in list(spec.bodies):
            if other.name and other.name.startswith(GRIPPER_PREFIX):
                spec.add_exclude(name=f"pdl_silicone_excl_{side}_{len(spec.excludes)}",
                                 bodyname1=PAD_BODY[side], bodyname2=other.name)


def _add_object(spec: mujoco.MjSpec, cfg: SceneConfig, mat_object) -> None:
    obj = cfg.object
    body = spec.worldbody.add_body(
        name=OBJECT_BODY,
        pos=[obj.x, obj.y, cfg.table_top + obj.height / 2.0],
    )
    free = body.add_freejoint()
    free.name = OBJECT_JOINT
    geom = body.add_geom()
    geom.name = OBJECT_GEOM
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size = [obj.half_depth, obj.half_width, obj.height / 2.0]
    geom.mass = obj.mass
    geom.friction = list(obj.friction)
    geom.material = mat_object.name
    geom.solref = np.array([0.002, 1.0])
    geom.solimp = np.array([0.95, 0.99, 0.001, 0.5, 2.0])


def build_spec(cfg: SceneConfig) -> mujoco.MjSpec:
    """Build the composable scene specification (see module docstring)."""
    spec = mujoco.MjSpec.from_file(openarm_asset("cell/cell.xml"))

    mat_silicone = spec.add_material(name="pdl_silicone_mat")
    mat_silicone.rgba = [0.86, 0.42, 0.66, 1.0]
    mat_silicone.specular = 0.15
    mat_object = spec.add_material(name="pdl_object_mat")
    mat_object.rgba = list(cfg.object.rgba)
    mat_object.specular = 0.3

    _remove_stock_gripper(spec)
    _attach_gripper(spec, cfg)
    _add_pads(spec, cfg, mat_silicone)
    _exclude_from_arm(spec)
    _add_object(spec, cfg, mat_object)

    world = spec.worldbody

    # --- distractor --------------------------------------------------------
    # A coloured block on the cell table, re-placed for every template.  Never
    # touched; it exists so the encoder cannot assume a fixed scene.
    distractor = world.add_body(name=DISTRACTOR_BODY, pos=[0.52, 0.05, cfg.table_top + 0.03])
    dg = distractor.add_geom()
    dg.name = DISTRACTOR_GEOM
    dg.type = mujoco.mjtGeom.mjGEOM_BOX
    dg.size = [0.035, 0.030, 0.030]
    dg.rgba = [0.75, 0.35, 0.15, 1.0]
    dg.friction = [1.0, 0.02, 0.001]

    # --- cameras -----------------------------------------------------------
    for c in cfg.cameras:
        cam: CameraSpec = c
        camera = world.add_camera()
        camera.name = cam.name
        camera.pos = list(cam.pos)
        camera.fovy = cam.fovy
        camera.quat = _look_at_quat(cam.pos, cam.lookat, cam.up)

    spec.visual.global_.offwidth = cfg.offscreen_size
    spec.visual.global_.offheight = cfg.offscreen_size
    return spec


def build_model(cfg: SceneConfig) -> mujoco.MjModel:
    """Compile the scene into an ``MjModel``."""
    return build_spec(cfg).compile()


def dump_scene(cfg: SceneConfig, path: str | Path) -> str:
    """Write the composed scene XML, loadable from anywhere."""
    spec = build_spec(cfg)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xml = spec.to_xml()
    assets = (_VENDOR_DIR / "assets").resolve()
    xml = xml.replace('meshdir="../assets"', f'meshdir="{assets}"')
    xml = xml.replace('meshdir="assets"', f'meshdir="{assets}"')
    # meshes of the attached Galbot gripper keep their meshdir-relative names;
    # make them absolute against the vendored gripper so the dump loads anywhere
    import re

    base = str((_GRIPPER_DIR / "meshes").resolve())
    xml = re.sub(r'file="(meshes/[^"]*)"', lambda m: f'file="{base}/{m.group(1)}"', xml)
    path.write_text(xml, encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- #
# runtime helpers
# --------------------------------------------------------------------------- #
def _id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    gid = mujoco.mj_name2id(model, kind, name)
    if gid < 0:
        raise ValueError(f"{kind.name} {name!r} not found")
    return gid


def set_object_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cfg: SceneConfig,
    offset: tuple[float, float] = (0.0, 0.0),
    radius: float | None = None,
) -> None:
    """Place the grasp object on the table (free joint), optionally re-sized.

    ``radius`` here is the object's half-width (the dimension the pads squeeze).
    """
    jid = _id(model, mujoco.mjtObj.mjOBJ_JOINT, OBJECT_JOINT)
    adr = model.jnt_qposadr[jid]
    obj = cfg.object
    data.qpos[adr:adr + 3] = [obj.x + float(offset[0]), obj.y + float(offset[1]),
                              cfg.table_top + obj.height / 2.0]
    data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
    if radius is not None:
        gid = _id(model, mujoco.mjtObj.mjOBJ_GEOM, OBJECT_GEOM)
        model.geom_size[gid, 1] = float(radius)
    # velocities of the free joint
    dof = model.jnt_dofadr[jid]
    data.qvel[dof:dof + 6] = 0.0


def update_silicone_visual(
    model: mujoco.MjModel,
    cfg: SceneConfig,
    compression: dict[str, float],
) -> None:
    """Show the pads' compression as a volume-conserving squash.

    ``compression`` maps ``"r"`` / ``"l"`` to the joint displacement in metres.
    Only the visual geoms change (the collision slabs on the sliders are
    hidden), so this never alters the physics.
    """
    sil = cfg.silicone
    for side, _finger, sign in _SIDES:
        q = float(np.clip(compression.get(side, 0.0), 0.0, sil.stroke))
        thickness = max(sil.thickness - q, 0.25 * sil.thickness)
        scale = float(np.sqrt(sil.thickness / thickness))
        gid = _id(model, mujoco.mjtObj.mjOBJ_GEOM, PAD_VISUAL[side])
        model.geom_size[gid] = [sil.length / 2.0 * scale, thickness / 2.0,
                                sil.width / 2.0 * scale]
        model.geom_pos[gid] = [
            sil.center_x,
            -sign * (sil.face_y + thickness / 2.0),
            0.0,
        ]


def set_scene_variation(
    model: mujoco.MjModel,
    cfg: SceneConfig,
    camera_jitter_pos: float = 0.0,
    camera_jitter_deg: float = 0.0,
    light_jitter: float = 0.0,
    distractor_xy: tuple[float, float] = (0.52, 0.05),
    rng: np.random.Generator | None = None,
) -> dict:
    """Apply a per-template variation of camera, lighting and distractor.

    The object pose is handled separately (``set_object_pose``); everything here
    is *nuisance* variation that must not change the force label.  Returns the
    sampled variation for the dataset manifest.
    """
    rng = rng or np.random.default_rng(0)
    variation: dict = {"camera": {}, "light": 1.0, "distractor": distractor_xy}

    for cam in cfg.cameras:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam.name)
        if cid < 0:
            continue
        offset = rng.normal(scale=camera_jitter_pos / 2.0, size=3) if camera_jitter_pos else np.zeros(3)
        model.cam_pos[cid] = np.asarray(cam.pos) + offset
        if camera_jitter_deg:
            delta = np.zeros(4)
            angles = np.radians(rng.normal(scale=camera_jitter_deg / 2.0, size=3))
            mujoco.mju_euler2Quat(delta, angles, "xyz")
            base = np.zeros(4)
            mujoco.mju_mat2Quat(base, _look_at_matrix(cam.pos, cam.lookat, cam.up).flatten())
            jittered = np.zeros(4)
            mujoco.mju_mulQuat(jittered, delta, base)
            jittered /= np.linalg.norm(jittered)
            model.cam_quat[cid] = jittered
        variation["camera"][cam.name] = {"pos": [float(v) for v in model.cam_pos[cid]],
                                         "quat": [float(v) for v in model.cam_quat[cid]]}

    if light_jitter:
        factor = float(1.0 + rng.uniform(-light_jitter, light_jitter))
        for lid in range(model.nlight):
            model.light_diffuse[lid][:3] = np.clip(
                np.asarray([0.6, 0.6, 0.6]) * factor, 0.05, 1.0
            )
            variation["light"] = factor
            break

    did = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, DISTRACTOR_BODY)
    if did >= 0:
        jitter = rng.normal(scale=0.05, size=2)
        xy = (distractor_xy[0] + jitter[0], distractor_xy[1] + jitter[1])
        model.body_pos[did] = [xy[0], xy[1], cfg.table_top + 0.03]
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, DISTRACTOR_GEOM)
        if gid >= 0:
            model.geom_rgba[gid][:3] = np.clip(
                np.asarray([0.75, 0.35, 0.15]) + rng.uniform(-0.15, 0.15, size=3), 0.0, 1.0
            )
        variation["distractor"] = [float(v) for v in xy]
    return variation
