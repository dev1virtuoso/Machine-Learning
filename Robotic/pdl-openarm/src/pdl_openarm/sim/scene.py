"""Compose the PDL contact-benchmark scene from the official OpenArm cell.

The scene is the official OpenArm v2 *cell* (bimanual arms on a vertical
lifter, workspace table at z = 1.005 m, head cameras, lighting) plus three
task-specific additions, all applied through the MuJoCo ``MjSpec`` API so the
vendored description stays untouched:

1. ``pdl_pad`` — a compliance pad on the cell table: the contact target.
2. ``pdl_tool_*`` — a series-elastic force-sensing tool bolted to the right
   flange.  A foam tip slides on a prismatic joint against a collar
   (``k = 1500 N/m``, ``45 mm`` stroke).  Axial force compresses the foam, so
   *the force is visible*: the rendered foam shortens and bulges with
   compression, which is the affine ``force -> deformation`` transducer the
   benchmark needs (report Section 5.5, "information sufficiency").
3. Cameras: a close side view (``cam_side``, primary observation), a top-down
   view (``cam_top``, the information-limited condition in which the
   compression axis is invisible) and a wide context view.

Frame conventions (MuJoCo, Z up, metres)::

    flange (openarm_right_ee_base_link)  -- right gripper flange
      +x = up at the keyframe home pose, -z = gripper approach direction
    pdl_tool_mount   : flange + (0, 0, -0.030)
    pdl_tool_slider  : mount  + (0, 0, -0.014); joint pdl_tool_joint, axis +z
    pdl_tool_tcp     : nominal (uncompressed) tip centre, mount + (0, 0, -0.080)
    pdl_pad          : table top + pad height, at ``PadSpec.xy``
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from pdl_openarm.config import CameraSpec, PadSpec, SceneConfig, ToolSpec

# --------------------------------------------------------------------------- #
# asset resolution
# --------------------------------------------------------------------------- #
_VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendor" / "openarm_v2"

#: names used throughout the code base
PAD_BODY = "pdl_pad"
TOOL_MOUNT = "pdl_tool_mount"
TOOL_SLIDER = "pdl_tool_slider"
TOOL_JOINT = "pdl_tool_joint"
TOOL_TCP = "pdl_tool_tcp"
GEOM_COLLAR = "pdl_tool_collar"
GEOM_FOAM = "pdl_tool_foam"
GEOM_TIP = "pdl_tool_tip"
DISTRACTOR_BODY = "pdl_distractor"
FLANGE_BODY = "openarm_right_ee_base_link"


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


def _look_at_quat(
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> list[float]:
    """Quaternion orienting a MuJoCo camera at ``pos`` to look at ``target``."""
    pos_a = np.asarray(pos, dtype=float)
    target_a = np.asarray(target, dtype=float)
    z = pos_a - target_a
    z /= np.linalg.norm(z)
    up_a = np.asarray(up, dtype=float)
    x = np.cross(up_a, z)
    if np.linalg.norm(x) < 1e-9:  # up parallel to the view axis
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.column_stack([x, y, z])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.flatten())
    return [float(v) for v in quat]


# --------------------------------------------------------------------------- #
# scene construction
# --------------------------------------------------------------------------- #
def build_spec(cfg: SceneConfig) -> mujoco.MjSpec:
    """Build the composable scene specification (see module docstring)."""
    spec = mujoco.MjSpec.from_file(openarm_asset("cell/cell.xml"))

    mat_pad = spec.add_material(name="pdl_pad_mat")
    mat_pad.rgba = [0.10, 0.52, 0.33, 1.0]
    mat_pad.specular = 0.25
    mat_foam = spec.add_material(name="pdl_foam_mat")
    mat_foam.rgba = [0.93, 0.76, 0.22, 1.0]
    mat_foam.specular = 0.1
    mat_metal = spec.add_material(name="pdl_tool_metal")
    mat_metal.rgba = [0.36, 0.39, 0.45, 1.0]
    mat_metal.specular = 0.6

    world = spec.worldbody

    # --- force plate ------------------------------------------------------
    # A vertical plate on a post, facing the arm.  Pressing is a horizontal
    # motion along +x, which is the gripper's natural direction at the home
    # posture: no wrist re-orientation, no self-collision, and the plate face is
    # fixed in the world so ground-truth force is unambiguous.
    pad: PadSpec = cfg.pad
    plate_body = world.add_body(
        name=PAD_BODY,
        pos=[pad.x + pad.thickness / 2.0, pad.y, pad.z],
    )
    plate = plate_body.add_geom()
    plate.name = "pdl_pad_geom"
    plate.type = mujoco.mjtGeom.mjGEOM_BOX
    plate.size = [pad.thickness / 2.0, pad.half_w, pad.half_h]
    plate.material = mat_pad.name
    plate.friction = list(pad.friction)

    post_h = max(pad.z - pad.half_h - cfg.table_top, 0.01)
    post = plate_body.add_geom()
    post.name = "pdl_pad_post"
    post.type = mujoco.mjtGeom.mjGEOM_BOX
    post.size = [0.015, 0.022, post_h / 2.0]
    post.pos = [pad.thickness / 2.0 + 0.04, 0.0, -(pad.z - cfg.table_top - post_h / 2.0)]
    post.material = mat_metal.name
    post.friction = list(pad.friction)

    base = plate_body.add_geom()
    base.name = "pdl_pad_base"
    base.type = mujoco.mjtGeom.mjGEOM_BOX
    base.size = [0.045, 0.055, 0.006]
    base.pos = [pad.thickness / 2.0 + 0.04, 0.0, -(pad.z - cfg.table_top - 0.006)]
    base.material = mat_metal.name

    # --- series-elastic tool ----------------------------------------------
    tool: ToolSpec = cfg.tool
    flange = spec.body(FLANGE_BODY)
    # The tool sits on the gripper axis (flange -z), the direction the fingers
    # point, so the whole task is a horizontal push in the arm's natural
    # posture and the tool never approaches the arm's own collision geometry.
    mount = flange.add_body(name=TOOL_MOUNT, pos=[0.0, 0.0, -tool.mount_z])
    collar = mount.add_geom()
    collar.name = GEOM_COLLAR
    collar.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    collar.size = [tool.collar_radius, tool.collar_half_len, 0.0]
    collar.material = mat_metal.name

    shaft_top = -tool.collar_half_len
    shaft = mount.add_geom()
    shaft.name = "pdl_tool_shaft"
    shaft.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    shaft.size = [tool.shaft_radius, tool.shaft_length / 2.0, 0.0]
    shaft.pos = [0.0, 0.0, shaft_top - tool.shaft_length / 2.0]
    shaft.material = mat_metal.name
    shaft.contype = 1
    shaft.conaffinity = 1

    foam_top = shaft_top - tool.shaft_length
    slider = mount.add_body(name=TOOL_SLIDER, pos=[0.0, 0.0, foam_top])
    joint = slider.add_joint()
    joint.name = TOOL_JOINT
    joint.type = mujoco.mjtJoint.mjJNT_SLIDE
    joint.axis = [0.0, 0.0, 1.0]          # +z = compression direction
    joint.range = [0.0, tool.stroke]
    joint.stiffness = [tool.stiffness] * 3
    joint.damping = [tool.damping] * 3
    joint.armature = 0.002
    joint.frictionloss = 0.0

    tip_half = 0.010
    tip_geom = slider.add_geom()
    tip_geom.name = GEOM_TIP
    tip_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    tip_geom.size = [tool.tip_radius, tip_half, 0.0]
    tip_geom.pos = [0.0, 0.0, -(tool.foam_length - tip_half)]
    tip_geom.mass = tool.tip_mass
    tip_geom.friction = [1.2, 0.02, 0.001]
    tip_geom.rgba = [0.93, 0.76, 0.22, 0.0]   # physical tip, visually hidden
    tip_geom.contype = 1
    tip_geom.conaffinity = 1

    foam = mount.add_geom()                    # visual proxy, scaled at runtime
    foam.name = GEOM_FOAM
    foam.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    foam.size = [tool.tip_radius * 1.05, tool.foam_length / 2.0, 0.0]
    foam.pos = [0.0, 0.0, foam_top - tool.foam_length / 2.0]
    foam.material = mat_foam.name
    foam.contype = 0
    foam.conaffinity = 0
    foam.group = 2

    tcp = mount.add_site()
    tcp.name = TOOL_TCP
    tcp.pos = [0.0, 0.0, foam_top - tool.foam_length]
    tcp.size = [0.004, 0.004, 0.004]

    # --- distractor --------------------------------------------------------
    # A coloured block on the cell table, re-placed for every template.  It is
    # never touched: it exists so the encoder cannot solve the task by assuming
    # a fixed scene, which is what makes the representation (rather than the
    # rendering) carry the force information.
    distractor = world.add_body(name=DISTRACTOR_BODY, pos=[0.52, 0.05, cfg.table_top + 0.03])
    dg = distractor.add_geom()
    dg.name = "pdl_distractor_geom"
    dg.type = mujoco.mjtGeom.mjGEOM_BOX
    dg.size = [0.035, 0.030, 0.030]
    dg.rgba = [0.75, 0.35, 0.15, 1.0]
    dg.friction = [1.0, 0.02, 0.001]

    # --- cameras -----------------------------------------------------------
    for cam in cfg.cameras:
        c: CameraSpec = cam
        camera = world.add_camera()
        camera.name = c.name
        camera.pos = list(c.pos)
        camera.fovy = c.fovy
        camera.quat = _look_at_quat(c.pos, c.lookat, c.up)

    spec.visual.global_.offwidth = cfg.offscreen_size
    spec.visual.global_.offheight = cfg.offscreen_size
    return spec


def build_model(cfg: SceneConfig) -> mujoco.MjModel:
    """Compile the scene into an ``MjModel``."""
    return build_spec(cfg).compile()


def dump_scene(cfg: SceneConfig, path: str | Path) -> str:
    """Write the composed scene XML, loadable from anywhere.

    The composed spec inherits ``meshdir="../assets"`` from the vendored cell,
    which only resolves next to that file.  The dump rewrites it to an absolute
    path so that the dumped scene is a self-contained, auditable artefact that
    ``mujoco.MjModel.from_xml_path`` can load from any working directory.
    """
    spec = build_spec(cfg)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xml = spec.to_xml()
    assets = (_VENDOR_DIR / "assets").resolve()
    xml = xml.replace('meshdir="../assets"', f'meshdir="{assets}"')
    xml = xml.replace('meshdir="assets"', f'meshdir="{assets}"')
    path.write_text(xml, encoding="utf-8")
    return str(path)


def _axis_quat(axis: str, angle: float) -> list[float]:
    """Quaternion for a rotation of ``angle`` rad about a principal axis."""
    quat = np.zeros(4)
    euler = {"x": [angle, 0.0, 0.0], "y": [0.0, angle, 0.0], "z": [0.0, 0.0, angle]}[axis]
    mujoco.mju_euler2Quat(quat, np.array(euler), "xyz")
    return [float(v) for v in quat]


def _yaw_quat(yaw: float) -> list[float]:
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array([0.0, 0.0, yaw]), "xyz")
    return [float(v) for v in quat]


def set_pad_pose(
    model: mujoco.MjModel,
    cfg: SceneConfig,
    offset: tuple[float, float] | np.ndarray,
    yaw: float = 0.0,
) -> None:
    """Displace the plate by ``(dy, dz)``; used for per-template randomisation.

    The plate is never rotated about the pressing axis: a rotated plate would
    introduce a lateral friction component in the measured normal force.
    """
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PAD_BODY)
    pad = cfg.pad
    model.body_pos[bid] = [
        pad.x + pad.thickness / 2.0,
        pad.y + float(offset[0]),
        pad.z + float(offset[1]),
    ]
    model.body_quat[bid] = _yaw_quat(0.0)


def update_foam_visual(
    model: mujoco.MjModel,
    tool: ToolSpec,
    compression: float,
) -> None:
    """Render the foam as a volume-conserving squashed cylinder.

    Pure visual proxy: the contact geometry is the hidden slider-mounted tip, so
    deforming this geom cannot change the physics.
    """
    length0 = tool.foam_length
    q = float(np.clip(compression, 0.0, tool.stroke))
    length = max(length0 - q, 0.25 * length0)
    radius = tool.tip_radius * 1.05 * np.sqrt(length0 / length)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, GEOM_FOAM)
    foam_top = -(tool.collar_half_len + tool.shaft_length)
    model.geom_size[gid] = [radius, length / 2.0, 0.0]
    model.geom_pos[gid] = [0.0, 0.0, foam_top - length / 2.0]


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

    The plate pose is handled separately (``set_pad_pose``); everything here is
    *nuisance* variation that must not change the force label.  Returns the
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
        nominal = np.asarray(cam.quat if hasattr(cam, "quat") else [1, 0, 0, 0], dtype=float)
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
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pdl_distractor_geom")
        if gid >= 0:
            model.geom_rgba[gid][:3] = np.clip(
                np.asarray([0.75, 0.35, 0.15]) + rng.uniform(-0.15, 0.15, size=3), 0.0, 1.0
            )
        variation["distractor"] = [float(v) for v in xy]
    return variation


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
