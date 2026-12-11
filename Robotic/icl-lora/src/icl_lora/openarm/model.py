"""Generate a self-contained MuJoCo model of the OpenArm arm.

Why not ship the upstream MJCF directly
---------------------------------------
The official ``enactic/openarm_mujoco`` description needs ~50 MB of mesh assets
and, for the newest scenes, MuJoCo's ``<attach>`` feature.  That is the right
model for visual fidelity, but it is the wrong dependency for a control
repository: it cannot be installed on a robot controller with no network, and
mesh collision meshes are far more expensive than needed for trajectory
tracking.

This module therefore builds a *self-contained* MJCF from the numerically
verified parameters in :mod:`icl_lora.openarm.spec`:

* the exact body tree, joint axes, joint ranges, link offsets,
* the exact masses, centres of mass, and inertia tensors,
* the exact motor torque limits, damping, armature, and friction,
* primitive capsule/cylinder geometry as the visual and collision proxy.

Inertial dynamics (the part the controller depends on) are therefore the same as
the upstream model; only the visual appearance and the collision surface are
approximated.  If you need the official meshes (for example for a paper figure),
pass ``--official-model path/to/scene.xml`` to the CLI; the deployment and
simulation code paths are identical.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .spec import GRAVITY, ArmSpec, Inertial

_BASE_TAG = "openarm"


def _fmt(values) -> str:
    return " ".join(f"{float(v):.10g}" for v in values)


def _geom_color(name: str) -> str:
    palette = {
        "openarm_left_link1": "0.16 0.18 0.21 1",
        "openarm_left_link2": "0.82 0.84 0.87 1",
        "openarm_left_link3": "0.16 0.18 0.21 1",
        "openarm_left_link4": "0.82 0.84 0.87 1",
        "openarm_left_link5": "0.16 0.18 0.21 1",
        "openarm_left_link6": "0.82 0.84 0.87 1",
    }
    if "right" in name:
        return "0.20 0.22 0.26 1"
    return palette.get(name, "0.72 0.75 0.79 1")


def _inertial_xml(inertial: Inertial, indent: str) -> str:
    return (
        f'{indent}<inertial pos="{_fmt(inertial.com)}" '
        f'mass="{inertial.mass:.10g}" fullinertia="{_fmt(inertial.inertia)}" />'
    )


def _body_children(spec: ArmSpec) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    for i, body in enumerate(spec.bodies):
        if body.parent is not None:
            children.setdefault(body.parent, []).append(i)
    return children


def build_mjcf(
    spec: ArmSpec,
    *,
    variant: str = "effort",
    timestep: float = 0.001,
    scene: bool = True,
    floor: bool = True,
    self_collision: bool = False,
    base_height: float | None = None,
) -> str:
    """Return the MJCF XML for one OpenArm arm.

    Args:
        spec: arm specification.
        variant: ``"effort"`` for direct torque motors (used by the controller
            test and the gravity-compensation experiments) or ``"position"``
            for position actuators that mimic the vendor's internal position
            loop (used for deployment parity).
        timestep: physics timestep in seconds.
        scene: include skybox, lights, and camera.
        floor: include a collision floor.
        self_collision: if ``True`` arm capsules collide with each other.  The
            default disables self-collision because capsule proxies are much
            coarser than the real links and self-contacts would be spurious.
        base_height: override the pedestal height (defaults to ``spec.mount[2]``).
    """
    if variant not in ("effort", "position"):
        raise ValueError(f"unknown actuator variant {variant!r}")
    height = float(spec.mount[2] if base_height is None else base_height)
    mount = np.array(spec.mount, dtype=float)
    mount = np.array([mount[0], mount[1], height])

    children = _body_children(spec)
    lines: list[str] = []
    lines.append('<?xml version="1.0" encoding="utf-8"?>')
    lines.append(
        "<!-- AUTO-GENERATED from the OpenArm parameter table. "
        f"arm={spec.key} variant={variant} -->"
    )
    lines.append(f'<mujoco model="{spec.model_name}_{variant}">')
    lines.append('  <compiler angle="radian" coordinate="local" fitaabb="false" />')
    lines.append(
        f'  <option timestep="{timestep:.10g}" integrator="implicitfast" '
        f'cone="elliptic" impratio="10" noslip_iterations="3" '
        f'gravity="0 0 {-GRAVITY:.10g}" />'
    )
    lines.append('  <statistic center="0 0 0.6" extent="1.2" meansize="0.04" />')

    # ------------------------------------------------------------------
    # Visual scene
    # ------------------------------------------------------------------
    if scene:
        lines.append("  <visual>")
        lines.append('    <headlight diffuse="0.6 0.6 0.6" ambient="0.28 0.28 0.28" specular="0 0 0" />')
        lines.append('    <rgba haze="0.15 0.25 0.35 1" />')
        lines.append('    <global azimuth="140" elevation="-18" />')
        lines.append('    <quality shadowsize="4096" />')
        lines.append("  </visual>")
        lines.append("  <asset>")
        lines.append(
            '    <texture type="skybox" builtin="gradient" rgb1="0.32 0.45 0.58" '
            'rgb2="0.08 0.10 0.13" width="512" height="3072" />'
        )
        lines.append(
            '    <texture type="2d" name="grid" builtin="checker" mark="edge" '
            'rgb1="0.35 0.37 0.40" rgb2="0.22 0.24 0.27" markrgb="0.55 0.57 0.60" '
            'width="300" height="300" />'
        )
        lines.append(
            '    <material name="grid" texture="grid" texuniform="true" '
            'texrepeat="6 6" reflectance="0.05" />'
        )
        lines.append('    <material name="dark" rgba="0.13 0.15 0.18 1" />')
        lines.append('    <material name="light" rgba="0.85 0.87 0.90 1" />')
        lines.append('    <material name="accent" rgba="0.88 0.42 0.10 1" />')
        lines.append("  </asset>")
    else:
        lines.append("  <asset />")

    lines.append("  <worldbody>")
    if scene:
        lines.append('    <light pos="0.6 -0.8 2.2" dir="-0.3 0.4 -1" directional="true" />')
        lines.append('    <light pos="-1.4 0.6 1.6" dir="0.6 -0.3 -1" diffuse="0.35 0.35 0.35" />')
        lines.append(
            f'    <camera name="overview" pos="{mount[0] + 1.35:.3f} {mount[1] - 1.20:.3f} '
            f'{height + 0.85:.3f}" xyaxes="0.80 1 0 -0.45 0.36 1" fovy="55" />'
        )
    if floor:
        lines.append(
            '    <geom name="floor" type="plane" size="3 3 0.05" pos="0 0 0" '
            'material="grid" contype="1" conaffinity="255" friction="1 0.01 0.01" />'
        )

    # ------------------------------------------------------------------
    # Robot
    # ------------------------------------------------------------------
    lines.append(
        f'    <body name="{spec.key}_base" pos="{_fmt(mount)}">'
    )
    lines.append(_inertial_xml(spec.base_inertial, "      "))
    pedestal_radius = 0.075
    lines.append(
        f'      <geom name="pedestal" type="cylinder" size="{pedestal_radius:.4f} {height / 2:.6f}" '
        f'pos="0 0 {-height / 2:.6f}" material="dark" contype="1" conaffinity="255" />'
    )
    lines.append(
        '      <geom name="base_mount" type="cylinder" size="0.062 0.032" pos="0 0 0.03" '
        'material="light" contype="0" conaffinity="0" />'
    )

    _base_indent = "      "
    roots = [i for i, body in enumerate(spec.bodies) if body.parent is None]
    # NB: every arm body is a direct child of the base body except welded
    # bodies, which hang off the last arm link.
    sub_children = {i: [c for c in kids if spec.bodies[c].parent == i] for i, kids in children.items()}

    def emit_body(index: int, depth: int) -> None:
        body = spec.bodies[index]
        pad = "  " * depth
        lines.append(
            f'        {pad}<body name="{body.name}" pos="{_fmt(body.pos)}" '
            f'quat="{_fmt(body.quat)}">'
        )
        lines.append(_inertial_xml(body.inertial, "        " + pad + "  "))
        if body.joint is not None and body.is_actuated:
            joint = body.joint
            lines.append(
                f'        {pad}  <joint name="{joint.name}" type="hinge" '
                f'axis="{_fmt(joint.axis)}" range="{joint.limits[0]:.10g} {joint.limits[1]:.10g}" '
                f'limited="true" damping="{joint.damping:.6g}" '
                f'armature="{joint.armature:.6g}" frictionloss="{joint.frictionloss:.6g}" '
                f'ref="0" />'
            )
        for child_index in sub_children.get(index, []):
            child = spec.bodies[child_index]
            offset = np.asarray(child.pos, dtype=float)
            length = float(np.linalg.norm(offset))
            if length < 0.012:
                # Coincident frames (the v2 end-effector rotates in place): a
                # capsule would be degenerate, so use a short cylinder instead.
                lines.append(
                    f'        {pad}  <geom name="{body.name}_shell{child_index}" type="cylinder" '
                    f'size="{body.radius:.4f} 0.014" pos="0 0 0" '
                    f'material="{_material(body.name)}" contype="0" conaffinity="0" group="1" />'
                )
                continue
            lines.append(
                f'        {pad}  <geom name="{body.name}_shell{child_index}" type="capsule" '
                f'fromto="0 0 0 {_fmt(offset)}" size="{body.radius:.4f}" '
                f'material="{_material(body.name)}" contype="{2 if self_collision else 0}" '
                f'conaffinity="0" group="1" />'
            )
        lines.append(
            f'        {pad}  <geom name="{body.name}_joint" type="sphere" size="{body.radius * 0.72:.4f}" '
            f'material="accent" contype="0" conaffinity="0" group="1" />'
        )
        if body.is_actuated and index == spec.ee_body_index:
            lines.append(
                f'        {pad}  <site name="{spec.key}_ee" pos="{_fmt(spec.ee_offset)}" '
                f'size="0.012" rgba="0.1 0.9 0.2 1" group="4" />'
            )
            lines.append(
                f'        {pad}  <geom name="gripper_body" type="box" size="0.026 0.055 0.018" '
                f'pos="{_fmt(np.asarray(spec.ee_offset) + np.array([0.0, 0.0, 0.02]))}" '
                f'material="dark" contype="0" conaffinity="0" group="1" />'
            )
        for child in sub_children.get(index, []):
            if spec.bodies[child].is_actuated or spec.bodies[child].joint is None or not spec.bodies[child].is_actuated:
                emit_body(child, depth + 1)
        lines.append(f"        {pad}</body>")

    for root in roots:
        emit_body(root, 0)

    lines.append("    </body>")
    lines.append("  </worldbody>")

    # ------------------------------------------------------------------
    # Actuators
    # ------------------------------------------------------------------
    lines.append("  <actuator>")
    for body in spec.actuated:
        joint = body.joint
        assert joint is not None
        name = f"{spec.key}_{joint.name.split('_joint')[-1]}_ctrl"
        if variant == "effort":
            lines.append(
                f'    <motor name="{name}" joint="{joint.name}" gear="1" '
                f'ctrllimited="true" ctrlrange="{-joint.torque_limit:.6g} {joint.torque_limit:.6g}" '
                f'forcelimited="true" forcerange="{-joint.torque_limit:.6g} {joint.torque_limit:.6g}" />'
            )
        else:
            # These are the *vendor* position-loop gains from the upstream
            # position.xml: ros2_control's position interface closes the same
            # loop on real hardware, so the parity scene should use them.
            lines.append(
                f'    <position name="{name}" joint="{joint.name}" '
                f'kp="{joint.position_kp:.6g}" kv="{joint.position_kv:.6g}" '
                f'ctrllimited="true" ctrlrange="{joint.limits[0]:.6g} {joint.limits[1]:.6g}" '
                f'forcelimited="true" forcerange="{-joint.torque_limit:.6g} {joint.torque_limit:.6g}" />'
            )
    lines.append("  </actuator>")

    # ------------------------------------------------------------------
    # Home keyframe
    # ------------------------------------------------------------------
    lines.append(
        f'  <keyframe><key name="home" qpos="{_fmt(spec.home_q)}" '
        f'ctrl="{" ".join(f"{0.0:.3g}" for _ in range(spec.n_joints))}" /></keyframe>'
    )
    lines.append("</mujoco>")
    return "\n".join(lines) + "\n"


def _depth(spec: ArmSpec, index: int) -> int:
    depth = 0
    parent = spec.bodies[index].parent
    while parent is not None:
        depth += 1
        parent = spec.bodies[parent].parent
    return depth


def _material(name: str) -> str:
    return "dark" if "link1" in name or "link3" in name or "link5" in name else "light"


def write_mjcf(path: str | Path, spec: ArmSpec, **kwargs) -> Path:
    """Write the generated MJCF to ``path`` and return it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_mjcf(spec, **kwargs), encoding="utf-8")
    return path


def load_model(
    *,
    spec: ArmSpec | None = None,
    xml_path: str | Path | None = None,
    variant: str = "effort",
    timestep: float = 0.001,
    scene: bool = True,
    **kwargs,
):
    """Load a MuJoCo model (lazy import; ``mujoco`` is an optional dependency).

    Either pass ``xml_path`` (an official scene or a generated file) or let the
    model be generated from the specification.
    """
    import mujoco  # imported lazily: the deployment runtime does not need it

    if xml_path is not None:
        path = Path(xml_path)
        if not path.exists():
            raise FileNotFoundError(path)
        return mujoco.MjModel.from_xml_path(str(path))
    if spec is None:
        from .spec import DEFAULT_ARM

        spec = DEFAULT_ARM
    xml = build_mjcf(spec, variant=variant, timestep=timestep, scene=scene, **kwargs)
    return mujoco.MjModel.from_xml_string(xml)


def describe_model(model) -> dict:
    """Small summary used by the CLI and by tests."""
    import mujoco

    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)
    ]
    actuator_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)
    ]
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "joint_names": joint_names,
        "actuator_names": actuator_names,
        "total_mass": float(np.sum(model.body_mass)),
        "timestep": float(model.opt.timestep),
        "gravity": model.opt.gravity.tolist(),
    }
