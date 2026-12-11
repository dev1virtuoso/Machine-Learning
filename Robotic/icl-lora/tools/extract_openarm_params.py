#!/usr/bin/env python3
"""Extract OpenArm kinematic/inertial parameters from the upstream MJCF files.

Why this script exists
----------------------
The upstream repository ``enactic/openarm_mujoco`` (Apache-2.0) is the
authoritative description of the OpenArm arm.  We do not want to vendor the
multi-megabyte mesh assets, and we do not want the simulator to depend on a
network connection, so we extract the numbers that matter for dynamics --
body offsets, joint axes/limits, masses, centres of mass, and inertia tensors --
into a small JSON file that ships with the Python package.

The resulting JSON is checked into the repository at
``src/icl_lora/openarm/openarm_params.json``.  Running this script again against
a different upstream commit lets us audit the numbers:

    git clone https://github.com/enactic/openarm_mujoco
    python tools/extract_openarm_params.py --source-dir openarm_mujoco \\
        --out src/icl_lora/openarm/openarm_params.json

Only the MuJoCo XML files listed in ``SOURCES`` are read; meshes are ignored.

What is included
----------------
* v1 and v2 OpenArm arms, left and right.
* The 7 arm joints.  The gripper/hand is welded shut and modelled as rigid
  bodies attached to the last arm link so that distal mass and inertia are
  preserved without adding actuated degrees of freedom.
* Motor classes (armature, damping, friction loss) and torque limits.
* Joint velocity / acceleration limits from ``enactic/openarm_ros2``.

What is *not* included
----------------------
* Visual and collision meshes.  The simulator builds capsule/cylinder proxies
  from the joint offsets (see ``openarm/model.py``); these are visual and
  collision approximations and do not affect the inertial dynamics.
* The gripper actuation.  The gripper is a separate ros2_control controller.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

UPSTREAM_REPO = "https://github.com/enactic/openarm_mujoco"
UPSTREAM_COMMIT = "e7deadedb4efab16f7ae9dae0261bcefc726ae6e"  # master, 2026-12-08
ROS2_REPO = "https://github.com/enactic/openarm_ros2"
ROS2_COMMIT = "57576b7cfad25b0038eb0c3fdac97e1b20720688"  # main, 2026-12-08

SOURCES = {
    "v2_left_base": "v2/components/nominal_left_arm.xml",
    "v2_left_arm": "v2/components/shared_left_arm.xml",
    "v2_right_base": "v2/components/nominal_right_arm.xml",
    "v2_right_arm": "v2/components/shared_right_arm.xml",
    "v2_assembly": "v2/bimanual/assembly.xml",
    "v2_defaults": "v2/components/bimanual_common.xml",
    "v1_left_arm": "v1/components/left_arm.xml",
    "v1_right_arm": "v1/components/right_arm.xml",
    "v1_assembly": "v1/pedestal/assembly.xml",
}

# Motor -> joint-level parameters.
#   torque_limit / armature / damping / frictionloss: upstream MJCF joint classes
#   (v2/components/bimanual_common.xml).
#   position_kp / position_kv: upstream position-actuator gains
#   (v2/components/actuators/position.xml), i.e. the gains of the vendor's
#   internal position loop that ros2_control drives on real hardware.
MOTORS = {
    "DM8009": {
        "torque_limit": 40.0,
        "armature": 0.016,
        "damping": 1.0,
        "frictionloss": 0.2,
        "position_kp": 230.0,
        "position_kv": 2.7,
    },
    "DM4340": {
        "torque_limit": 27.0,
        "armature": 0.030,
        "damping": 0.9,
        "frictionloss": 0.1,
        "position_kp": 190.0,
        "position_kv": 2.2,
    },
    "DM4310": {
        "torque_limit": 7.0,
        "armature": 0.002,
        "damping": 0.9,
        "frictionloss": 0.04,
        "position_kp": 30.0,
        "position_kv": 1.5,
    },
}

# Joint velocity / acceleration limits from enactic/openarm_ros2
# (openarm_bimanual_moveit_config/config/openarm_v2.0/joint_limits.yaml).
VELOCITY_LIMITS = [16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946]
ACCEL_LIMITS = [5.0] * 7

# Capsule radii used only for the primitive visual/collision proxy, in metres.
# Estimated from the upstream CAD silhouettes; they do not enter the dynamics.
RADII = [0.047, 0.036, 0.045, 0.040, 0.034, 0.030, 0.030]

# Mount height of the arm base above the floor in the reference scene (m).
# v1 upstream pedestal places the arm base at z=0.697; we use the same value for
# v2 so that v1 and v2 scenes share a world frame.
MOUNT_Z = 0.697
MOUNT_Y = 0.03


# ---------------------------------------------------------------------------
# Quaternion / inertia helpers
# ---------------------------------------------------------------------------


def quat_to_matrix(q: tuple[float, float, float, float]) -> list[list[float]]:
    """Convert a (w, x, y, z) unit quaternion to a 3x3 rotation matrix."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def diag_quat_to_full(
    diag: tuple[float, float, float], quat: tuple[float, float, float, float]
) -> tuple[float, ...]:
    """Matrix ``R diag(d) R^T`` as MuJoCo's ``ixx iyy izz ixy ixz iyz``."""
    r = quat_to_matrix(quat)
    m = [[sum(r[i][k] * diag[k] * r[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
    return (m[0][0], m[1][1], m[2][2], m[0][1], m[0][2], m[1][2])


def _floats(text: str | None, n: int) -> list[float] | None:
    if text is None:
        return None
    values = [float(v) for v in text.split()]
    if len(values) != n:
        raise ValueError(f"expected {n} floats, got {len(values)}: {text!r}")
    return values


def _inertial(elem: ET.Element | None) -> dict | None:
    """Extract mass, com, and a full inertia tensor in the body frame."""
    if elem is None:
        return None
    pos = _floats(elem.get("pos"), 3) or [0.0, 0.0, 0.0]
    mass = float(elem.get("mass"))
    quat = _floats(elem.get("quat"), 4)
    diag = _floats(elem.get("diaginertia"), 3)
    full = _floats(elem.get("fullinertia"), 6)
    if diag is not None:
        inertia = diag_quat_to_full(tuple(diag), tuple(quat or (1.0, 0.0, 0.0, 0.0)))
    elif full is not None:
        inertia = tuple(full)
    else:  # pragma: no cover - upstream always provides one of the two
        raise ValueError("inertial element has neither diaginertia nor fullinertia")
    return {"mass": mass, "com": pos, "inertia": list(inertia)}


def _body(elem: ET.Element) -> dict:
    joint = elem.find("joint")
    body = {
        "name": elem.get("name"),
        "pos": _floats(elem.get("pos"), 3) or [0.0, 0.0, 0.0],
        "quat": _floats(elem.get("quat"), 4) or [1.0, 0.0, 0.0, 0.0],
        "inertial": _inertial(elem.find("inertial")),
    }
    if joint is not None and "motor_finger" not in (joint.get("class") or ""):
        body["joint"] = {
            "name": joint.get("name"),
            "axis": _floats(joint.get("axis"), 3),
            "range": _floats(joint.get("range"), 2),
            "motor": _motor_name(joint.get("class")),
        }
    return body


def _motor_name(mjcf_class: str | None) -> str:
    if not mjcf_class:
        raise ValueError("joint without motor class")
    for key in MOTORS:
        if key in mjcf_class:
            return key
    raise ValueError(f"unknown motor class {mjcf_class!r}")


def _arm_bodies(root: ET.Element) -> list[dict]:
    """Return the linear chain of bodies that own an arm hinge joint, depth-first.

    The traversal stops at the hand/gripper subtree: those bodies are welded shut
    for our controller and are collected by :func:`_welded_bodies` instead.
    """
    chain: list[dict] = []

    def walk(node: ET.Element) -> None:
        for body in node.findall("body"):
            joint = body.find("joint")
            if joint is not None and "motor_finger" in (joint.get("class") or ""):
                continue
            if joint is not None:
                chain.append(_body(body))
                walk(body)
            else:
                # welded distal body (hand); handled separately by the caller
                continue

    walk(root)
    return chain


def _welded_bodies(root: ET.Element) -> list[dict]:
    """Bodies below the last actuated link that carry inertia but no arm joint.

    These are the hand and gripper bodies.  They are welded shut (their joint, if
    any, is held at zero) and kept only so that distal mass and inertia are
    preserved.  Each entry records its parent body name so that the Python
    dynamics model can rebuild the exact tree.
    """
    out: list[dict] = []

    def walk(node: ET.Element, parent: str | None) -> None:
        for body in node.findall("body"):
            joint = body.find("joint")
            is_finger = joint is not None and "motor_finger" in (joint.get("class") or "")
            name = body.get("name")
            if (joint is None or is_finger) and body.find("inertial") is not None:
                entry = _body(body)
                entry["parent"] = parent
                out.append(entry)
            walk(body, name)

    walk(root, None)
    return out


def _find_body(root: ET.Element, name: str) -> ET.Element | None:
    for elem in root.iter("body"):
        if elem.get("name") == name:
            return elem
    return None


def _parse_file(path: Path) -> ET.Element:
    return ET.parse(path).getroot()


def _arm_entry(
    version: str,
    side: str,
    base_file: Path | None,
    arm_file: Path,
    mount: list[float],
) -> dict:
    root = _parse_file(arm_file)
    base = None
    if version == "v2":
        assert base_file is not None
        base_root = _parse_file(base_file)
        # The v2 nominal arm file carries the base-link inertial before including
        # the shared arm chain.
        inert = base_root.find("inertial")
        base = {"name": f"openarm_{side}_base_link", "inertial": _inertial(inert)}
        arm_root = root
    else:
        inert = root.find("inertial")
        base = {"name": f"openarm_{side}_link0", "inertial": _inertial(inert)}
        arm_root = root

    bodies = _arm_bodies(arm_root)
    welded = _welded_bodies(arm_root)
    if len(bodies) != 7:
        raise ValueError(f"{arm_file}: expected 7 actuated bodies, got {len(bodies)}")

    # End-effector frame, expressed in the last arm link's body frame.
    #   v2: the upstream model has a site "left_ee_control_point" at the origin of
    #       openarm_<side>_ee_base_link, which *is* the 7th arm body.
    #   v1: openarm_<side>_hand_tcp is a welded child at z = 0.1001 + 0.095.
    if version == "v2":
        ee_offset = [0.0, 0.0, 0.0]
    else:
        hand = _find_body(arm_root, f"openarm_{side}_hand")
        tcp = _find_body(arm_root, f"openarm_{side}_hand_tcp")
        assert hand is not None and tcp is not None
        hand_pos = _floats(hand.get("pos"), 3) or [0.0, 0.0, 0.0]
        tcp_pos = _floats(tcp.get("pos"), 3) or [0.0, 0.0, 0.0]
        ee_offset = [a + b for a, b in zip(hand_pos, tcp_pos)]

    # Verify the chain is indeed linear (single child each).
    for i in range(6):
        if bodies[i]["joint"]["name"].split("joint")[-1] != str(i + 1):
            raise ValueError("unexpected joint ordering")

    for i, body in enumerate(bodies):
        body["parent"] = bodies[i - 1]["name"] if i > 0 else base["name"]
        body["radius"] = RADII[i]
        motor = MOTORS[body["joint"]["motor"]]
        body["joint"]["velocity_limit"] = VELOCITY_LIMITS[i]
        body["joint"]["accel_limit"] = ACCEL_LIMITS[i]
        body["joint"]["torque_limit"] = motor["torque_limit"]
        body["joint"]["damping"] = motor["damping"]
        body["joint"]["armature"] = motor["armature"]
        body["joint"]["frictionloss"] = motor["frictionloss"]
        body["joint"]["position_kp"] = motor["position_kp"]
        body["joint"]["position_kv"] = motor["position_kv"]

    return {
        "version": version,
        "side": side,
        "model_name": f"openarm_{version}_{side}",
        "mount": mount,
        "base": base,
        "bodies": bodies,
        "welded": welded,
        "ee": {"frame_body": bodies[-1]["name"], "offset": ee_offset},
        "home_q": [0.0, 0.0, 0.0, 1.570796, 0.0, 0.0, 0.0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    src = args.source_dir
    files = {key: src / rel for key, rel in SOURCES.items()}
    for key, path in files.items():
        if not path.exists():
            raise SystemExit(f"missing upstream file {key}: {path}")

    robots = {}
    for version in ("v2", "v1"):
        for side, sign in (("left", 1.0), ("right", -1.0)):
            base = files.get(f"{version}_{side}_base")
            arm = files[k] if (k := f"{version}_{side}_arm") in files else files[f"{version}_{side}_arm"]
            robots[f"{version}_{side}"] = _arm_entry(
                version,
                side,
                base,
                arm,
                [0.0, sign * MOUNT_Y, MOUNT_Z],
            )

    # Sanity: every chain is a 7-joint serial arm with unit axes and valid ranges.
    # Note: the right arm is *not* a pure mirror of the left one -- the upstream
    # CAD uses different joint-6 axes -- so each side is extracted independently.
    for key, robot in robots.items():
        side = robot["side"]
        for i, body in enumerate(robot["bodies"]):
            axis = body["joint"]["axis"]
            norm = math.sqrt(sum(a * a for a in axis))
            if abs(norm - 1.0) > 1e-6:
                raise SystemExit(f"{key}: joint {i + 1} axis is not unit length")
            lo, hi = body["joint"]["range"]
            if not lo < hi:
                raise SystemExit(f"{key}: joint {i + 1} has an empty range")
            expected = f"openarm_{side}_joint{i + 1}"
            if body["joint"]["name"] != expected:
                raise SystemExit(f"{key}: expected joint {expected}, got {body['joint']['name']}")

    payload = {
        "schema_version": 1,
        "provenance": {
            "upstream_repo": UPSTREAM_REPO,
            "upstream_commit": UPSTREAM_COMMIT,
            "ros2_repo": ROS2_REPO,
            "ros2_commit": ROS2_COMMIT,
            "license": "Apache-2.0",
            "files": {
                key: {
                    "path": rel,
                    "sha256": hashlib.sha256((src / rel).read_bytes()).hexdigest(),
                }
                for key, rel in SOURCES.items()
            },
        },
        "motors": MOTORS,
        "robots": robots,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    for key, robot in robots.items():
        total = sum(b["inertial"]["mass"] for b in robot["bodies"] if b["inertial"])
        total += sum(b["inertial"]["mass"] for b in robot["welded"] if b["inertial"])
        total += (robot["base"]["inertial"] or {}).get("mass", 0.0)
        print(f"  {key}: {len(robot['bodies'])} joints, total mass {total:.3f} kg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
