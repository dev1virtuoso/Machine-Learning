"""Robot layer for FABLE: kinematics, safety envelope, digital twin, OpenArm ROS 2.

Importing this package is cheap and hardware-free: ROS 2 is imported only when an
:class:`OpenArmBackend` actually connects, and the NumPy tabletop simulator only
when a :class:`MockRobotBackend` is constructed.  ``import fable.robot`` works on a
laptop with no ROS installation.

Typical use::

    from fable.deploy.config import DeployConfig, RobotConfig
    from fable.robot import build_backend, capabilities_from_model
    from fable.robot import SafetySupervisor, load_robot_model

    model = load_robot_model(RobotConfig(backend="mock"))
    backend = build_backend(RobotConfig(backend="mock"))
    backend.connect()
    state = backend.read()

Frames / units: metres, radians, seconds; Cartesian quantities are in the
world/base frame (ROS REP-103, +Z up); joint order is
``capabilities.joint_names``.  Every module states its fail-closed behaviour; the
short version is that invalid input never reaches an actuator and errors make a
backend unhealthy rather than being swallowed.

Verification status: unit-tested against the NumPy twin and :class:`FakeRos2`
test doubles only.  No claim in this package was verified on a physical arm;
``scripts/openarm_smoke.py --execute`` is the on-robot acceptance gate.
"""

from __future__ import annotations

from .base import (  # noqa: F401
    BACKENDS,
    backend_names,
    build_backend,
    capabilities_from_model,
    compare_models,
    load_robot_model,
    repo_root,
    resolve_arm_model_path,
)
from .kinematics import (  # noqa: F401
    ArmKinematics,
    ArmModel,
    GripperSpec,
    IKResult,
    JointLimit,
    JointSpec,
    KinematicsError,
    RobotModelError,
    WorkspaceSpec,
    axis_angle_matrix,
    eef_delta_to_joints,
    load_arm_model,
    numeric_jacobian,
    rpy_to_matrix,
)
from .mock import MockRobotBackend, TwinAnchor  # noqa: F401
from .openarm import OpenArmBackend, Ros2Adapter  # noqa: F401
from .ros2_types import (  # noqa: F401
    FakeRos2,
    Float64MultiArray,
    Header,
    Image,
    JointState,
    JointTrajectory,
    JointTrajectoryPoint,
    Ros2AdapterProtocol,
    decode_image,
)
from .safety import (  # noqa: F401
    SafetyEvent,
    SafetyEventLog,
    SafetySupervisor,
    Watchdog,
    severity_at_least,
)

__all__ = [
    # model / kinematics
    "ArmModel",
    "ArmKinematics",
    "IKResult",
    "JointSpec",
    "JointLimit",
    "GripperSpec",
    "WorkspaceSpec",
    "RobotModelError",
    "KinematicsError",
    "load_arm_model",
    "eef_delta_to_joints",
    "numeric_jacobian",
    "rpy_to_matrix",
    "axis_angle_matrix",
    # backend factory / models
    "BACKENDS",
    "backend_names",
    "build_backend",
    "capabilities_from_model",
    "compare_models",
    "load_robot_model",
    "repo_root",
    "resolve_arm_model_path",
    # safety
    "SafetySupervisor",
    "SafetyEvent",
    "SafetyEventLog",
    "Watchdog",
    "severity_at_least",
    # backends
    "MockRobotBackend",
    "TwinAnchor",
    "OpenArmBackend",
    "Ros2Adapter",
    # ROS 2 stand-ins
    "FakeRos2",
    "Ros2AdapterProtocol",
    "JointState",
    "JointTrajectory",
    "JointTrajectoryPoint",
    "Float64MultiArray",
    "Image",
    "Header",
    "decode_image",
]
