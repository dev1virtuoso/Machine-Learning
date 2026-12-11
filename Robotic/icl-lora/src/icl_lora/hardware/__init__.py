"""Hardware backends and the software safety layer.

Importing this package never imports a vendor SDK: the ROS 2 and MuJoCo
backends load their dependencies lazily inside ``connect()``.
"""

from __future__ import annotations

from .base import RobotBackend
from .safety import SafetyConfig, SafetyLevel, SafetyReport, SafetySupervisor
from .types import (
    BackendStatus,
    CommandMode,
    JointCommand,
    JointLimits,
    RobotState,
)

__all__ = [
    "BackendStatus",
    "CommandMode",
    "JointCommand",
    "JointLimits",
    "RobotBackend",
    "RobotState",
    "SafetyConfig",
    "SafetyLevel",
    "SafetyReport",
    "SafetySupervisor",
]
