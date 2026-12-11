"""OpenArm v2 MuJoCo digital-twin backend.

Importing this package does **not** import MuJoCo: the optional dependency is
resolved when :class:`OpenArmModel` is constructed, so the rest of the project
(the analytic arms, the theory and the deployment bundle) keeps working on a
machine without MuJoCo installed.
"""

from .model import OpenArmModel
from .spec import (
    COLORS,
    TASK_GRASP_OFFSET,
    TASK_OBJECT_HALF_HEIGHT,
    TASK_SURFACE_Z,
    OpenArmSpecOptions,
    build_spec,
    resolve_xml,
)

__all__ = [
    "OpenArmModel",
    "OpenArmSpecOptions",
    "build_spec",
    "resolve_xml",
    "TASK_SURFACE_Z",
    "TASK_OBJECT_HALF_HEIGHT",
    "TASK_GRASP_OFFSET",
    "COLORS",
]
