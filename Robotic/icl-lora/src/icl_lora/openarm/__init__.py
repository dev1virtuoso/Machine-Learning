"""OpenArm (7-DOF) model, kinematics, dynamics, control, and simulation.

Public entry points::

    from icl_lora.openarm import load_arm, forward_kinematics, gravity_torque
    spec = load_arm("v2", "left")
    tau_g = gravity_torque(spec, spec.home_q)
"""

from __future__ import annotations

from .controller import (
    ControllerConfig,
    ControlStatus,
    JointPDController,
    VelocityIntegrator,
)
from .dynamics import (
    bias_force,
    effective_inertia,
    friction_torque,
    gravity_torque,
    inverse_dynamics,
    mass_matrix,
    total_energy,
)
from .kinematics import (
    body_transforms,
    damped_pseudoinverse,
    ee_position,
    ee_rotation,
    forward_kinematics,
    interpolate_min_jerk,
    inverse_kinematics,
    jacobian,
    position_jacobian,
    sample_reachable_position,
)
from .spec import (
    ARM_SPECS,
    DEFAULT_ARM,
    GRAVITY,
    ArmSpec,
    Body,
    Inertial,
    Joint,
    available_arms,
    load_arm,
)

__all__ = [
    "ARM_SPECS",
    "DEFAULT_ARM",
    "GRAVITY",
    "ArmSpec",
    "Body",
    "ControllerConfig",
    "ControlStatus",
    "Inertial",
    "Joint",
    "JointPDController",
    "VelocityIntegrator",
    "available_arms",
    "bias_force",
    "body_transforms",
    "damped_pseudoinverse",
    "ee_position",
    "ee_rotation",
    "effective_inertia",
    "forward_kinematics",
    "friction_torque",
    "gravity_torque",
    "interpolate_min_jerk",
    "inverse_dynamics",
    "inverse_kinematics",
    "jacobian",
    "load_arm",
    "mass_matrix",
    "position_jacobian",
    "sample_reachable_position",
    "total_energy",
]
