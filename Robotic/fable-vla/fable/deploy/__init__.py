"""FABLE deployment stack: run a certified continual-adaptation loop on a real arm.

The package is organised by execution path, not by layer:

``api``          the contracts (``RobotBackend``, ``VLAPolicy``, ``ActionChunk``, ...)
``config``       one typed :class:`DeployConfig` per deployment
``policy``       VLA backbones with an explicit, rank-controlled action-head adapter
``robot``        hardware backends (mock digital twin, OpenArm over ROS 2) + kinematics
``runtime``      the hard-real-time control loop, adapter hot-swap, latency accounting
``adapt``        the background adaptation worker, task moments, the production gate
``certify``      drift-aware, finite-sample-valid forgetting certificates and audits

Import order is intentional: ``api`` and ``config`` are numpy-only so that
``python -c "import fable.deploy.config"`` stays cheap on a robot's boot path.
Torch is imported only inside the modules that need it.
"""

from __future__ import annotations

from .api import (  # noqa: F401
    ActionChunk,
    AdapterVersion,
    BackendError,
    CertificateInvalid,
    ControlMode,
    DeadlineMissed,
    FableError,
    Health,
    Observation,
    RobotBackend,
    RobotCapabilities,
    RobotCommand,
    RobotState,
    SafetyViolation,
    TickReport,
    VLAPolicy,
)
from .config import DeployConfig  # noqa: F401

__all__ = [
    "ActionChunk",
    "AdapterVersion",
    "BackendError",
    "CertificateInvalid",
    "ControlMode",
    "DeadlineMissed",
    "DeployConfig",
    "FableError",
    "Health",
    "Observation",
    "RobotBackend",
    "RobotCapabilities",
    "RobotCommand",
    "RobotState",
    "SafetyViolation",
    "TickReport",
    "VLAPolicy",
]
