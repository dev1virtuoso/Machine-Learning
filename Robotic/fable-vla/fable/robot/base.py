"""Robot-layer entry points: arm-model resolution, capabilities, backend factory.

This module is the *thin* seam between the typed deployment configuration
(:class:`~fable.deploy.config.RobotConfig`) and the concrete backends.  It is
deliberately free of heavy imports: the NumPy tabletop simulator is imported only
when a mock backend is constructed, and ROS 2 is imported only when an OpenArm
backend actually connects, so ``import fable.robot`` works on a laptop with no
ROS installation.

Frames / units
--------------
Model frame conventions are documented in :mod:`fable.robot.kinematics`; the
capabilities assembled here report joint positions in radians and Cartesian
quantities in metres in the world/base frame.  ``update_rate_hz`` defaults to the
OpenArm ``ros2_control`` rate (100 Hz).

Fail-closed behaviour
---------------------
* An unknown backend name raises ``ValueError``; a missing arm-model file raises
  ``FileNotFoundError`` with every searched path listed.  Nothing falls back to a
  different robot silently.
* :func:`build_backend` never connects; a backend that cannot connect raises
  :class:`~fable.deploy.api.BackendError` from its own ``connect()``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

from ..deploy.api import ControlMode, RobotBackend, RobotCapabilities
from ..deploy.config import RobotConfig
from .kinematics import ArmModel, load_arm_model

__all__ = [
    "BACKENDS",
    "repo_root",
    "resolve_arm_model_path",
    "load_robot_model",
    "capabilities_from_model",
    "build_backend",
    "backend_names",
]

#: Backend names accepted by :func:`build_backend`. ``ros2`` is an alias of
#: ``openarm`` (the deployment yaml historically used either name).
BACKENDS: Tuple[str, ...] = ("mock", "openarm", "ros2")


def repo_root() -> Path:
    """Repository root, resolved from this file (``fable/robot/base.py``)."""
    return Path(__file__).resolve().parents[2]


def _model_search_dirs(extra_dirs: Optional[Sequence[Union[str, Path]]] = None) -> Iterable[Path]:
    dirs = []
    env = os.environ.get("FABLE_ROBOT_CONFIGS", "")
    if env:
        dirs.extend(Path(part) for part in env.split(os.pathsep) if part)
    if extra_dirs:
        dirs.extend(Path(part) for part in extra_dirs)
    dirs.extend(
        [
            repo_root() / "configs" / "robots",
            Path.cwd() / "configs" / "robots",
        ]
    )
    seen = set()
    for directory in dirs:
        key = str(directory)
        if key not in seen:
            seen.add(key)
            yield directory


def resolve_arm_model_path(
    name: Union[str, Path],
    *,
    extra_dirs: Optional[Sequence[Union[str, Path]]] = None,
) -> Path:
    """Resolve an arm-model name (``openarm_v2``) or path to a YAML file.

    Search order: the value itself (if it exists), ``<value>.yaml``, then
    ``configs/robots/<value>.yaml`` under ``$FABLE_ROBOT_CONFIGS``, the repository
    root and the current working directory.  Raises ``FileNotFoundError`` listing
    every candidate when nothing matches.
    """
    raw = Path(name)
    candidates = []
    if raw.exists() and raw.is_file():
        return raw.resolve()
    candidates.append(raw)
    if raw.suffix.lower() not in {".yaml", ".yml"}:
        candidates.append(raw.with_suffix(".yaml"))
        candidates.append(raw.with_suffix(".yml"))
    for directory in _model_search_dirs(extra_dirs):
        stem = raw.name
        for suffix in (".yaml", ".yml"):
            if stem.endswith(suffix):
                candidates.append(directory / stem)
            else:
                candidates.append(directory / f"{stem}{suffix}")
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:  # pragma: no cover - defensive
            continue
    listed = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"arm model {str(name)!r} not found; searched:\n  {listed}")


def load_robot_model(cfg: RobotConfig) -> ArmModel:
    """Load the :class:`ArmModel` named by ``cfg.arm_model`` (or a YAML path)."""
    if not isinstance(cfg, RobotConfig):
        raise TypeError(f"load_robot_model expects a RobotConfig, got {type(cfg).__name__}")
    path = resolve_arm_model_path(cfg.arm_model)
    return load_arm_model(path)


def capabilities_from_model(
    model: ArmModel,
    cfg: Optional[RobotConfig] = None,
    *,
    update_rate_hz: float = 100.0,
) -> RobotCapabilities:
    """Build the static :class:`RobotCapabilities` for ``model`` / ``cfg``.

    Joint names are ``cfg.joint_prefix + joint.ros_suffix`` (e.g.
    ``openarm_right_joint1``).  Limits come from the YAML model, never from the
    live controller: the declared envelope is the one the supervisor enforces.
    """
    if not isinstance(model, ArmModel):
        raise TypeError(f"capabilities_from_model expects an ArmModel, got {type(model).__name__}")
    prefix = "" if cfg is None else str(cfg.joint_prefix)
    side = "" if cfg is None else str(cfg.side)
    gripper_joint = ""
    gripper_open_m = 0.044
    if model.gripper is not None:
        gripper_joint = f"{prefix}{model.gripper.ros_suffix}"
        gripper_open_m = float(model.gripper.open_m)
    offboard = f"{model.name} model ({model.source or 'local'})"
    if side:
        offboard = f"{offboard}, {side} side"
    return RobotCapabilities(
        name=model.name,
        dof=model.dof,
        joint_names=model.ros_joint_names(prefix),
        joint_lower=model.lower_limits,
        joint_upper=model.upper_limits,
        joint_velocity_limit=model.velocity_limits,
        joint_effort_limit=model.effort_limits,
        control_modes=(ControlMode.JOINT_POSITION, ControlMode.EEF_DELTA),
        has_gripper=model.has_gripper,
        gripper_joint=gripper_joint,
        gripper_open_m=gripper_open_m,
        eef_frame=model.eef_frame,
        base_frame=model.base_frame,
        max_payload_kg=float(model.payload_kg),
        update_rate_hz=float(update_rate_hz),
        notes=f"{offboard}; limits from {model.name}.yaml",
    )


def backend_names() -> Tuple[str, ...]:
    """Names accepted by :func:`build_backend`."""
    return BACKENDS


def build_backend(cfg: RobotConfig, **kwargs: Any) -> RobotBackend:
    """Construct the backend selected by ``cfg.backend`` (``mock`` | ``openarm`` | ``ros2``).

    Extra keyword arguments are forwarded to the concrete backend constructor
    (e.g. ``adapter=FakeRos2()`` for the OpenArm backend, ``task_spec=...`` for the
    mock twin).  The backend is *not* connected; call ``connect()`` explicitly.
    """
    if not isinstance(cfg, RobotConfig):
        raise TypeError(f"build_backend expects a RobotConfig, got {type(cfg).__name__}")
    backend = str(cfg.backend or "mock").strip().lower()
    if backend == "mock":
        from .mock import MockRobotBackend  # lazy: pulls in the NumPy tabletop sim

        return MockRobotBackend(cfg, **kwargs)
    if backend in ("openarm", "ros2"):
        from .openarm import OpenArmBackend  # lazy: ROS 2 imported only on connect

        return OpenArmBackend(cfg, **kwargs)
    raise ValueError(f"unknown robot backend {backend!r}; expected one of {BACKENDS}")


def compare_models(first: Union[str, Path], second: Union[str, Path]) -> Dict[str, Any]:
    """Compare two arm-model files (used by the smoke script's import check)."""
    import numpy as np

    a = load_arm_model(resolve_arm_model_path(first))
    b = load_arm_model(resolve_arm_model_path(second))
    diffs: Dict[str, Any] = {
        "first": a.name,
        "second": b.name,
        "same_dof": bool(a.dof == b.dof),
        "same_frames": bool((a.base_frame, a.eef_frame) == (b.base_frame, b.eef_frame)),
        "axis_max_abs_diff": None,
        "limit_max_abs_diff": None,
        "joint_names": list(a.joint_names) == list(b.joint_names),
    }
    if a.dof == b.dof:
        diffs["axis_max_abs_diff"] = float(np.max(np.abs(a.axes - b.axes)))
        diffs["limit_max_abs_diff"] = float(
            np.max(np.abs(a.lower_limits - b.lower_limits))
            + np.max(np.abs(a.upper_limits - b.upper_limits))
        )
    return diffs
