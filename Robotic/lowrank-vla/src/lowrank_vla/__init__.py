"""LowRank-VLA: action-space low-rank linearization meets LoRA rank selection.

The package is organised in four layers:

``lowrank_vla.sim``
    Two embodiment backends behind one interface: the dependency-free analytic
    serial arms (``S6``, legacy ``T7``) and the **OpenArm v2 MuJoCo digital
    twin** (official ``enactic/openarm_mujoco`` MJCF, OpenArm Cell camera,
    position/torque control, collision diagnostics).
``lowrank_vla.models``
    The frozen reference VLA (tiny ViT + text encoder + fusion), the low-rank
    action projection ``P`` and LoRA injection utilities.
``lowrank_vla.theory``
    Closed-form bounds behind :file:`docs/THEORY.md`, plus the rank-allocation
    solver that turns a measured spectrum into a predicted frontier.
``lowrank_vla.{pretrain,adapt,evaluate,sweep,analyze}``
    The experiment pipeline, driven by :mod:`lowrank_vla.cli`.
``lowrank_vla.deploy``
    Exportable TorchScript bundles, the safety layer, camera/robot backends and
    the real OpenArm closed-loop runner.
"""

from __future__ import annotations

__version__ = "0.2.0"

CANONICAL_ACTION_DIM = 6
"""Dimension of the embodiment-agnostic action (a 6-D end-effector twist)."""

__all__ = ["CANONICAL_ACTION_DIM", "__version__"]
