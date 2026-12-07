"""LowRank-VLA: action-space low-rank linearization meets LoRA rank selection.

The package is organised in four layers:

``lowrank_vla.sim``
    Dependency-light kinematic simulator (two morphologies), a NumPy rasteriser,
    a task-space expert and episode generation.
``lowrank_vla.models``
    The frozen reference VLA (tiny ViT + text encoder + fusion), the low-rank
    action projection ``P`` and LoRA injection utilities.
``lowrank_vla.theory``
    Closed-form bounds behind :file:`docs/THEORY.md`, plus the rank-allocation
    solver that turns a measured spectrum into a predicted frontier.
``lowrank_vla.{pretrain,adapt,evaluate,sweep,analyze}``
    The experiment pipeline, driven by :mod:`lowrank_vla.cli`.
"""

from __future__ import annotations

__version__ = "0.1.0"

CANONICAL_ACTION_DIM = 6
"""Dimension of the embodiment-agnostic action (a 6-D end-effector twist)."""

__all__ = ["CANONICAL_ACTION_DIM", "__version__"]
