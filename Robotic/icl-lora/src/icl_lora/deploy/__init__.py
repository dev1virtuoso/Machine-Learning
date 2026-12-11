"""Deployment layer: checkpoints, policy inference, safety-gated runtime.

Nothing in this package imports PyTorch or a vendor SDK.  The robot controller
needs NumPy (and PyYAML for configuration); everything else is optional.
"""

from __future__ import annotations

from .checkpoint import (
    AdapterCheckpoint,
    FeatureConfig,
    check_compatibility,
    save_checkpoint,
)
from .policy import (
    HoldReference,
    LinearAdapterPolicy,
    ReferenceProvider,
    ReferenceSample,
    TrajectoryReference,
)

__all__ = [
    "AdapterCheckpoint",
    "FeatureConfig",
    "HoldReference",
    "LinearAdapterPolicy",
    "ReferenceProvider",
    "ReferenceSample",
    "TrajectoryReference",
    "check_compatibility",
    "save_checkpoint",
]
