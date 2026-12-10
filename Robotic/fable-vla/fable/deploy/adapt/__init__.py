"""Deployment-side adaptation primitives: task moments and the labelled ring buffer.

The background adaptation worker (developed separately in ``worker.py``) is built
from two independently tested blocks:

``moments``  -- :class:`~fable.deploy.adapt.moments.MomentAccumulator` turns a
               labelled ``(h, y)`` stream into a memory-bounded
               :class:`~fable.deploy.adapt.moments.TaskMoments` summary (rank-k
               spectral sketch of ``E[h h^T]`` with exact trace, ``E[h y^T]``,
               ``E[h]``, ``E[||y||^2]``) that the forgetting certificate consumes.
``buffer``   -- :class:`~fable.deploy.adapt.buffer.LabeledBuffer`, a bounded,
               TTL-expiring ring buffer of features and action targets only (no
               images, no raw observations).

Neither module touches the hard-real-time control path, imports torch, or stores
raw data; both are numpy-only and safe to import on a robot's boot path.
"""

from __future__ import annotations

from .buffer import LabeledBuffer, LabeledSample  # noqa: F401
from .moments import (  # noqa: F401
    CHUNK_ROWS,
    DENSE_GUARD_DIM,
    MomentAccumulator,
    TaskMoments,
    mean_loss_from_moments,
)

__all__ = [
    "CHUNK_ROWS",
    "DENSE_GUARD_DIM",
    "LabeledBuffer",
    "LabeledSample",
    "MomentAccumulator",
    "TaskMoments",
    "mean_loss_from_moments",
]
