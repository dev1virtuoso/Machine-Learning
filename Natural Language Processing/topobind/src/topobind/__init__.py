"""TopoBind: discrete topological-phase reasoning via finite-gauge anyon braiding."""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "TopoBind contributors"

from .errors import (
    BackendError,
    CertificateError,
    CompilationError,
    ConservationError,
    ElementError,
    ExecutionError,
    GroupError,
    NoiseError,
    ProgramError,
    TaskError,
    TopoBindError,
)
from .groups import A4, Q8, S3, Element, FiniteGroup, available_groups, get_group

__all__ = [
    "A4",
    "Q8",
    "S3",
    "BackendError",
    "CertificateError",
    "CompilationError",
    "ConservationError",
    "Element",
    "ElementError",
    "ExecutionError",
    "FiniteGroup",
    "GroupError",
    "NoiseError",
    "ProgramError",
    "TaskError",
    "TopoBindError",
    "__version__",
    "available_groups",
    "get_group",
]
