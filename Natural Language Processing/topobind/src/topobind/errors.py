"""Typed exceptions for TopoBind.

Every failure mode of the library raises a subclass of :class:`TopoBindError`
so that callers (CLI, HTTP server, notebooks) can distinguish *algebraic*
violations from *structural* ones and from *transport* failures.
"""

from __future__ import annotations


class TopoBindError(Exception):
    """Base class for all TopoBind errors."""


class GroupError(TopoBindError, ValueError):
    """Raised when a finite-group construction or lookup is invalid."""


class ElementError(TopoBindError, ValueError):
    """Raised when an object is not an element of the expected group."""


class ProgramError(TopoBindError, ValueError):
    """Raised when an instruction program is structurally ill-typed."""


class ExecutionError(TopoBindError, RuntimeError):
    """Raised when a program cannot be executed on a register."""


class ConservationError(ExecutionError):
    """Raised when a *physical* operation would violate the total-charge invariant."""


class CertificateError(TopoBindError, RuntimeError):
    """Raised when a proof certificate fails verification."""


class CompilationError(TopoBindError, RuntimeError):
    """Raised when a semantic compiler cannot produce a valid program."""


class BackendError(TopoBindError, RuntimeError):
    """Raised when an LLM backend is unreachable or returns an invalid response."""


class TaskError(TopoBindError, ValueError):
    """Raised when a task instance is malformed."""


class NoiseError(TopoBindError, ValueError):
    """Raised when a noise configuration is invalid."""
