"""Exception hierarchy for SheafScope.

Every error raised by the library derives from :class:`SheafScopeError` so that
embedders can catch a single type at the process boundary (the HTTP server maps
it to a structured 4xx/5xx payload).
"""

from __future__ import annotations


class SheafScopeError(Exception):
    """Base class for all SheafScope errors."""


class ConfigurationError(SheafScopeError):
    """Invalid or contradictory configuration."""


class BackendError(SheafScopeError):
    """A model backend failed, is unavailable, or lacks a required capability."""


class CapabilityError(BackendError):
    """The backend does not expose a capability the requested analysis needs.

    For example, a remote OpenAI-compatible endpoint exposes token
    distributions but no hidden states; the statistical layer can run, the
    linear layer cannot.
    """


class ModelNotAvailableError(BackendError):
    """The requested model weights could not be located or loaded."""


class SheafConstructionError(SheafScopeError):
    """The sheaf specification is malformed (bad dims, dangling edges, ...)."""


class NumericalError(SheafScopeError):
    """A numerical routine failed to converge or produced non-finite output."""


class CalibrationError(SheafScopeError):
    """A calibration artefact is missing, stale, or incompatible."""
