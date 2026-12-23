"""Exception hierarchy for FRAD.

Every error raised intentionally by the library derives from :class:`FradError`
so that callers (CLI, API, notebooks) can separate user/config errors from
unexpected failures.
"""

from __future__ import annotations


class FradError(Exception):
    """Base class for all FRAD errors."""


class ConfigError(FradError):
    """Invalid or inconsistent configuration."""


class DataError(FradError):
    """Dataset, manifest or audio decoding problem."""


class GeometryError(FradError):
    """A geometric quantity could not be computed reliably."""


class BackendNotAvailableError(FradError):
    """The requested model backend is not installed or its weights are missing.

    The message always contains an actionable installation hint.
    """


class CalibrationError(FradError):
    """Calibration failed (degenerate labels, missing train split, ...)."""


class ExperimentError(FradError):
    """The experiment protocol cannot be executed with the given inputs."""
