"""Operational tooling: telemetry, artifacts, dashboards.

Nothing in this package is on the control path; the control loop only ever calls
a :class:`~fable.deploy.ops.telemetry.TelemetrySink`, and the default sink is a
no-op so a bare deployment writes nothing to disk unless asked to.
"""

from __future__ import annotations

from .telemetry import (  # noqa: F401
    Heartbeat,
    JsonlTelemetry,
    NullTelemetry,
    PrometheusExporter,
    RunArtifacts,
    TelemetrySink,
)

__all__ = [
    "Heartbeat",
    "JsonlTelemetry",
    "NullTelemetry",
    "PrometheusExporter",
    "RunArtifacts",
    "TelemetrySink",
]
