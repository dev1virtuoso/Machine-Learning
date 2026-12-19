"""The report object: a stable, JSON-serialisable contract.

Everything the system knows about one analysed trace is in
:class:`CoherenceReport`.  It is deliberately a *plain data* object with a
versioned schema, so it can be logged, diffed, fed to an evaluator, or returned
by the HTTP API without translation.

The report is also the user interface: :meth:`CoherenceReport.explain` renders a
human-readable diagnosis, :meth:`to_markdown` produces a PR-friendly summary, and
:meth:`to_json` is the wire format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from sheafscope.core.types import Span

SCHEMA_VERSION = "1.0"


@dataclass
class Failure:
    """One localised coherence failure."""

    kind: str
    energy: float
    share: float
    severity: str = "medium"
    span: Span | None = None
    text: str = ""
    source: str = "unknown"  # response | sample | question | claim
    nodes: list[int] = field(default_factory=list)
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "energy": self.energy,
            "share": self.share,
            "severity": self.severity,
            "span": self.span.to_dict() if self.span else None,
            "text": self.text,
            "source": self.source,
            "nodes": list(self.nodes),
            "detail": dict(self.detail),
        }


@dataclass
class LayerReport:
    """Everything measured for one sheaf layer."""

    name: str
    h1_fraction: float
    residual_ratio: float
    weight: float
    active: bool
    n_nodes: int
    n_edges: int
    h0_dim: int = 0
    h1_dim: int = 0
    spectral_gap: float = 0.0
    lambda_max: float = 0.0
    coherence: float = 1.0
    fr_distance_mean: float | None = None
    projection: Mapping[str, Any] = field(default_factory=dict)
    localization: Mapping[str, Any] = field(default_factory=dict)
    axioms_passed: bool | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "h1_fraction": self.h1_fraction,
            "residual_ratio": self.residual_ratio,
            "weight": self.weight,
            "active": self.active,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "h0_dim": self.h0_dim,
            "h1_dim": self.h1_dim,
            "spectral_gap": self.spectral_gap,
            "lambda_max": self.lambda_max,
            "coherence": self.coherence,
            "fr_distance_mean": self.fr_distance_mean,
            "projection": dict(self.projection),
            "localization": dict(self.localization),
            "axioms_passed": self.axioms_passed,
            "extra": dict(self.extra),
        }


@dataclass
class CoherenceReport:
    """The complete diagnosis of one traced generation."""

    score: float
    raw_score: float
    level: str
    severity: str
    layers: dict[str, LayerReport] = field(default_factory=dict)
    failures: list[Failure] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)
    timing_ms: dict[str, float] = field(default_factory=dict)
    backend: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    text: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    axioms: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
    p_value: float | None = None

    # ------------------------------------------------------------------ export
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "score": self.score,
            "raw_score": self.raw_score,
            "p_value": self.p_value,
            "level": self.level,
            "severity": self.severity,
            "layers": {k: v.to_dict() for k, v in self.layers.items()},
            "failures": [f.to_dict() for f in self.failures],
            "features": dict(self.features),
            "timing_ms": dict(self.timing_ms),
            "backend": dict(self.backend),
            "model": dict(self.model),
            "text": dict(self.text),
            "config": dict(self.config),
            "calibration": dict(self.calibration),
            "axioms": dict(self.axioms),
            "warnings": list(self.warnings),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False, ensure_ascii=False)

    @property
    def total_ms(self) -> float:
        return float(sum(self.timing_ms.values()))

    @property
    def is_incoherent(self) -> bool:
        return self.level == "incoherent"

    def active_layers(self) -> list[LayerReport]:
        return [layer for layer in self.layers.values() if layer.active]

    # ----------------------------------------------------------------- renders
    def headline(self) -> str:
        return (
            f"{self.level.upper()}  score={self.score:.3f}  raw={self.raw_score:.3f}  "
            f"p={('n/a' if self.p_value is None else f'{self.p_value:.3f}')}  "
            f"({self.total_ms:.0f} ms)"
        )

    def explain(self) -> str:
        """Human-readable diagnosis."""
        lines: list[str] = []
        lines.append("SheafScope coherence report")
        lines.append("=" * 34)
        lines.append(
            f"model        : {self.model.get('model', '?')}  "
            f"({self.model.get('backend', '?')}, {self.model.get('device', '?')})"
        )
        lines.append(f"score        : {self.score:.4f}   ({self.level}, severity {self.severity})")
        if self.p_value is not None:
            lines.append(
                f"conformal p  : {self.p_value:.4f}   "
                f"(alpha=0.05 -> {'reject coherence' if self.p_value <= 0.05 else 'cannot reject'})"
            )
        lines.append(f"raw energy   : {self.raw_score:.4f}  (weighted mean h1 fraction)")
        if self.layers:
            lines.append("")
            lines.append("layers")
            lines.append(
                f"  {'layer':<16}{'nodes':>6}{'edges':>7}{'h1%':>8}{'gap/λmax':>10}{'weight':>8}"
            )
            for layer in self.layers.values():
                if not layer.active:
                    continue
                gap = layer.spectral_gap / layer.lambda_max if layer.lambda_max > 0 else 0.0
                lines.append(
                    f"  {layer.name:<16}{layer.n_nodes:>6}{layer.n_edges:>7}"
                    f"{100 * layer.h1_fraction:>7.1f}%{gap:>10.3f}{layer.weight:>8.2f}"
                )
        if self.failures:
            lines.append("")
            lines.append("failures")
            for i, f in enumerate(self.failures[:6], 1):
                where = f.span.text.strip() if f.span and f.span.text else f.text.strip()
                where = where.replace("\n", " ")
                if len(where) > 90:
                    where = where[:87] + "..."
                lines.append(
                    f"  {i}. [{f.severity:<8}] {f.kind:<18} share={f.share:5.1%}  {where!r}"
                )
        if self.warnings:
            lines.append("")
            lines.append("warnings")
            for w in self.warnings:
                lines.append(f"  ! {w}")
        lines.append("")
        lines.append(f"timing: {', '.join(f'{k}={v:.1f}ms' for k, v in self.timing_ms.items())}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Compact Markdown summary (used by CI comments and the server UI)."""
        rows = [
            "| layer | nodes | edges | h1 fraction | gap / λmax | active |",
            "| --- | ---: | ---: | ---: | ---: | :---: |",
        ]
        for layer in self.layers.values():
            gap = layer.spectral_gap / layer.lambda_max if layer.lambda_max > 0 else 0.0
            rows.append(
                f"| {layer.name} | {layer.n_nodes} | {layer.n_edges} | "
                f"{100 * layer.h1_fraction:.1f}% | {gap:.3f} | {'yes' if layer.active else 'no'} |"
            )
        out = [
            f"**SheafScope** — `{self.level}` (score `{self.score:.3f}`, raw `{self.raw_score:.3f}`)",
            "",
            *rows,
        ]
        if self.failures:
            out += ["", "**Localised failures**", ""]
            for f in self.failures[:5]:
                where = (f.span.text if f.span else f.text).strip().replace("\n", " ")
                out.append(f"- `{f.kind}` ({f.share:.0%}): {where[:160]}")
        return "\n".join(out)

    def summary_line(self) -> str:
        return (
            f"score={self.score:.3f} level={self.level} "
            f"failures={len(self.failures)} ms={self.total_ms:.0f}"
        )
