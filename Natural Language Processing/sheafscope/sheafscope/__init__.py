"""SheafScope -- axiomatic meaning spaces for local language models.

SheafScope gives *meaning* an operational mathematical identity.  A meaning
space is modelled as a cellular sheaf over a graph of contexts, equipped with a
Fisher--Rao (information-geometric) metric on its stalks.  Coherence is then
either the existence of a global section (``H^0``) or the size of the gluing
obstruction (``H^1``), and the whole apparatus is computable on consumer
hardware.

The public surface is deliberately small::

    from sheafscope import CoherenceAnalyzer, AnalysisConfig, load_backend

    backend = load_backend("hf", model="Qwen/Qwen2.5-1.5B-Instruct")
    analyzer = CoherenceAnalyzer(backend, AnalysisConfig())
    report = analyzer.analyze(prompt="...", response="...")
    print(report.score, report.level, report.failures)

Sub-imports
-----------
The numerical core (``sheafscope.sheaf``, ``sheafscope.geometry``,
``sheafscope.core``) has **no** dependency on torch/transformers or on the graph
builders.  Top-level names are resolved lazily so importing a single submodule
never drags in the model stack::

    from sheafscope.sheaf import CellularSheaf        # numpy only
    from sheafscope.backends import load_backend      # imports torch on demand

See ``docs/THEORY.md`` for the axioms and the propositions they support.
"""

from __future__ import annotations

from typing import Any

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CoherenceAnalyzer",
    "AnalysisConfig",
    "CoherenceReport",
    "LayerReport",
    "Failure",
    "Span",
    "Section",
    "SheafGraph",
    "CellularSheaf",
    "SheafSpectrum",
    "AxiomReport",
    "fisher_rao_distance",
    "fisher_rao_distance_sq",
    "SparseDistribution",
    "Backend",
    "BackendInfo",
    "load_backend",
    "available_backends",
    "SheafScopeError",
    "BackendError",
    "ConfigurationError",
]

_LAZY: dict[str, tuple[str, str]] = {
    "CoherenceAnalyzer": ("sheafscope.analysis.analyzer", "CoherenceAnalyzer"),
    "AnalysisConfig": ("sheafscope.analysis.analyzer", "AnalysisConfig"),
    "CoherenceReport": ("sheafscope.analysis.report", "CoherenceReport"),
    "LayerReport": ("sheafscope.analysis.report", "LayerReport"),
    "Failure": ("sheafscope.analysis.report", "Failure"),
    "Span": ("sheafscope.core.types", "Span"),
    "Section": ("sheafscope.core.types", "Section"),
    "SheafGraph": ("sheafscope.core.types", "SheafGraph"),
    "CellularSheaf": ("sheafscope.sheaf.cellular", "CellularSheaf"),
    "SheafSpectrum": ("sheafscope.sheaf.spectrum", "SheafSpectrum"),
    "AxiomReport": ("sheafscope.sheaf.axioms", "AxiomReport"),
    "fisher_rao_distance": ("sheafscope.geometry.fisher", "fisher_rao_distance"),
    "fisher_rao_distance_sq": ("sheafscope.geometry.fisher", "fisher_rao_distance_sq"),
    "SparseDistribution": ("sheafscope.geometry.fisher", "SparseDistribution"),
    "Backend": ("sheafscope.backends.base", "Backend"),
    "BackendInfo": ("sheafscope.backends.base", "BackendInfo"),
    "load_backend": ("sheafscope.backends.base", "load_backend"),
    "available_backends": ("sheafscope.backends.base", "available_backends"),
    "SheafScopeError": ("sheafscope.core.errors", "SheafScopeError"),
    "BackendError": ("sheafscope.core.errors", "BackendError"),
    "ConfigurationError": ("sheafscope.core.errors", "ConfigurationError"),
}


def __getattr__(name: str) -> Any:
    """Resolve public names lazily (PEP 562)."""
    try:
        module_name, attr = _LAZY[name]
    except KeyError as exc:  # pragma: no cover - normal AttributeError path
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    import importlib

    module = importlib.import_module(module_name)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:  # pragma: no cover - cosmetic
    return sorted(set(__all__) | set(globals()))
