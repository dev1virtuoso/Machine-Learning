"""Analysis pipeline: probing, sheaf construction, scoring, calibration, repair."""

from sheafscope.analysis.calibration import Calibration, auroc, evaluate_calibration
from sheafscope.analysis.report import CoherenceReport, Failure, LayerReport

__all__ = [
    "Calibration",
    "CoherenceReport",
    "Failure",
    "LayerReport",
    "auroc",
    "evaluate_calibration",
]


def __getattr__(name: str):
    # Lazy re-exports keep `import sheafscope.analysis` cheap and avoid importing
    # the graph builders (which pull in the backend protocol) for pure-math use.
    if name in {"CoherenceAnalyzer", "AnalysisConfig", "analyze_many"}:
        from sheafscope.analysis import analyzer

        return getattr(analyzer, name)
    if name in {"CoherenceRepairer", "RepairConfig", "RepairResult"}:
        from sheafscope.analysis import repair

        return getattr(repair, name)
    raise AttributeError(name)
