"""FABLE -- Forgetting-Aware Bound-guided LoRA scheduling for edge VLA adaptation.

Quick start::

    from fable import ExperimentConfig, run_stream
    cfg = ExperimentConfig().apply_overrides(["data.train_per_task=256", "train.epochs=3"])
    result = run_stream(cfg)
    print(result.metrics)
"""

from .config import ExperimentConfig  # noqa: F401
from .continual.stream import StreamResult, run_stream  # noqa: F401
from .theory.linear_regression import exact_forgetting, rank_bound  # noqa: F401
from .theory.risk import RiskLedger  # noqa: F401

__version__ = "0.1.0"
__all__ = ["ExperimentConfig", "run_stream", "StreamResult", "RiskLedger", "exact_forgetting", "rank_bound"]
