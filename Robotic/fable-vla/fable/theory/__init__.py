"""FABLE theory package: exact forgetting identities, subspace geometry, budgeted ledger."""

from .linear_regression import (  # noqa: F401
    TaskLossMoments,
    accumulation_bound,
    cross_term,
    exact_forgetting,
    lo_rank_factor,
    quadratic_forgetting,
    rank_bound,
    random_rank_expected_interference,
    sketch_forgetting_bound,
    sketch_upper_bound,
    stationarity_defect,
)
from .risk import GateDecision, RiskLedger, TaskRecord  # noqa: F401
from .subspace import (  # noqa: F401
    CovarianceSketch,
    StreamingMoments,
    effective_rank,
    fit_covariance_sketch,
    mean_cos2,
    principal_angles,
    subspace_drift,
    update_geometry,
)

__all__ = [
    "CovarianceSketch",
    "StreamingMoments",
    "TaskLossMoments",
    "RiskLedger",
    "TaskRecord",
    "GateDecision",
    "exact_forgetting",
    "quadratic_forgetting",
    "sketch_forgetting_bound",
    "sketch_upper_bound",
    "rank_bound",
    "accumulation_bound",
    "cross_term",
    "lo_rank_factor",
    "random_rank_expected_interference",
    "stationarity_defect",
    "principal_angles",
    "mean_cos2",
    "subspace_drift",
    "effective_rank",
    "fit_covariance_sketch",
    "update_geometry",
]
