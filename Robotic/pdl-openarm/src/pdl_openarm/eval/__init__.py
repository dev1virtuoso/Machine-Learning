"""Evaluation: linear probing benchmark and zero-shot magnitude extrapolation."""
from pdl_openarm.eval.probe import (
    RidgeProbe,
    bootstrap_ci,
    group_kfold_splits,
    permutation_pvalue,
    ridge_fit,
    ridge_probe_r2,
    r2_score,
)
from pdl_openarm.eval.benchmark import dimensional_probing_benchmark
from pdl_openarm.eval.extrapolate import zero_shot_extrapolation, piecewise_fit

__all__ = [
    "RidgeProbe",
    "bootstrap_ci",
    "group_kfold_splits",
    "permutation_pvalue",
    "ridge_fit",
    "ridge_probe_r2",
    "r2_score",
    "dimensional_probing_benchmark",
    "zero_shot_extrapolation",
    "piecewise_fit",
]
