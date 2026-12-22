"""Benchmark harness: exact topological engine vs trained neural baselines."""

from __future__ import annotations

from .experiments import (
    protection_experiment,
    readout_radius_experiment,
    verification_value_experiment,
)
from .metrics import accuracy, bootstrap_ci, paired_bootstrap_delta, summarize, wilson_interval
from .plots import (
    plot_accuracy_vs_length,
    plot_accuracy_vs_noise,
    plot_latency,
    plot_readout_radius,
)
from .runner import (
    BenchConfig,
    BenchReport,
    Observation,
    evaluate_bounded_window,
    evaluate_topobind,
    evaluate_topobind_noisy,
    run_benchmark,
)

__all__ = [
    "BenchConfig",
    "BenchReport",
    "Observation",
    "accuracy",
    "bootstrap_ci",
    "evaluate_bounded_window",
    "evaluate_topobind",
    "evaluate_topobind_noisy",
    "paired_bootstrap_delta",
    "plot_accuracy_vs_length",
    "plot_accuracy_vs_noise",
    "plot_latency",
    "plot_readout_radius",
    "protection_experiment",
    "readout_radius_experiment",
    "run_benchmark",
    "summarize",
    "verification_value_experiment",
    "wilson_interval",
]
