"""Experiment 1 harness and statistics."""

from __future__ import annotations

from .benchmark import benchmark_geometry, benchmark_inference
from .exp1 import ExperimentResult, run_experiment1, stratified_split
from .report import render_markdown

__all__ = [
    "run_experiment1",
    "stratified_split",
    "ExperimentResult",
    "render_markdown",
    "benchmark_geometry",
    "benchmark_inference",
]
