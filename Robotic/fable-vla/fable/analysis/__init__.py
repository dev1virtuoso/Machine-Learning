"""Metrics, figures and report generation."""

from .metrics import compute_metrics, forgetting_per_task, hypervolume_2d  # noqa: F401

__all__ = ["compute_metrics", "forgetting_per_task", "hypervolume_2d"]
