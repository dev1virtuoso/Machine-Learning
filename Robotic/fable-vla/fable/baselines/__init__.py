"""Baseline registry: every method is a config preset of the same runner."""

from .registry import BASELINES, build_baseline_config, describe_baselines  # noqa: F401

__all__ = ["BASELINES", "build_baseline_config", "describe_baselines"]
