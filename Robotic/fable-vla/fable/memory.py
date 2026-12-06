"""Device memory accounting.

The target deployment is a consumer GPU (>= 8 GiB).  This module provides a single
portable tracker so that every reported number in ``results/`` carries the peak
accelerator footprint measured the same way on CUDA / MPS / CPU.
"""

from __future__ import annotations

import resource
import sys
from dataclasses import dataclass, field
from typing import Dict

import torch

from .utils import device_total_memory_mb

_MB = 1024.0 * 1024.0


def _process_rss_mb() -> float:
    """Peak resident set size of the process in MiB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB
    if sys.platform == "darwin":
        return usage / _MB
    return usage / 1024.0


def current_memory_mb(device: torch.device) -> float:
    """Currently allocated tensor memory on ``device`` in MiB."""
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device) / _MB
    if device.type == "mps":
        try:
            return torch.mps.current_allocated_memory() / _MB
        except Exception:  # pragma: no cover
            return 0.0
    return _process_rss_mb()


@dataclass
class MemoryTracker:
    """Tracks peak accelerator memory between :meth:`reset` and the final read."""

    device: torch.device
    budget_mb: float = 0.0
    samples: int = 0
    peak_mb: float = 0.0
    peak_cpu_mb: float = 0.0
    base_mb: float = 0.0
    _history: list = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device) if torch.cuda.is_available() else None
        self.reset()

    # -- lifecycle ---------------------------------------------------------------------
    def reset(self) -> "MemoryTracker":
        self.samples = 0
        self.peak_mb = 0.0
        self.peak_cpu_mb = 0.0
        self._history = []
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        self.base_mb = current_memory_mb(self.device)
        return self

    def sample(self) -> float:
        """Record the current footprint and return it (MiB)."""
        if self.device.type == "cuda":
            alloc = torch.cuda.max_memory_allocated(self.device) / _MB
        else:
            alloc = current_memory_mb(self.device)
        self.samples += 1
        self.peak_mb = max(self.peak_mb, alloc)
        self.peak_cpu_mb = max(self.peak_cpu_mb, _process_rss_mb())
        if self.samples % 8 == 0 or len(self._history) < 4:
            self._history.append(round(alloc, 3))
        return alloc

    # -- readings ----------------------------------------------------------------------
    @property
    def delta_mb(self) -> float:
        """Peak memory above the post-load baseline (MiB)."""
        return max(self.peak_mb - self.base_mb, 0.0)

    def utilisation(self) -> float:
        """Peak footprint as a fraction of the configured budget (1.0 when unknown)."""
        if self.budget_mb <= 0:
            return 0.0
        return self.peak_mb / self.budget_mb

    def over_budget(self, margin: float = 1.0) -> bool:
        return self.budget_mb > 0 and self.peak_mb > margin * self.budget_mb

    def as_dict(self) -> Dict[str, float]:
        return {
            "device": str(self.device),
            "peak_mb": round(self.peak_mb, 2),
            "base_mb": round(self.base_mb, 2),
            "delta_mb": round(self.delta_mb, 2),
            "peak_cpu_mb": round(self.peak_cpu_mb, 2),
            "budget_mb": round(self.budget_mb, 2),
            "samples": self.samples,
        }


def auto_memory_budget_mb(device: torch.device, frac: float = 0.85) -> float:
    """Budget derived from the accelerator's total memory (0 when unknown)."""
    total = device_total_memory_mb(device)
    if total <= 0:
        return 0.0
    return float(total * frac)
