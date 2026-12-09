"""ICL -> LoRA control translation layer.

A runnable reference system that turns in-context linear regression into a
low-rank LoRA update for a frozen robot action head.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .lora import LinearActionHead, LoRAAdapter, LoRABank, LoRAFactors
from .translation import AdaptationResult, ICLToLoRATranslator

__all__ = [
    "__version__",
    "AdaptationResult",
    "ICLToLoRATranslator",
    "LinearActionHead",
    "LoRAAdapter",
    "LoRABank",
    "LoRAFactors",
]
