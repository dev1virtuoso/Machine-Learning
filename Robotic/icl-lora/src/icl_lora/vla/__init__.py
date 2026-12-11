"""Phase-2 study: closed-form LoRA initialisation for a small VLA surrogate.

This subpackage is self-contained under ``src/icl_lora/vla`` and reuses the
project's analytic core (``icl_lora.translation``) as the closed-form solver.

Modules
-------
data            rendered 2-D manipulation suite, tokenizer, splits.
model           vision/text encoders + flow-matching action expert, save/load.
lora_all        generic LoRA injector over every ``nn.Linear``, init strategies.
analytic_init   layer-activation hooks + closed-form RRR initialiser.
adapt           fine-tuning strategies, adaptation loops, evaluation metrics.
study           end-to-end Phase-2 orchestrator (pretrain, adapt, figures).
cli_vla         ``python -m icl_lora.vla.cli_vla`` command line entry point.
"""

from __future__ import annotations

__all__ = ["data", "model", "lora_all", "analytic_init", "adapt", "study"]
