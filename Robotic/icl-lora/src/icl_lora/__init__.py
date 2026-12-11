"""ICL -> LoRA control: analytic adaptation, deployed on a 7-DOF OpenArm arm.

The package root is deliberately import-light: the deployment runtime and the
OpenArm model are NumPy-only, and PyTorch is imported lazily only when the
analytic translation layer or the VLA study is used.
"""

from __future__ import annotations

__version__ = "0.2.0"

_LAZY = {
    "LinearActionHead": ("lora", "LinearActionHead"),
    "LoRAAdapter": ("lora", "LoRAAdapter"),
    "LoRABank": ("lora", "LoRABank"),
    "LoRAFactors": ("lora", "LoRAFactors"),
    "AdaptationResult": ("translation", "AdaptationResult"),
    "ICLToLoRATranslator": ("translation", "ICLToLoRATranslator"),
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        module_name, attribute = _LAZY[name]
        module = importlib.import_module(f".{module_name}", __name__)
        return getattr(module, attribute)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals()) + list(_LAZY))


__all__ = ["__version__", *_LAZY]
