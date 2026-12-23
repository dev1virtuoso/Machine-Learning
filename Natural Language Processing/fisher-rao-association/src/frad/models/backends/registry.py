"""Backend registry: name -> implementation, availability probes, factory."""

from __future__ import annotations

from typing import Type

from ...config import AppConfig
from ...errors import ConfigError
from .base import AudioConceptBackend
from .clap import ClapBackend
from .qwen_audio import QwenAudioBackend
from .synthetic import SyntheticBackend

__all__ = ["BACKEND_REGISTRY", "create_backend", "backend_status", "available_backends"]

BACKEND_REGISTRY: dict[str, Type[AudioConceptBackend]] = {
    "synthetic": SyntheticBackend,
    "clap": ClapBackend,
    "qwen_audio": QwenAudioBackend,
}


def create_backend(config: AppConfig, load: bool = False) -> AudioConceptBackend:
    """Instantiate (and optionally load) the backend selected by ``config``."""
    name = config.backend.name
    if name not in BACKEND_REGISTRY:
        raise ConfigError(f"unknown backend {name!r}; available: {sorted(BACKEND_REGISTRY)}")
    cls = BACKEND_REGISTRY[name]
    if name == "synthetic":
        backend: AudioConceptBackend = SyntheticBackend(config.backend, seed=config.seed)
    else:
        backend = cls(config.backend)
    if load:
        backend.load()
    return backend


def backend_status(name: str) -> dict:
    """Availability report for one backend (no weights are downloaded)."""
    if name not in BACKEND_REGISTRY:
        raise ConfigError(f"unknown backend {name!r}")
    cls = BACKEND_REGISTRY[name]
    available, reason = cls.is_available()
    return {
        "name": name,
        "available": bool(available),
        "reason": reason,
        "default_model": {
            "clap": "laion/clap-htsat-unfused",
            "qwen_audio": "Qwen/Qwen2-Audio-7B-Instruct",
            "synthetic": None,
        }[name],
    }


def available_backends() -> dict[str, dict]:
    return {name: backend_status(name) for name in BACKEND_REGISTRY}
