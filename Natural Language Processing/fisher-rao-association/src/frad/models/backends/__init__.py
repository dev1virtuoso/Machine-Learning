"""Frozen audio-text backends."""

from __future__ import annotations

from .base import AudioConceptBackend, BackendInfo
from .clap import ClapBackend
from .qwen_audio import QwenAudioBackend
from .registry import BACKEND_REGISTRY, available_backends, backend_status, create_backend
from .synthetic import SyntheticBackend

__all__ = [
    "AudioConceptBackend",
    "BackendInfo",
    "SyntheticBackend",
    "ClapBackend",
    "QwenAudioBackend",
    "BACKEND_REGISTRY",
    "create_backend",
    "backend_status",
    "available_backends",
]
