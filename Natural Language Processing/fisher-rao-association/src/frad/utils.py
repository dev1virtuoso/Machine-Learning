"""Numerically careful small helpers shared across the package."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.special import logsumexp as _scipy_logsumexp

__all__ = [
    "softmax",
    "log_softmax",
    "logsumexp",
    "stable_hash",
    "ensure_rng",
    "as_probabilities",
    "sigmoid",
    "timer",
    "write_json",
    "read_json",
    "chunked",
    "format_float",
]


def logsumexp(values: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    return _scipy_logsumexp(np.asarray(values, dtype=np.float64), axis=axis, keepdims=keepdims)


def log_softmax(logits: np.ndarray, temperature: float = 1.0, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax with an explicit temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    return scaled - logsumexp(scaled, axis=axis, keepdims=True)


def softmax(logits: np.ndarray, temperature: float = 1.0, axis: int = -1) -> np.ndarray:
    return np.exp(log_softmax(logits, temperature=temperature, axis=axis))


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def as_probabilities(values: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Normalise non-negative weights to a floored probability vector."""
    array = np.asarray(values, dtype=np.float64)
    if np.any(array < 0):
        raise ValueError("weights must be non-negative")
    total = float(array.sum())
    if total <= 0:
        raise ValueError("weights sum to zero")
    array = np.clip(array / total, floor, None)
    return array / array.sum()


def stable_hash(text: str) -> int:
    """Deterministic 64-bit hash (independent of Python's hash randomisation)."""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def ensure_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def chunked(items: Iterable, size: int):
    """Yield lists of at most ``size`` items."""
    if size <= 0:
        raise ValueError("size must be positive")
    batch: list = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


class timer:
    """Context manager measuring wall-clock seconds.

    >>> with timer() as t:
    ...     pass
    >>> t.elapsed >= 0
    True
    """

    def __init__(self) -> None:
        self.elapsed: float = 0.0

    def __enter__(self) -> timer:
        import time

        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        import time

        self.elapsed = time.perf_counter() - self._start


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serialisable")


def format_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return str(value)
    return f"{value:.{digits}f}"
