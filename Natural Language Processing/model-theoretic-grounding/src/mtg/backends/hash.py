"""A deterministic, dependency-free encoder backend.

This backend does not understand language; it maps a token and a small window
around it into a fixed-size vector with feature hashing.  It exists so that the
whole pipeline -- data generation, probe training, evaluation, serving, tests --
runs on a laptop with no model download and in CI.  It is also a useful
sanity baseline: any probe result that does not beat this backend on
type prediction is not learning much beyond surface word identity.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..parser import tokenize_with_offsets
from .base import Backend, Encoded

_WINDOW = 3
_HASHES_PER_FEATURE = 3


def _hash(feature: str, dim: int, salt: int = 0) -> Tuple[int, float]:
    digest = hashlib.blake2b(
        f"{salt}:{feature}".encode("utf-8"), digest_size=8
    ).digest()
    value = int.from_bytes(digest, "big")
    index = value % dim
    sign = 1.0 if (value >> 63) & 1 else -1.0
    return index, sign


class HashBackend(Backend):
    """Feature-hashing encoder with a fixed 128-dimensional hidden state."""

    name = "hash"
    supports_generation = False

    def __init__(self, hidden_size: int = 128, seed: int = 0) -> None:
        self.hidden_size = hidden_size
        self.n_layers = 1
        self.layers = (0,)
        self.device = "cpu"
        self.seed = seed
        self.name = "hash"

    def _token_vector(self, tokens: Sequence[str], index: int) -> np.ndarray:
        vector = np.zeros(self.hidden_size, dtype=np.float32)
        words = [tokens[index]]
        for distance in range(1, _WINDOW + 1):
            for offset in (-distance, distance):
                j = index + offset
                if 0 <= j < len(tokens):
                    words.append(f"w{distance}:{tokens[j]}")
        words.append(f"pos:{index}")
        for word in words:
            for salt in range(_HASHES_PER_FEATURE):
                idx, sign = _hash(word, self.hidden_size, salt + self.seed)
                vector[idx] += sign
        norm = float(np.linalg.norm(vector))
        if norm > 1e-8:
            vector /= norm
        return vector

    def encode(self, texts: Sequence[str], keep_tail: bool = False) -> List[Encoded]:
        results: List[Encoded] = []
        for text in texts:
            spans = tokenize_with_offsets(text)
            tokens = [s.text for s in spans]
            offsets = [(s.start, s.end) for s in spans]
            if not tokens:
                results.append(
                    Encoded(text=text, tokens=[], offsets=[], hidden={0: np.zeros((0, self.hidden_size), dtype=np.float32)})
                )
                continue
            matrix = np.stack(
                [self._token_vector([t.lower() for t in tokens], i) for i in range(len(tokens))]
            )
            results.append(
                Encoded(text=text, tokens=tokens, offsets=offsets, hidden={0: matrix})
            )
        return results

    def info(self) -> Dict[str, Any]:
        info = super().info()
        info["seed"] = self.seed
        return info
