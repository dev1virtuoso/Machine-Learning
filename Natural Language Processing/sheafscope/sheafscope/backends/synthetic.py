"""Deterministic, model-free backend for tests, CI and dry runs.

.. warning::

   **This is NOT a semantic model.**  It is a reproducible stand-in that turns
   text into pseudo-random vectors via ``blake2b`` hashing and running
   averages.  Its outputs are internally consistent (the same text always
   produces the same vectors, and texts sharing tokens are somewhat closer),
   but they carry **no semantic content whatsoever** and must never be used to
   support empirical claims about language models, coherence detection, or
   hallucination.  Use it only to exercise the plumbing (sheaf construction,
   spectrum, reporting) without a GPU or a download.

Design
------
* A token's embedding is a fixed unit vector derived deterministically from
  ``blake2b(seed | token)``; it is generated in an intrinsic ``dim``-dimensional
  semantic subspace and projected into the ``hidden_dim``-wide hidden space with
  a fixed seeded Gaussian matrix (Johnson--Lindenstrauss style, so cosine
  similarities survive the projection).
* A text's hidden state at token ``t`` is the *running average* of its token
  vectors (so a shared prefix/word makes two texts similar) plus a positional
  sinusoid; each synthetic layer re-mixes those components with different
  scale/phase coefficients.
* Everything uses numpy + the standard library only -- importing this module
  never imports torch, and calls take microseconds.

Layer indexing follows the HF backend: index ``0`` is the embedding layer and
``1..n_layers`` are the synthetic blocks, so the same
:meth:`Backend.default_layers` (55/70/85% of depth) selects meaningful
probes.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import time
from typing import Any, Sequence

import numpy as np

from sheafscope.backends.base import Backend, BackendInfo
from sheafscope.core.errors import BackendError
from sheafscope.core.types import Generation, HiddenStateBatch
from sheafscope.geometry.fisher import SparseDistribution

#: Word runs and single punctuation marks, with exact character offsets.
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

#: Small fixed vocabulary used to synthesise completions.
_WORDS = (
    "the", "a", "an", "of", "is", "are", "was", "were", "in", "on", "at",
    "to", "for", "with", "by", "from", "and", "or", "but", "that", "this",
    "these", "those", "it", "its", "as", "be", "been", "has", "have", "had",
    "not", "no", "can", "could", "may", "might", "will", "would", "should",
    "one", "two", "three", "first", "second", "also", "more", "most", "such",
    "than", "then", "when", "where", "while", "because", "therefore",
    "however", "so", "if", "each", "every", "between", "same", "different",
    "paris", "france", "capital", "city", "river", "mountain", "country",
    "theory", "system", "model", "value", "number", "language", "question",
    "answer", "example", "result", "reason", "state", "process", "part",
)


def _hash_bytes(*parts: Any) -> bytes:
    hasher = hashlib.blake2b(digest_size=16)
    for part in parts:
        hasher.update(str(part).encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.digest()


def _hash_int(*parts: Any) -> int:
    return int.from_bytes(_hash_bytes(*parts), "big")


class SyntheticBackend(Backend):
    """Deterministic hashing backend.  See the module warning: not a model."""

    #: Synthetic context limit, used for truncation bookkeeping only.
    context_length = 4096

    def __init__(
        self,
        *,
        dim: int = 64,
        seed: int = 0,
        vocab_size: int = 512,
        n_layers: int = 8,
        hidden_dim: int = 128,
        max_new_tokens: int = 64,
    ) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        self.dim = int(dim)
        self.seed = int(seed)
        self.vocab_size = int(vocab_size)
        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim)
        self.max_new_tokens = int(max_new_tokens)
        self.max_context = int(self.context_length)

        # Fixed projection from the intrinsic `dim` semantic subspace into the
        # `hidden_dim` hidden space (identity when the widths agree).
        if self.dim == self.hidden_dim:
            self._projection: np.ndarray | None = None
        else:
            rng = np.random.default_rng(_hash_int("proj", self.seed, self.dim, self.hidden_dim))
            self._projection = (
                rng.standard_normal((self.hidden_dim, self.dim)) / math.sqrt(self.dim)
            ).astype(np.float64)

        # Positional sinusoid basis (standard transformer frequency ladder).
        positions = np.arange(self.hidden_dim, dtype=np.float64)
        self._pos_freqs = 1.0 / (10000.0 ** (positions / max(self.hidden_dim, 1)))
        phase_rng = np.random.default_rng(_hash_int("phase", self.seed))
        self._pos_phase = phase_rng.uniform(0.0, 2.0 * math.pi, self.hidden_dim)

        self._token_vector_cache: dict[str, np.ndarray] = {}
        self._token_id_cache: dict[str, int] = {}

        self.info = BackendInfo(
            name="synthetic",
            model="synthetic:blake2b",
            device="cpu",
            dtype="float32",
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
            vocab_size=self.vocab_size,
            max_context=self.max_context,
            capabilities=frozenset(
                {"generate", "hidden_states", "distribution", "embed", "tokenize"}
            ),
            extra={
                "dim": self.dim,
                "seed": self.seed,
                "max_new_tokens": self.max_new_tokens,
                "note": "NOT a semantic model; CI/dry-run only",
            },
        )

    # ------------------------------------------------------------------ tokens
    def _split_tokens(self, text: str) -> tuple[list[str], np.ndarray]:
        """Word/punctuation split with exact ``(T, 2)`` character offsets."""
        tokens: list[str] = []
        offsets: list[tuple[int, int]] = []
        for match in _TOKEN_RE.finditer(text):
            tokens.append(match.group(0))
            offsets.append((match.start(), match.end()))
        array = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
        return tokens, array

    def _token_key(self, token: str) -> str:
        return token.casefold()

    def _hash_token_id(self, token: str) -> int:
        key = self._token_key(token)
        cached = self._token_id_cache.get(key)
        if cached is None:
            cached = _hash_int("tok", self.seed, key) % self.vocab_size
            self._token_id_cache[key] = cached
        return cached

    def _token_vector(self, token: str) -> np.ndarray:
        """Fixed, RNG-seeded unit vector for a token (cached)."""
        key = self._token_key(token)
        cached = self._token_vector_cache.get(key)
        if cached is not None:
            return cached
        rng = np.random.default_rng(_hash_int("vec", self.seed, key))
        intrinsic = rng.standard_normal(self.dim)
        if self._projection is not None:
            vector = self._projection @ intrinsic
        else:
            vector = intrinsic
        norm = float(np.linalg.norm(vector))
        if norm <= 0:  # pragma: no cover - degenerate RNG draw
            vector = np.zeros(self.hidden_dim, dtype=np.float64)
            vector[0] = 1.0
        else:
            vector = vector / norm
        result = np.asarray(vector, dtype=np.float32)
        self._token_vector_cache[key] = result
        return result

    def _positional(self, n_tokens: int) -> np.ndarray:
        """``(T, H)`` sinusoidal position encoding."""
        if n_tokens == 0:
            return np.zeros((0, self.hidden_dim), dtype=np.float64)
        steps = np.arange(1, n_tokens + 1, dtype=np.float64)[:, None]
        return 0.35 * np.sin(steps * self._pos_freqs[None, :] + self._pos_phase[None, :])

    def _hidden_layers(
        self, text: str, max_tokens: int | None = None
    ) -> tuple[list[str], list[int], np.ndarray, dict[int, np.ndarray]]:
        """Compute all synthetic layers for ``text`` (layer 0 = embeddings)."""
        tokens, offsets = self._split_tokens(text)
        if max_tokens is not None and len(tokens) > max_tokens:
            tokens = tokens[:max_tokens]
            offsets = offsets[:max_tokens]
        ids = [self._hash_token_id(token) for token in tokens]
        n_tokens = len(tokens)
        if n_tokens == 0:
            empty = np.zeros((0, self.hidden_dim), dtype=np.float32)
            return tokens, ids, offsets, {
                layer: empty.copy() for layer in range(self.n_layers + 1)
            }
        vectors = np.stack([self._token_vector(token) for token in tokens]).astype(np.float64)
        counts = np.arange(1, n_tokens + 1, dtype=np.float64)[:, None]
        running = np.cumsum(vectors, axis=0) / counts  # running average (T, H)
        positional = self._positional(n_tokens)
        mean_vector = running[-1]

        layers: dict[int, np.ndarray] = {}
        # Layer 0: token embeddings plus a light positional signal.
        layers[0] = np.asarray(running + 0.25 * positional, dtype=np.float32)
        for layer in range(1, self.n_layers + 1):
            scale = 1.0 + 0.10 * layer
            pos_scale = 0.6 * math.cos(0.7 * layer + 0.3)
            mean_scale = 0.25 * math.sin(0.5 * layer + 0.1)
            hidden = np.tanh(
                scale * running + pos_scale * positional + mean_scale * mean_vector
            )
            layers[layer] = np.asarray(hidden, dtype=np.float32)
        return tokens, ids, offsets, layers

    # ------------------------------------------------------------ hidden states
    def hidden_states(
        self,
        text: str,
        *,
        layers: Sequence[int] | None = None,
        system: str | None = None,
    ) -> HiddenStateBatch:
        """Token-aligned pseudo hidden states (layer 0 = embeddings)."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if system:
            # Accepted for API symmetry; ignored so offsets stay aligned.
            pass
        selected = self._select_layers(layers)
        tokens, _ids, offsets, all_layers = self._hidden_layers(
            text, max_tokens=self.max_context
        )
        return HiddenStateBatch(
            text=text,
            tokens=tokens,
            offsets=offsets,
            layers={layer: all_layers[layer] for layer in selected},
            model=self.info.model,
        )

    def _select_layers(self, layers: Sequence[int] | None) -> list[int]:
        requested = list(layers) if layers is not None else self.default_layers()
        selected = sorted({int(layer) for layer in requested})
        for layer in selected:
            if layer < 0 or layer > self.n_layers:
                raise BackendError(
                    f"hidden layer {layer} out of range; synthetic backend has layers "
                    f"0..{self.n_layers} (0 = embeddings)"
                )
        return selected

    # ------------------------------------------------------------ distribution
    def next_token_distribution(
        self, prompt: str, *, top_k: int = 64, system: str | None = None
    ) -> SparseDistribution:
        """A deterministic pseudo-distribution over ``vocab_size`` token ids.

        The ids are vocabulary indices in ``[0, vocab_size)`` (same convention
        as the HF backend); mass is a seeded random draw that is boosted on the
        prompt's own token ids, so the distribution depends on the prompt while
        remaining reproducible.
        """
        top_k = int(top_k)
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        prompt_text = str(prompt) if system is None else f"{system}\n\n{prompt}"
        prompt_hash = _hash_int("prompt", self.seed, prompt_text)
        rng = np.random.default_rng(prompt_hash % (2**63))
        logits = rng.uniform(-2.0, 2.0, self.vocab_size).astype(np.float64)
        for token_id in self.tokenize(prompt_text):
            logits[token_id] += 2.5
        shifted = np.exp(logits - logits.max())
        probs = shifted / shifted.sum()
        return SparseDistribution.from_dense(probs, top_k=min(top_k, probs.size))

    # ----------------------------------------------------------------- generate
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        n: int = 1,
        stop: Sequence[str] | None = None,
        seed: int | None = None,
        system: str | None = None,
    ) -> list[Generation]:
        """Deterministic pseudo-completion drawn from a small fixed word list."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if n < 1:
            raise ValueError("n must be >= 1")
        budget = min(int(max_new_tokens), self.max_new_tokens)
        if budget < 1:
            raise ValueError("max_new_tokens must be >= 1")
        t0 = time.perf_counter()
        effective_seed = int(seed) if seed is not None else self.seed
        prompt_hash = _hash_int("gen", effective_seed, prompt, float(temperature))
        sampled = float(temperature) > 0.0
        if sampled:
            rng = random.Random(prompt_hash % (2**63))
            texts = [self._sample_words(rng, budget) for _ in range(n)]
        else:
            text = self._greedy_words(effective_seed, prompt, budget)
            texts = [text] * n
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        prompt_tokens = len(self.tokenize(prompt))
        generations: list[Generation] = []
        for text in texts:
            text = _strip_stop(text, stop)
            token_ids = self.tokenize(text)
            finish_reason = "length" if len(token_ids) >= budget else "stop"
            generations.append(
                Generation(
                    text=text,
                    token_ids=token_ids,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    meta={
                        "latency_ms": latency_ms,
                        "temperature": float(temperature),
                        "seed": effective_seed,
                        "synthetic": True,
                    },
                )
            )
        return generations

    def _word_count(self, budget: int, entropy: int) -> int:
        """Completion length derived from the hash, clamped to the budget."""
        return max(1, min(budget, 3 + entropy % max(1, budget - 2)))

    def _greedy_words(self, seed: int, prompt: str, budget: int) -> str:
        h = _hash_int("greedy", seed, prompt)
        count = self._word_count(budget, h)
        words = [
            _WORDS[(h + position * 131) % len(_WORDS)] for position in range(count)
        ]
        return _sentence(words)

    def _sample_words(self, rng: random.Random, budget: int) -> str:
        count = rng.randint(1, budget)
        words = [_WORDS[rng.randrange(len(_WORDS))] for _ in range(count)]
        return _sentence(words)

    # ------------------------------------------------------------------- embed
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Mean last-layer hidden state, L2-normalised (``float32``)."""
        items = [str(text) for text in texts]
        if not items:
            return np.zeros((0, self.hidden_dim), dtype=np.float32)
        rows = np.zeros((len(items), self.hidden_dim), dtype=np.float32)
        for row, text in enumerate(items):
            _tokens, _ids, _offsets, layers = self._hidden_layers(
                text, max_tokens=self.max_context
            )
            last = layers[self.n_layers]
            if last.shape[0] == 0:
                continue
            vector = last.mean(axis=0)
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                rows[row] = vector / norm
        return rows

    # ---------------------------------------------------------------- tokenize
    def tokenize(self, text: str, *, with_offsets: bool = False):
        """Word/punctuation token ids, optionally with character offsets."""
        tokens, offsets = self._split_tokens(str(text))
        ids = [self._hash_token_id(token) for token in tokens]
        if with_offsets:
            return ids, offsets
        return ids

    # ------------------------------------------------------------------- close
    def close(self) -> None:
        """No resources to release; kept for API symmetry."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SyntheticBackend(dim={self.dim}, hidden_dim={self.hidden_dim}, "
            f"n_layers={self.n_layers}, vocab_size={self.vocab_size}, seed={self.seed})"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sentence(words: Sequence[str]) -> str:
    """Capitalise the first word and end the pseudo-sentence with a period."""
    if not words:
        return ""
    text = " ".join(words)
    if not text:
        return ""
    return text[0].upper() + text[1:] + "."


def _strip_stop(text: str, stop: Sequence[str] | None) -> str:
    if not stop:
        return text
    earliest = len(text)
    for marker in stop:
        if not marker:
            continue
        index = text.find(str(marker))
        if index != -1 and index < earliest:
            earliest = index
    return text[:earliest]
