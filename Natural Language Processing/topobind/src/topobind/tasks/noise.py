"""Noise channels for semantic robustness experiments.

Three channels are supported:

``statement``
    A whole statement is misread (replace with a random statement of the same kind).
    This models a parser-level semantic error.
``token``
    Individual surface tokens are corrupted independently with probability ``p``.
    This models a lexer/reader error and is the channel used in the benchmark.
``embedding``
    A continuous embedding is perturbed and then quantised back to the finite
    semantic codebook.  Because quantisation is a locally constant map, a small
    perturbation is *exactly* ignored — the discrete analogue of a topological
    invariant being unchanged by a small deformation.  :class:`SemanticCodebook`
    measures the flip probability as a function of the perturbation scale.

All channels are deterministic given a ``random.Random`` instance.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..errors import NoiseError
from .binding import BindingInstance, Statement, reference_solve_statements


@dataclass(frozen=True)
class NoiseConfig:
    """A noise configuration."""

    kind: str = "token"  # "token" | "statement" | "embedding"
    p: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("token", "statement", "embedding"):
            raise NoiseError(f"unknown noise kind {self.kind!r}")
        if not 0.0 <= float(self.p) <= 1.0:
            raise NoiseError(f"noise probability must be in [0, 1], got {self.p!r}")


# --------------------------------------------------------------------------- token channel
def corrupt_sequence(
    tokens: Sequence[str],
    alternatives: dict[str, Sequence[str]],
    p: float,
    rng: random.Random,
) -> tuple[str, ...]:
    """Replace each token with a random alternative with probability ``p``."""
    out: list[str] = []
    for tok in tokens:
        if tok in alternatives and rng.random() < p:
            choices = [t for t in alternatives[tok] if t != tok]
            out.append(rng.choice(choices) if choices else tok)
        else:
            out.append(tok)
    return tuple(out)


def token_alternatives(
    variables: Sequence[str], values: Sequence[str]
) -> dict[str, Sequence[str]]:
    """Plausible substitutions for each token of the formal binding language."""
    alts: dict[str, Sequence[str]] = {}
    for v in variables:
        alts[v] = [x for x in variables if x != v]
    for val in values:
        alts[val] = [x for x in values if x != val]
    return alts


def parse_tokens(
    tokens: Sequence[str],
    variables: Sequence[str],
    values: Sequence[str],
) -> tuple[tuple[Statement, ...], str]:
    """Parse a (possibly corrupted) formal token stream back into statements.

    Raises :class:`NoiseError` when the stream is structurally unreadable.
    """
    var_set = set(variables)
    val_set = set(values)
    statements: list[Statement] = []
    query: str | None = None
    i = 0
    while i < len(tokens):
        head = tokens[i]
        if head == "ASG" or head == "ALI":
            if i + 2 >= len(tokens):
                raise NoiseError("truncated statement in token stream")
            target, operand = tokens[i + 1], tokens[i + 2]
            if target not in var_set:
                raise NoiseError(f"unknown target variable {target!r}")
            if head == "ASG":
                if operand not in val_set:
                    raise NoiseError(f"unknown value {operand!r}")
                statements.append(Statement("assign", target, value=operand))
            else:
                if operand not in var_set:
                    raise NoiseError(f"unknown source variable {operand!r}")
                statements.append(Statement("alias", target, source=operand))
            i += 3
        elif head == "QRY":
            if i + 1 >= len(tokens):
                raise NoiseError("truncated query")
            query = tokens[i + 1]
            i += 2
        else:
            raise NoiseError(f"unexpected token {head!r}")
    if query is None or query not in var_set:
        raise NoiseError("token stream has no valid query")
    return tuple(statements), query


def apply_token_noise(instance: BindingInstance, p: float, rng: random.Random) -> BindingInstance:
    """Corrupt the formal token stream of a binding instance.

    The corrupted stream is re-parsed and the reference answer is recomputed, so
    the returned instance is a *well-formed but different* problem — exactly the
    situation a real reader faces under perceptual noise.
    """
    if p == 0.0:
        return instance
    tokens = instance.render_tokens()
    alts = token_alternatives(instance.variables, instance.values)
    noisy = corrupt_sequence(tokens, alts, p, rng)
    statements, query = parse_tokens(noisy, instance.variables, instance.values)
    return replace(
        instance,
        statements=statements,
        query=query,
        answer=reference_solve_statements(statements, query),
    )


def apply_statement_noise(
    instance: BindingInstance, p: float, rng: random.Random
) -> BindingInstance:
    """Replace whole statements with random same-kind statements with probability ``p``."""
    out: list[Statement] = []
    for s in instance.statements:
        if rng.random() < p:
            if s.kind == "alias":
                src = rng.choice(instance.variables)
                out.append(Statement("alias", s.target, source=src, is_distractor=s.is_distractor))
            else:
                out.append(
                    Statement(
                        s.kind,
                        s.target,
                        value=rng.choice(instance.values),
                        is_distractor=s.is_distractor,
                    )
                )
        else:
            out.append(s)
    stmts = tuple(out)
    return replace(instance, statements=stmts, answer=reference_solve_statements(stmts, instance.query))


def apply_noise(instance: BindingInstance, cfg: NoiseConfig, rng: random.Random) -> BindingInstance:
    """Apply the configured semantic noise channel to a binding instance."""
    if cfg.p == 0.0:
        return instance
    if cfg.kind == "token":
        return apply_token_noise(instance, cfg.p, rng)
    if cfg.kind == "statement":
        return apply_statement_noise(instance, cfg.p, rng)
    raise NoiseError("embedding noise must be applied through SemanticCodebook, not to an instance")


# --------------------------------------------------------------------------- embedding channel
class SemanticCodebook:
    """A finite semantic codebook embedded in R^d with nearest-neighbour quantisation.

    Each symbol gets a unit vector; an observation is ``codeword + N(0, sigma^2 I)``;
    the read-out is the nearest codeword.  The quantiser is *locally constant*: for
    any perturbation smaller than half the minimum Voronoi clearance the symbol is
    recovered exactly.  ``flip_probability`` estimates the per-symbol read error
    ``p(sigma)``, which is the input to the discrete noise model.
    """

    def __init__(self, symbols: Sequence[str], dim: int = 16, seed: int = 0) -> None:
        if len(symbols) < 2:
            raise NoiseError("a codebook needs at least two symbols")
        self.symbols = tuple(symbols)
        self.dim = int(dim)
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(len(symbols), self.dim))
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        self.vectors = raw

    def nearest(self, observation: np.ndarray) -> int:
        """Index of the closest codeword."""
        distances = np.linalg.norm(self.vectors - observation[None, :], axis=1)
        return int(np.argmin(distances))

    def read(self, index: int, sigma: float, rng: np.random.Generator) -> int:
        """Simulate one noisy read of symbol ``index``."""
        obs = self.vectors[index] + rng.normal(scale=sigma, size=self.dim)
        return self.nearest(obs)

    def flip_probability(self, sigma: float, trials: int = 2000, seed: int = 0) -> float:
        """Monte-Carlo estimate of the per-symbol misread probability."""
        rng = np.random.default_rng(seed)
        flips = 0
        for _ in range(trials):
            idx = int(rng.integers(0, len(self.symbols)))
            flips += int(self.read(idx, sigma, rng) != idx)
        return flips / trials

    def minimum_clearance(self) -> float:
        """Half the minimum pairwise codeword distance: the safe perturbation radius."""
        best = float("inf")
        for i in range(len(self.symbols)):
            for j in range(i + 1, len(self.symbols)):
                best = min(best, float(np.linalg.norm(self.vectors[i] - self.vectors[j])))
        return 0.5 * best


def estimate_noise_curve(
    symbols: Iterable[str], sigmas: Sequence[float], dim: int = 16, trials: int = 2000, seed: int = 0
) -> dict[float, float]:
    """Map perturbation scales to per-symbol misread probabilities."""
    book = SemanticCodebook(list(symbols), dim=dim, seed=seed)
    return {float(s): book.flip_probability(float(s), trials=trials, seed=seed) for s in sigmas}
