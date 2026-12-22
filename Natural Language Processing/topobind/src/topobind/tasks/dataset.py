"""Dataset helpers: turn task instances into text pairs and prompts."""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .binding import BindingInstance


@dataclass(frozen=True)
class TextPair:
    """One supervised example: an input token string and its target string."""

    input_text: str
    target_text: str


def tokens_to_text(tokens: Sequence[str]) -> str:
    """Join a token stream with single spaces."""
    return " ".join(tokens)


def instance_to_pair(instance: BindingInstance) -> TextPair:
    """Serialise a binding instance for a sequence-to-sequence baseline."""
    return TextPair(tokens_to_text(instance.render_tokens()), instance.answer)


def build_pairs(instances: Iterable[BindingInstance]) -> list[TextPair]:
    """Serialise a batch of instances."""
    return [instance_to_pair(inst) for inst in instances]


def split(
    items: Sequence, frac: float = 0.2, seed: int = 0
) -> tuple[list, list]:
    """Deterministic train/validation split."""
    rng = random.Random(seed)
    indices = list(range(len(items)))
    rng.shuffle(indices)
    n_val = int(round(len(items) * frac))
    val_idx = set(indices[:n_val])
    train = [items[i] for i in range(len(items)) if i not in val_idx]
    val = [items[i] for i in range(len(items)) if i in val_idx]
    return train, val


def to_prompt(instance: BindingInstance) -> str:
    """Render a binding instance as a prompt body for the semantic compiler."""
    return instance.render_text()
