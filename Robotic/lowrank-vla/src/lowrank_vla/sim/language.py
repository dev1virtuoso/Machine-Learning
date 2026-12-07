"""Language instructions: a tiny closed vocabulary with compositionality.

Each episode contains two objects (one target, one distractor) that differ in
``(color, shape)``.  The instruction names the target by its attributes, so the
model must ground both the language token and the image region -- a minimal but
genuine vision-language-action loop rather than an image-only policy.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Vocab", "make_instruction", "VOCAB"]

TEMPLATES = (
    "reach the {color} {shape}",
    "pick up the {color} {shape}",
    "grasp the {color} {shape}",
    "move to the {color} {shape}",
)

_COLORS = ("red", "blue")
_SHAPES = ("cube", "cylinder")


class Vocab:
    """Whitespace tokeniser with a fixed vocabulary."""

    def __init__(self) -> None:
        words = ["<pad>", "<eos>"]
        for t in TEMPLATES:
            for w in t.split():
                if w not in ("{color}", "{shape}") and w not in words:
                    words.append(w)
        for w in _COLORS + _SHAPES:
            words.append(w)
        self.itos = words
        self.stoi = {w: i for i, w in enumerate(words)}
        self.pad_id = self.stoi["<pad>"]
        self.eos_id = self.stoi["<eos>"]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int = 8) -> tuple[np.ndarray, np.ndarray]:
        ids = [self.stoi[w] for w in text.split() if w in self.stoi][: max_len - 1]
        ids.append(self.eos_id)
        mask = np.zeros(max_len, dtype=bool)
        mask[: len(ids)] = True
        ids = ids + [self.pad_id] * (max_len - len(ids))
        return np.asarray(ids, dtype=np.int64), mask


VOCAB = Vocab()


def make_instruction(
    target_color: str, target_shape: str, rng: np.random.Generator
) -> str:
    t = TEMPLATES[int(rng.integers(len(TEMPLATES)))]
    return t.format(color=target_color, shape=target_shape)
