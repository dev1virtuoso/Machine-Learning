"""The ``protected`` task family: gauge-invariant readout under braiding.

A protected instance is a random word of braid generators acting on a random
initial charge configuration.  The task answer is the **gauge-invariant** multiset
of conjugacy classes of the final charge word — a quantity that is provably
unchanged by any braid-group word (each generator conjugates one charge and
permutes the other, so conjugacy classes are preserved as a multiset).

This is the discrete analogue of a topological readout: the *local* state changes
under braiding, but the invariant does not.  The benchmark uses this family to
measure the invariance directly (a perturbation experiment that any continuous
model fails), while ``binding`` measures length extrapolation.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..errors import TaskError
from ..groups.core import Element, FiniteGroup
from ..groups.families import get_group


def class_multiset(word: tuple[Element, ...], group: FiniteGroup) -> tuple[tuple[int, int], ...]:
    """Canonical integer encoding of the multiset of conjugacy classes."""
    classes = group.conjugacy_classes()
    class_of: dict[Element, int] = {}
    for idx, cls in enumerate(classes):
        for e in cls:
            class_of[e] = idx
    counts = Counter(class_of[e] for e in word)
    return tuple(sorted(counts.items()))


def invariant_label(word: tuple[Element, ...], group: FiniteGroup) -> str:
    """Stable string form of the invariant (the task's answer token)."""
    return "|".join(f"c{c}x{n}" for c, n in class_multiset(word, group))


def token_charge(word: tuple[Element, ...], group: FiniteGroup) -> Element:
    """The total (ordered-product) charge — a second, finer invariant."""
    return group.product(word)


@dataclass(frozen=True)
class ProtectedInstance:
    """A braiding sequence plus the invariant it must preserve."""

    group_name: str
    n_sites: int
    initial_charges: tuple[int, ...]
    tokens: tuple[int, ...]
    answer: str
    seed: int = 0
    task: str = "protected"
    metadata: dict[str, Any] = field(default_factory=dict)

    def with_tokens(self, tokens: tuple[int, ...]) -> ProtectedInstance:
        """Return a copy with a longer braid word and recomputed answer."""
        return ProtectedInstance(
            group_name=self.group_name,
            n_sites=self.n_sites,
            initial_charges=self.initial_charges,
            tokens=tuple(int(t) for t in tokens),
            answer=reference_solve_tokens(self.group_name, self.initial_charges, tokens),
            seed=self.seed,
            metadata=dict(self.metadata),
        )

    def render_tokens(self) -> tuple[str, ...]:
        """Formal token stream (``B<i>`` = braid generator ``sigma_i``)."""
        return tuple(f"B{i}" for i in self.tokens)

    def to_json(self) -> dict[str, Any]:
        """JSON-compatible form."""
        return {
            "task": self.task,
            "group": self.group_name,
            "n_sites": self.n_sites,
            "initial_charges": list(self.initial_charges),
            "tokens": list(self.tokens),
            "answer": self.answer,
            "seed": self.seed,
            "metadata": self.metadata,
        }

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> ProtectedInstance:
        """Decode and recompute the answer."""
        tokens = tuple(int(t) for t in obj["tokens"])
        charges = tuple(int(c) for c in obj["initial_charges"])
        return cls(
            group_name=str(obj["group"]),
            n_sites=int(obj["n_sites"]),
            initial_charges=charges,
            tokens=tokens,
            answer=reference_solve_tokens(str(obj["group"]), charges, tokens),
            seed=int(obj.get("seed", 0)),
            metadata=dict(obj.get("metadata") or {}),
        )


# --------------------------------------------------------------------------- semantics
def reference_solve_tokens(
    group_name: str,
    initial_charges: tuple[int, ...],
    tokens: tuple[int, ...],
) -> str:
    """Direct, register-free simulation of a braid word (the reference semantics)."""
    group = get_group(group_name)
    word = [group.element_at(i) for i in initial_charges]
    for t in tokens:
        if not (0 <= t < len(word) - 1):
            raise TaskError(f"braid generator {t} out of range for n_sites={len(word)}")
        a, b = word[t], word[t + 1]
        word[t] = b
        word[t + 1] = group.mul(group.inv(b), group.mul(a, b))
    return invariant_label(tuple(word), group)


def reference_solve(instance: ProtectedInstance) -> str:
    """Ground-truth invariant for a protected instance."""
    return reference_solve_tokens(instance.group_name, instance.initial_charges, instance.tokens)


def final_word(instance: ProtectedInstance) -> tuple[Element, ...]:
    """The exact final charge word (for perturbation analysis / diagnostics)."""
    group = get_group(instance.group_name)
    word = [group.element_at(i) for i in instance.initial_charges]
    for t in instance.tokens:
        a, b = word[t], word[t + 1]
        word[t] = b
        word[t + 1] = group.mul(group.inv(b), group.mul(a, b))
    return tuple(word)


class ProtectedGenerator:
    """Generate random braid words on a random charge configuration."""

    def __init__(
        self,
        group_name: str = "S3",
        n_sites: int = 6,
        length: int = 8,
        seed: int = 0,
    ) -> None:
        if n_sites < 2:
            raise TaskError("n_sites must be >= 2 for braiding")
        self.group_name = group_name
        self.group = get_group(group_name)
        self.n_sites = n_sites
        self.length = length
        self.seed = seed

    def _rng(self, salt: int = 0) -> random.Random:
        return random.Random((self.seed * 1_000_003) ^ (salt * 7919) ^ 0xB4A1D)

    def sample(self, salt: int = 0) -> ProtectedInstance:
        """Draw one instance."""
        rng = self._rng(salt)
        charges = tuple(
            self.group.index_of(self.group.random_element(rng)) for _ in range(self.n_sites)
        )
        tokens = tuple(rng.randrange(self.n_sites - 1) for _ in range(self.length))
        answer = reference_solve_tokens(self.group_name, charges, tokens)
        return ProtectedInstance(
            group_name=self.group_name,
            n_sites=self.n_sites,
            initial_charges=charges,
            tokens=tokens,
            answer=answer,
            seed=self.seed + salt,
            metadata={"generator": "ProtectedGenerator", "salt": salt},
        )

    def sample_many(self, k: int) -> list[ProtectedInstance]:
        """Draw ``k`` instances."""
        return [self.sample(salt=i) for i in range(k)]
