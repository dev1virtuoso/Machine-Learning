"""The Braided Gauge Register: exact state evolution on a finite group.

State
-----
``(word, reservoir)`` where ``word`` is a tuple of group elements (one per site)
and ``reservoir`` is an ancilla charge.  The **total charge**

    P = word[0] * word[1] * ... * word[n-1] * reservoir

is the conserved quantity of the model (a discrete Gauss law).

Physical operations (``BRAID``, ``MOVE``) preserve ``P`` *exactly* — they are
braid-group words acting on the charge word.  Bookkeeping operations
(``SET``/``ALIAS``/``RESET``) are the "measure and re-pump" primitives used to
materialise a binding; they modify ``P`` and compensate the reservoir by an exact
closed-form ledger update, so the register always remains a valid closed system.

Why the ledger formula is exact
-------------------------------
Write ``L``/``M`` for the products strictly left/right of the target site.
Before: ``P = L * old * M * R``.  After setting the site to ``g`` we need
``L * g * M * R' = L * old * M * R``, hence ``R' = M^-1 * g^-1 * old * M * R``.
Non-commutativity is handled by keeping the order; no approximation is involved.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass

from ..errors import ConservationError, ElementError, ExecutionError
from ..groups.core import Element, FiniteGroup

__all__ = ["GaugeState", "GaugeRegister"]


def braid_pair(group: FiniteGroup, a: Element, b: Element) -> tuple[Element, Element]:
    """The elementary braid on two charges: ``(a, b) -> (b, b^-1 a b)``.

    This is the set-theoretic (Yang–Baxter) solution underlying the whole model.
    Exposed as a pure function so it can be tested and re-used independently of
    the mutable register.
    """
    conj = group.mul(group.inv(b), group.mul(a, b))
    return b, conj


@dataclass(frozen=True)
class GaugeState:
    """An immutable snapshot of a gauge register."""

    word: tuple[Element, ...]
    reservoir: Element

    def total(self, group: FiniteGroup) -> Element:
        """The total charge ``prod(word) * reservoir``."""
        return group.mul(group.product(self.word), self.reservoir)

    def copy_with(
        self,
        word: tuple[Element, ...] | None = None,
        reservoir: Element | None = None,
    ) -> GaugeState:
        """Return a modified copy."""
        return GaugeState(
            word=self.word if word is None else tuple(word),
            reservoir=self.reservoir if reservoir is None else tuple(reservoir),
        )

    def to_json(self, group: FiniteGroup) -> dict:
        """JSON-compatible snapshot (elements encoded as index lists)."""
        return {
            "word": [list(group.to_json(e)) for e in self.word],
            "reservoir": list(group.to_json(self.reservoir)),
        }

    @classmethod
    def from_json(cls, obj: dict, group: FiniteGroup) -> GaugeState:
        """Decode a snapshot."""
        return cls(
            word=tuple(group.from_json(e) for e in obj["word"]),
            reservoir=group.from_json(obj["reservoir"]),
        )


class GaugeRegister:
    """Mutable, exact executor state for one program."""

    __slots__ = ("group", "n_sites", "_word", "_reservoir")

    def __init__(self, group: FiniteGroup, word: tuple[Element, ...], reservoir: Element):
        if not word:
            raise ExecutionError("a register needs at least one site")
        self.group = group
        self.n_sites = len(word)
        self._word = tuple(word)
        self._reservoir = tuple(reservoir)
        self._assert_member()

    # ------------------------------------------------------------------ constructors
    @classmethod
    def initial(
        cls,
        group: FiniteGroup,
        n_sites: int,
        charges: tuple[Element, ...] | None = None,
        reservoir: Element | None = None,
    ) -> GaugeRegister:
        """Build a register; default is the all-vacuum state."""
        if n_sites < 1:
            raise ExecutionError("n_sites must be >= 1")
        if charges is None:
            word = tuple(group.identity for _ in range(n_sites))
        else:
            if len(charges) != n_sites:
                raise ExecutionError(
                    f"expected {n_sites} initial charges, got {len(charges)}"
                )
            word = tuple(tuple(c) for c in charges)
        return cls(group, word, group.identity if reservoir is None else reservoir)

    @classmethod
    def from_snapshot(cls, group: FiniteGroup, state: GaugeState) -> GaugeRegister:
        """Restore a register from a snapshot."""
        return cls(group, state.word, state.reservoir)

    # ------------------------------------------------------------------ inspection
    def snapshot(self) -> GaugeState:
        """Immutable copy of the current state."""
        return GaugeState(self._word, self._reservoir)

    @property
    def word(self) -> tuple[Element, ...]:
        """Current site charges."""
        return self._word

    @property
    def reservoir(self) -> Element:
        """Current reservoir charge."""
        return self._reservoir

    @property
    def total(self) -> Element:
        """Current total charge."""
        return self.group.mul(self.group.product(self._word), self._reservoir)

    def _assert_member(self) -> None:
        for e in self._word:
            if tuple(e) not in self.group:
                raise ElementError(f"{e!r} is not an element of {self.group.name}")
        if tuple(self._reservoir) not in self.group:
            raise ElementError(f"reservoir {self._reservoir!r} is not a group element")

    # ------------------------------------------------------------------ physical ops
    def braid(self, i: int) -> None:
        """Apply ``sigma_i``; exactly preserves the total charge."""
        if not (0 <= i < self.n_sites - 1):
            raise ExecutionError(f"braid index {i} out of range for n={self.n_sites}")
        a, b = self._word[i], self._word[i + 1]
        new_b, conj = braid_pair(self.group, a, b)
        new = list(self._word)
        new[i] = new_b
        new[i + 1] = conj
        self._word = tuple(new)

    def braid_inverse(self, i: int) -> None:
        """Apply ``sigma_i^-1``; exactly preserves the total charge."""
        if not (0 <= i < self.n_sites - 1):
            raise ExecutionError(f"braid index {i} out of range for n={self.n_sites}")
        b, c = self._word[i], self._word[i + 1]
        # inverse of (a,b) -> (b, b^-1 a b): given (b, c) recover a = b c b^-1
        a = self.group.mul(b, self.group.mul(c, self.group.inv(b)))
        new = list(self._word)
        new[i] = a
        new[i + 1] = b
        self._word = tuple(new)

    def move(self, dst: int, src: int) -> None:
        """Apply the adjacent-braid transport word ``MOVE(dst, src)``."""
        if dst == src:
            return
        if dst < src:
            for k in range(src - 1, dst - 1, -1):
                self.braid(k)
        else:
            for k in range(src, dst):
                self.braid(k)

    def move_inverse(self, dst: int, src: int) -> None:
        """Inverse of :meth:`move`."""
        if dst == src:
            return
        if dst < src:
            for k in range(dst, src):
                self.braid_inverse(k)
        else:
            for k in range(dst - 1, src - 1, -1):
                self.braid_inverse(k)

    # ------------------------------------------------------------------ bookkeeping ops
    def set_site(self, i: int, g: Element) -> Element:
        """Materialise a binding at site ``i``; returns the previous charge."""
        if not (0 <= i < self.n_sites):
            raise ExecutionError(f"site {i} out of range for n={self.n_sites}")
        old = self._word[i]
        suffix = self.group.product(self._word[i + 1 :])
        # R' = M^-1 * g^-1 * old * M * R
        new_r = self.group.mul(
            self.group.inv(suffix),
            self.group.mul(
                self.group.inv(g),
                self.group.mul(old, self.group.mul(suffix, self._reservoir)),
            ),
        )
        new = list(self._word)
        new[i] = tuple(g)
        self._word = tuple(new)
        self._reservoir = new_r
        return old

    def alias(self, dst: int, src: int) -> Element:
        """Semantic copy ``dst <- src``; returns the previous charge at ``dst``."""
        if not (0 <= src < self.n_sites):
            raise ExecutionError(f"source site {src} out of range")
        value = self._word[src]
        return self.set_site(dst, value)

    def reset(self, i: int) -> Element:
        """Set site ``i`` back to the identity."""
        return self.set_site(i, self.group.identity)

    # ------------------------------------------------------------------ proofs
    def conservation_violation(self) -> Element | None:
        """Return the total charge if it is not the identity, else ``None``."""
        total = self.total
        return None if total == self.group.identity else total

    def check_conservation(self) -> None:
        """Raise :class:`ConservationError` if the total charge is not the identity."""
        total = self.total
        if total != self.group.identity:
            raise ConservationError(
                f"total charge {total!r} is not the identity in {self.group.name}"
            )

    def random_physical_word(self, length: int, rng: random.Random | None = None) -> None:
        """Apply ``length`` random physical operations (used by demos and stress tests)."""
        r = rng or random
        for _ in range(length):
            self.braid(r.randrange(self.n_sites - 1))

    def __iter__(self) -> Iterator[Element]:
        return iter(self._word)

    def __len__(self) -> int:
        return self.n_sites

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"GaugeRegister({self.group.name}, {self._word}, R={self._reservoir})"
