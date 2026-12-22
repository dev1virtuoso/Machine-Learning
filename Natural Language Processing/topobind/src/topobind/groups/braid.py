"""Exact braid-group actions on finite-gauge charge words.

The braid group ``B_n`` acts on ``G^n`` (the *word* of charges on ``n`` strands) by the
Aharonov--Bohm transport

    BRAID(i):  (..., a, b, ...)  ->  (..., b, b^-1 a b, ...)

with ``i`` the *zero-based* position of the crossed pair.  The action is an exact
bijection on the finite set ``G^n``; it preserves the ordered product
``w[0] w[1] ... w[n-1]`` and satisfies the braid relations
``sigma_i sigma_j = sigma_j sigma_i`` for ``|i - j| > 1`` and
``sigma_i sigma_{i+1} sigma_i = sigma_{i+1} sigma_i sigma_{i+1}``.

Conventions
-----------
* A *charge word* / *state* is a sequence of ``n`` group elements (``G^n``).
* A *generator word* is a sequence of integers encoding braid generators.  Positive
  integers are **one-based** generator indices: ``g`` with ``1 <= g <= n - 1`` means
  ``sigma_g`` acting on the pair ``(g - 1, g)``.  Negative integers denote inverse
  generators: ``-g`` means ``sigma_g^-1``.  :meth:`BraidAction.word` applies a generator
  word to the all-identity state; :meth:`BraidAction.apply_generators` applies one to an
  arbitrary state.
* Ranges are validated: crossing index ``i`` must satisfy ``0 <= i < n - 1``.

The finite state space allows the action to be materialised as a real permutation
matrix on ``C[G^n]`` via :meth:`BraidAction.unitary_permutation_matrix`; this is an
exact (hence unitary) representation of ``B_n`` for small ``n`` and ``|G|``.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..errors import GroupError
from .core import Element, FiniteGroup

__all__ = ["BraidAction"]

#: Maximum number of basis states ``|G|^n`` for which a dense permutation matrix is built.
_MAX_MATRIX_STATES = 2048


class BraidAction:
    """The exact braid-group action on ``G^n``.

    Parameters
    ----------
    group:
        The finite group whose charges are braided.
    n:
        Number of strands (``n >= 2``).
    """

    def __init__(self, group: FiniteGroup, n: int) -> None:
        if not isinstance(group, FiniteGroup):
            raise GroupError(f"expected a FiniteGroup, got {type(group).__name__}")
        if not isinstance(n, (int, np.integer)) or int(n) < 2:
            raise GroupError("BraidAction requires at least two strands (n >= 2)")
        self.group: FiniteGroup = group
        self.n: int = int(n)

    # ------------------------------------------------------------------ helpers
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"BraidAction({self.group.name!r}, n={self.n})"

    def _as_state(self, word: Sequence[Element]) -> tuple[Element, ...]:
        """Validate and normalise a charge word to a tuple of group elements."""
        if len(word) != self.n:
            raise GroupError(
                f"charge word has length {len(word)} but the braid action expects {self.n}"
            )
        state: list[Element] = []
        for element in word:
            state.append(self.group.element_at(self.group.index_of(element)))
        return tuple(state)

    def _validate_generator(self, generator: int) -> int:
        """Validate a signed one-based generator index and return it as an ``int``."""
        value = int(generator)
        if value == 0 or abs(value) > self.n - 1:
            raise GroupError(
                f"generator index {value} is outside the allowed range "
                f"±1..±{self.n - 1} for n={self.n}"
            )
        return value

    # ------------------------------------------------------------------ braid moves
    def apply(self, word: Sequence[Element], i: int) -> tuple[Element, ...]:
        """Apply ``sigma_i`` to the charge word ``word`` (zero-based pair index ``i``)."""
        state = self._as_state(word)
        if not 0 <= i < self.n - 1:
            raise GroupError(f"crossing index {i} out of range for n={self.n}")
        left = state[i]
        right = state[i + 1]
        braided = self.group.conjugate(self.group.inv(right), left)
        result = list(state)
        result[i] = right
        result[i + 1] = braided
        return tuple(result)

    def apply_inverse(self, word: Sequence[Element], i: int) -> tuple[Element, ...]:
        """Apply ``sigma_i^-1`` to the charge word ``word`` (inverse of :meth:`apply`)."""
        state = self._as_state(word)
        if not 0 <= i < self.n - 1:
            raise GroupError(f"crossing index {i} out of range for n={self.n}")
        left = state[i]
        right = state[i + 1]
        restored = self.group.conjugate(left, right)
        result = list(state)
        result[i] = restored
        result[i + 1] = left
        return tuple(result)

    # ------------------------------------------------------------------ words
    def apply_generators(
        self, word: Sequence[Element], generators: Sequence[int]
    ) -> tuple[Element, ...]:
        """Apply a signed generator word to the charge word ``word``.

        Positive entries are one-based generator indices ``1..n-1``; negative entries are
        the corresponding inverse generators.
        """
        current = self._as_state(word)
        for generator in generators:
            value = self._validate_generator(generator)
            if value > 0:
                current = self.apply(current, value - 1)
            else:
                current = self.apply_inverse(current, -value - 1)
        return current

    def word(self, generators: Sequence[int]) -> tuple[Element, ...]:
        """Apply a signed generator word to the all-identity state ``(e, ..., e)``."""
        identity_state = tuple(self.group.identity for _ in range(self.n))
        return self.apply_generators(identity_state, generators)

    def inverse_word(self, generators: Sequence[int]) -> tuple[int, ...]:
        """The signed generator word that undoes ``generators``.

        With the convention that a generator sequence is applied left-to-right, the
        inverse sequence is the reversed sequence with every index negated:
        ``inverse_word([g_1, ..., g_k]) = [-g_k, ..., -g_1]``.  Applying the returned
        word to the state produced by the original word recovers the original state.
        """
        validated = tuple(self._validate_generator(generator) for generator in generators)
        return tuple(-generator for generator in reversed(validated))

    # ------------------------------------------------------------------ relations
    def satisfies_braid_relations(
        self, samples: int = 256, rng: random.Random | None = None
    ) -> bool:
        """Randomly check the two braid relations in the representation on ``G^n``.

        Requires ``n >= 3`` (with fewer strands the relations are vacuous).  For random
        states and random crossing indices the commutativity relation
        ``sigma_i sigma_j = sigma_j sigma_i`` (``|i - j| > 1``) and the Yang--Baxter
        relation ``sigma_i sigma_{i+1} sigma_i = sigma_{i+1} sigma_i sigma_{i+1}`` are
        checked exactly.  When ``rng`` is ``None`` the check is deterministic.
        """
        if self.n < 3:
            raise GroupError("braid relations require n >= 3")
        generator = rng if rng is not None else random.Random(0)
        for _ in range(int(samples)):
            state = self.random_state(generator)
            i = generator.randrange(self.n - 1)
            j = generator.randrange(self.n - 1)
            if i == j:
                continue
            if abs(i - j) > 1:
                left = self.apply(self.apply(state, i), j)
                right = self.apply(self.apply(state, j), i)
                if left != right:
                    return False
            else:
                left = self.apply(self.apply(self.apply(state, i), j), i)
                right = self.apply(self.apply(self.apply(state, j), i), j)
                if left != right:
                    return False
        return True

    # ------------------------------------------------------------------ sampling
    def random_word(self, length: int, rng: random.Random | None = None) -> list[int]:
        """A uniformly random generator word of ``length`` one-based generator indices."""
        if int(length) < 0:
            raise GroupError("generator word length must be non-negative")
        generator = rng if rng is not None else random.Random(0)
        return [generator.randrange(1, self.n) for _ in range(int(length))]

    def random_state(self, rng: random.Random | None = None) -> tuple[Element, ...]:
        """A uniformly random charge word in ``G^n``."""
        generator = rng if rng is not None else random.Random(0)
        return tuple(self.group.random_element(generator) for _ in range(self.n))

    # ------------------------------------------------------------------ invariants
    def total_charge(self, word: Sequence[Element]) -> Element:
        """The ordered product ``w[0] * w[1] * ... * w[n-1]`` (conserved by braiding)."""
        return self.group.product(self._as_state(word))

    def permutation_part(self, word: Sequence[int]) -> tuple[int, ...]:
        """The underlying position permutation of a generator word.

        The returned tuple ``p`` satisfies ``p[i] =`` the position where the charge that
        started at site ``i`` ends up, i.e. after applying the word the output site
        ``p[i]`` carries a conjugate of the initial charge ``w[i]``.  It is independent
        of the group and of the charges: every ``sigma_i`` acts as the adjacent
        transposition of sites ``i`` and ``i+1``.
        """
        positions = list(range(self.n))
        for generator in word:
            value = self._validate_generator(generator)
            i = abs(value) - 1
            for strand in range(self.n):
                if positions[strand] == i:
                    positions[strand] = i + 1
                elif positions[strand] == i + 1:
                    positions[strand] = i
        return tuple(positions)

    # ------------------------------------------------------------------ matrices
    def unitary_permutation_matrix(self, word: Sequence[int]) -> NDArray[np.float64]:
        """Dense permutation matrix of a generator word on the basis ``G^n``.

        The basis states are ``itertools.product(group.elements, repeat=n)`` in the
        natural order, with ``matrix[out, in] = 1`` whenever the word maps the ``in``-th
        basis state to the ``out``-th one.  The action is a bijection, so the result is
        a real permutation matrix and hence unitary.

        Raises
        ------
        GroupError:
            If ``|G|^n`` exceeds the small dense-matrix budget
            (:data:`_MAX_MATRIX_STATES`).
        """
        state_count = len(self.group) ** self.n
        if state_count > _MAX_MATRIX_STATES:
            raise GroupError(
                f"refusing to build a {state_count}x{state_count} permutation matrix; "
                f"the dense budget is {_MAX_MATRIX_STATES} basis states"
            )
        states = list(itertools.product(self.group.elements, repeat=self.n))
        index = {state: position for position, state in enumerate(states)}
        generators = [self._validate_generator(generator) for generator in word]
        matrix = np.zeros((state_count, state_count), dtype=np.float64)
        for position, state in enumerate(states):
            image = self.apply_generators(state, generators)
            matrix[index[image], position] += 1.0
        return matrix
