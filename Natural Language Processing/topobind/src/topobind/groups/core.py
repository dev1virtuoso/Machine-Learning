"""Finite-group algebra: exact multiplication, inverses, conjugacy, subgroups.

The whole TopoBind stack is built on :class:`FiniteGroup`, a concrete group given
by its Cayley table.  Group elements are canonical tuples of integers, which makes
them hashable, exactly comparable and trivially JSON-serialisable.

Design notes
------------
* Multiplication is a table lookup: O(1), exact, allocation-light.
* Proofs are *replayed*, not trusted: :meth:`FiniteGroup.verify` audits closure,
  identity, inverses and associativity.
* A subgroup is again a :class:`FiniteGroup` (used for centralisers in the
  quantum-double construction).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

from ..errors import ElementError, GroupError

Element = tuple[int, ...]


class FiniteGroup:
    """A finite group presented by its Cayley table.

    Parameters
    ----------
    name:
        Human-readable name, e.g. ``"S3"``.
    elements:
        The group elements as tuples of integers (canonical, hashable).
    table:
        ``table[i][j]`` is the index of ``elements[i] * elements[j]``.
    identity:
        Index of the identity element in ``elements``.
    metadata:
        Optional JSON-serialisable annotations (e.g. ``{"family": "symmetric"}``).
    """

    __slots__ = ("name", "_elements", "_index", "_table", "_inv", "identity_index", "metadata")

    def __init__(
        self,
        name: str,
        elements: Sequence[Sequence[int]],
        table: Sequence[Sequence[int]],
        identity: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        elems = tuple(tuple(int(x) for x in e) for e in elements)
        if not elems:
            raise GroupError("a group must have at least one element")
        if len(set(elems)) != len(elems):
            raise GroupError(f"{name}: duplicate group elements")
        n = len(elems)
        if not 0 <= identity < n:
            raise GroupError(f"{name}: identity index out of range")
        if len(table) != n or any(len(row) != n for row in table):
            raise GroupError(f"{name}: Cayley table must be {n}x{n}")
        idx: dict[Element, int] = {}
        for i, e in enumerate(elems):
            idx[e] = i
        for row in table:
            for j in row:
                if not 0 <= int(j) < n:
                    raise GroupError(f"{name}: Cayley table entry out of range")

        self.name = name
        self._elements = elems
        self._index = idx
        self._table = tuple(tuple(int(x) for x in row) for row in table)
        self.identity_index = int(identity)
        self.metadata = dict(metadata or {})

        inv = [0] * n
        for i in range(n):
            found = None
            for j in range(n):
                if self._table[i][j] == self.identity_index:
                    found = j
                    break
            if found is None:
                raise GroupError(f"{name}: element {elems[i]!r} has no inverse")
            inv[i] = found
        self._inv = tuple(inv)

        # Cheap sanity: closure and identity laws (associativity is audited on demand).
        e = self.identity_index
        for i in range(n):
            if self._table[e][i] != i or self._table[i][e] != i:
                raise GroupError(f"{name}: identity law violated")

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_mul(
        cls,
        name: str,
        elements: Sequence[Sequence[int]],
        mul: Callable[[Element, Element], Element],
        identity: Element | Sequence[int],
        metadata: dict[str, Any] | None = None,
    ) -> FiniteGroup:
        """Build a group from a multiplication function (enumerates the table)."""
        elems = tuple(tuple(int(x) for x in e) for e in elements)
        idx = {e: i for i, e in enumerate(elems)}
        if len(idx) != len(elems):
            raise GroupError(f"{name}: duplicate group elements")
        ident = tuple(int(x) for x in identity)
        if ident not in idx:
            raise GroupError(f"{name}: identity {ident!r} is not in the element list")
        n = len(elems)
        table = [[0] * n for _ in range(n)]
        for i, a in enumerate(elems):
            for j, b in enumerate(elems):
                c = tuple(int(x) for x in mul(a, b))
                k = idx.get(c)
                if k is None:
                    raise GroupError(f"{name}: {a!r} * {b!r} = {c!r} is not in the group")
                table[i][j] = k
        return cls(name, elems, table, idx[ident], metadata)

    # ------------------------------------------------------------------ accessors
    @property
    def elements(self) -> tuple[Element, ...]:
        """All group elements in canonical order."""
        return self._elements

    @property
    def identity(self) -> Element:
        """The neutral element."""
        return self._elements[self.identity_index]

    def __len__(self) -> int:
        return len(self._elements)

    def __iter__(self) -> Iterator[Element]:
        return iter(self._elements)

    def __contains__(self, item: object) -> bool:
        try:
            return tuple(item) in self._index  # type: ignore[arg-type]
        except TypeError:
            return False

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"FiniteGroup({self.name!r}, order={len(self)})"

    def index_of(self, a: Sequence[int]) -> int:
        """Index of ``a`` in :attr:`elements`; raises :class:`ElementError`."""
        key = tuple(int(x) for x in a)
        try:
            return self._index[key]
        except KeyError as exc:
            raise ElementError(f"{key!r} is not an element of {self.name}") from exc

    def element_at(self, i: int) -> Element:
        """Element with index ``i``."""
        return self._elements[i]

    # ------------------------------------------------------------------ algebra
    def mul(self, a: Sequence[int], b: Sequence[int]) -> Element:
        """Product ``a * b`` (table lookup, exact)."""
        return self._elements[self._table[self.index_of(a)][self.index_of(b)]]

    def inv(self, a: Sequence[int]) -> Element:
        """Inverse of ``a``."""
        return self._elements[self._inv[self.index_of(a)]]

    def power(self, a: Sequence[int], k: int) -> Element:
        """``a ** k`` for any integer ``k`` (negative exponents allowed)."""
        if k < 0:
            a = self.inv(a)
            k = -k
        result = self.identity
        base = tuple(int(x) for x in a)
        while k:
            if k & 1:
                result = self.mul(result, base)
            base = self.mul(base, base)
            k >>= 1
        return result

    def element_order(self, a: Sequence[int]) -> int:
        """Order of ``a`` (smallest ``k > 0`` with ``a**k == e``)."""
        e = self.identity
        x = tuple(int(v) for v in a)
        k = 1
        while k <= len(self):
            if x == e:
                return k
            x = self.mul(x, a)
            k += 1
        raise GroupError(f"{self.name}: order of {a!r} exceeds group order")  # pragma: no cover

    def conjugate(self, h: Sequence[int], g: Sequence[int]) -> Element:
        """``h * g * h**-1``."""
        return self.mul(self.mul(h, g), self.inv(h))

    def commutator(self, a: Sequence[int], b: Sequence[int]) -> Element:
        """``a b a**-1 b**-1``."""
        return self.mul(self.mul(a, b), self.mul(self.inv(a), self.inv(b)))

    def product(self, seq: Iterable[Sequence[int]]) -> Element:
        """Ordered product of a sequence of elements."""
        p = self.identity
        for x in seq:
            p = self.mul(p, x)
        return p

    def is_abelian(self) -> bool:
        """``True`` iff all elements commute."""
        els = self._elements
        for i, a in enumerate(els):
            for j in range(i + 1, len(els)):
                b = els[j]
                if self.mul(a, b) != self.mul(b, a):
                    return False
        return True

    def random_element(self, rng: random.Random | None = None) -> Element:
        """Uniformly random element."""
        r = rng or random
        return self._elements[r.randrange(len(self._elements))]

    # ------------------------------------------------------------------ conjugacy
    def conjugacy_class(self, a: Sequence[int]) -> frozenset[Element]:
        """The conjugacy class ``{h a h**-1 : h in G}``."""
        e = tuple(int(v) for v in a)
        return frozenset(self.conjugate(h, e) for h in self._elements)

    def conjugacy_classes(self) -> tuple[frozenset[Element], ...]:
        """All conjugacy classes, in a deterministic order."""
        seen: set[Element] = set()
        out: list[frozenset[Element]] = []
        for e in self._elements:
            if e in seen:
                continue
            cls = frozenset(self.conjugate(h, e) for h in self._elements)
            seen.update(cls)
            out.append(cls)
        out.sort(key=lambda c: (len(c), min(self._index[x] for x in c)))
        return tuple(out)

    def centralizer(self, a: Sequence[int]) -> frozenset[Element]:
        """``{h : h a == a h}`` — the centraliser of ``a``."""
        e = tuple(int(v) for v in a)
        return frozenset(h for h in self._elements if self.mul(h, e) == self.mul(e, h))

    def subgroup(self, elements: Iterable[Sequence[int]]) -> FiniteGroup:
        """The subgroup generated by the given subset (closed under multiplication)."""
        base = [tuple(int(v) for v in e) for e in elements]
        if not base:
            raise GroupError("cannot build a subgroup from an empty set")
        closure: set[Element] = set(base)
        frontier = list(base)
        while frontier:
            a = frontier.pop()
            for b in list(closure):
                for c in (self.mul(a, b), self.mul(b, a)):
                    if c not in closure:
                        closure.add(c)
                        frontier.append(c)
        ordered = [e for e in self._elements if e in closure]
        if len(ordered) != len(closure):
            raise GroupError("subgroup closure is not a subset of the parent group")
        sub_idx = {e: i for i, e in enumerate(ordered)}
        table = [[sub_idx[self.mul(a, b)] for b in ordered] for a in ordered]
        ident = tuple(int(v) for v in self.identity)
        return FiniteGroup(f"<{self.name}>", ordered, table, sub_idx[ident], {"parent": self.name})

    # ------------------------------------------------------------------ audit
    def verify(self) -> bool:
        """Audit closure, identity, inverses and associativity exhaustively."""
        n = len(self)
        e = self.identity
        for a in self._elements:
            if self.mul(a, e) != a or self.mul(e, a) != a:
                return False
            if self.mul(a, self.inv(a)) != e or self.mul(self.inv(a), a) != e:
                return False
        els = self._elements
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    left = self.mul(self.mul(els[i], els[j]), els[k])
                    right = self.mul(els[i], self.mul(els[j], els[k]))
                    if left != right:
                        return False
        return True

    # ------------------------------------------------------------------ serialisation
    def to_json(self, a: Sequence[int]) -> list[int]:
        """Encode an element as a JSON-compatible list."""
        self.index_of(a)  # validates membership
        return [int(x) for x in a]

    def from_json(self, obj: Sequence[int]) -> Element:
        """Decode and validate a JSON element."""
        key = tuple(int(x) for x in obj)
        self.index_of(key)
        return key

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable summary used by the CLI and HTTP server."""
        return {
            "name": self.name,
            "order": len(self),
            "abelian": self.is_abelian(),
            "n_conjugacy_classes": len(self.conjugacy_classes()),
            "identity": list(self.identity),
            "metadata": self.metadata,
        }
