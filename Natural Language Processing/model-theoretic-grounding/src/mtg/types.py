"""Simple type theory (STT): base types, function types, and type classes.

The type system is the implicational fragment of the simply typed lambda
calculus with three base types:

``e``
    Entities (the domain of individuals).
``s``
    Situations / possible worlds (kept explicit so that intensions can be
    added later without changing the term representation).
``t``
    Truth values.

Function types are written ``A -> B`` and associate to the right, so
``e -> e -> t`` means ``e -> (e -> t)``.

The module also defines a small set of *type classes* (:data:`TYPE_CLASSES`).
These are the labels predicted by the type probe: a coarse, closed vocabulary
of semantic types that covers the fragment used by the grammar.  Predicting a
class (rather than a full type) keeps the probe small and avoids the
combinatorial explosion of the full type universe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple


class Type:
    """Abstract base class for semantic types.

    Types are immutable and hashable values.  Two types are equal iff they
    have the same structure; use them freely as dictionary keys.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        return f"Type({self})"

    # -- convenience constructors -------------------------------------------
    def __rshift__(self, other: "Type") -> "Fun":
        return Fun(self, other)

    def __call__(self, *args: "Type") -> "Type":
        """Curried application: ``T(E)`` is ``E -> T``; ``T(E1, E2)`` is
        ``E1 -> E2 -> T``."""
        out: Type = self
        for arg in reversed(args):
            out = Fun(arg, out)
        return out


@dataclass(frozen=True, order=True)
class Atom(Type):
    """A base type such as ``e``, ``s`` or ``t``."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Fun(Type):
    """A function type ``arg -> res``."""

    arg: Type
    res: Type

    def __str__(self) -> str:
        left = f"({self.arg})" if isinstance(self.arg, Fun) else str(self.arg)
        return f"{left} -> {self.res}"


#: The entity domain.
E: Atom = Atom("e")
#: The situation domain (reserved for intensional extensions).
S: Atom = Atom("s")
#: The truth-value domain.
T: Atom = Atom("t")

#: Base types accepted by the theory, indexed by name.
BASE_TYPES: Dict[str, Atom] = {"e": E, "s": S, "t": T}


# ---------------------------------------------------------------------------
# Type classes used as probe labels
# ---------------------------------------------------------------------------

#: Closed label vocabulary for the type probe, in canonical order.
#:
#: * ``t``        -- a formula / truth value (``s``)
#: * ``e``        -- an entity (``np``)
#: * ``e>t``      -- a one-place predicate (``n``, ``vp``)
#: * ``(e>t)>t``  -- a generalised quantifier (``q``)
#: * ``e>e>t``    -- a two-place relation (``tv``)
#: * ``(e>t)>(e>t)`` -- a predicate modifier (adjective, VP adverb, relative clause)
#: * ``other``    -- anything outside the fragment (probe abstains)
TYPE_CLASSES: Tuple[str, ...] = (
    "t",
    "e",
    "e>t",
    "(e>t)>t",
    "e>e>t",
    "(e>t)>(e>t)",
    "other",
)

TYPE_CLASS_TO_INDEX: Dict[str, int] = {name: i for i, name in enumerate(TYPE_CLASSES)}
INDEX_TO_TYPE_CLASS: Dict[int, str] = {i: name for name, i in TYPE_CLASS_TO_INDEX.items()}


def type_class(t: Type) -> str:
    """Map a full type onto one of :data:`TYPE_CLASSES`.

    >>> str(type_class(T))
    't'
    >>> str(type_class(T(E)))
    'e>t'
    """
    table: Dict[Type, str] = {
        T: "t",
        E: "e",
        Fun(E, T): "e>t",
        Fun(Fun(E, T), T): "(e>t)>t",
        Fun(E, Fun(E, T)): "e>e>t",
        Fun(Fun(E, T), Fun(E, T)): "(e>t)>(e>t)",
    }
    if t in table:
        return table[t]
    # ``A -> B`` where B is a predicate and A an entity is written e>(e>t);
    # this is the same as e -> e -> t, already covered above.  Everything else
    # is outside the probed fragment.
    return "other"


def is_prop(t: Type) -> bool:
    """True iff ``t`` is the type of a truth value."""
    return t == T


def is_base(t: Type) -> bool:
    return isinstance(t, Atom)


def order(t: Type) -> int:
    """Type order (a standard measure of higher-order complexity).

    Order 0 is reserved for individuals; the type ``t`` has order 0 as well in
    our convention, ``e``/``s`` have order 1, and ``A -> B`` has order
    ``max(order(A) + 1, order(B))``.  Terms used by the grammar stay at order
    <= 3.
    """
    if isinstance(t, Atom):
        return 1 if t in (E, S) else 0
    return max(order(t.arg) + 1, order(t.res))


def arity(t: Type) -> int:
    """Number of leading arguments of a curried function type."""
    n = 0
    while isinstance(t, Fun):
        n += 1
        t = t.res
    return n


def strip_arrows(t: Type) -> Tuple[List[Type], Type]:
    """Split ``A1 -> ... -> An -> B`` into ``([A1, ..., An], B)``."""
    args: List[Type] = []
    while isinstance(t, Fun):
        args.append(t.arg)
        t = t.res
    return args, t


def arrow(args: Sequence[Type], result: Type) -> Type:
    """Curry a list of argument types onto a result type."""
    out = result
    for arg in reversed(list(args)):
        out = Fun(arg, out)
    return out


# ---------------------------------------------------------------------------
# Parsing and serialisation
# ---------------------------------------------------------------------------

_TYPE_ALIASES: Dict[str, Atom] = dict(BASE_TYPES)


def parse_type(source: str) -> Type:
    """Parse a type expression such as ``(e -> t) -> t``.

    Spaces are optional; ``->`` is the only connective.  Raises
    :class:`ValueError` on malformed input.
    """
    tokens = _tokenize_type(source)
    parser = _TypeParser(tokens)
    t = parser.parse_type()
    if parser.peek() is not None:
        raise ValueError(f"trailing input in type expression: {source!r}")
    return t


def _tokenize_type(source: str) -> List[str]:
    tokens: List[str] = []
    i = 0
    while i < len(source):
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if source.startswith("->", i):
            tokens.append("->")
            i += 2
            continue
        if ch in "()":
            tokens.append(ch)
            i += 1
            continue
        if ch.isalnum() or ch == "_":
            j = i
            while j < len(source) and (source[j].isalnum() or source[j] == "_"):
                j += 1
            tokens.append(source[i:j])
            i = j
            continue
        raise ValueError(f"unexpected character {ch!r} in type expression {source!r}")
    return tokens


class _TypeParser:
    def __init__(self, tokens: List[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("unexpected end of type expression")
        if expected is not None and tok != expected:
            raise ValueError(f"expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def parse_type(self) -> Type:
        left = self.parse_atom_or_paren()
        if self.peek() == "->":
            self.take("->")
            right = self.parse_type()
            return Fun(left, right)
        return left

    def parse_atom_or_paren(self) -> Type:
        tok = self.peek()
        if tok is None:
            raise ValueError("unexpected end of type expression")
        if tok == "(":
            self.take("(")
            inner = self.parse_type()
            self.take(")")
            return inner
        name = self.take()
        if name not in _TYPE_ALIASES:
            raise ValueError(f"unknown base type {name!r}")
        return _TYPE_ALIASES[name]


def type_to_json(t: Type) -> Any:
    """Serialise a type to a JSON-friendly nested structure."""
    if isinstance(t, Atom):
        return t.name
    return {"->": [type_to_json(t.arg), type_to_json(t.res)]}


def type_from_json(data: Any) -> Type:
    """Inverse of :func:`type_to_json`."""
    if isinstance(data, str):
        if data not in _TYPE_ALIASES:
            raise ValueError(f"unknown base type {data!r}")
        return _TYPE_ALIASES[data]
    if isinstance(data, dict) and "->" in data:
        arg, res = data["->"]
        return Fun(type_from_json(arg), type_from_json(res))
    raise ValueError(f"cannot parse type from {data!r}")
