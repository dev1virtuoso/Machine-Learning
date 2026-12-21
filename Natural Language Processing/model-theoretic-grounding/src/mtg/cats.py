"""Categorial categories.

A category is a binary tree of slashes built from a small set of atomic
categories.  Each category carries the semantic type of expressions of that
category, so that *syntax and semantics cannot drift apart*: the type of a
category is computed from its structure, and every lexical entry is checked
against it when the lexicon is loaded.

Notation follows the categorial-grammar tradition:

``X/Y``
    An expression that needs a ``Y`` **to its right** and then behaves as ``X``.
``X\\Y``
    An expression that needs a ``Y`` **to its left** and then behaves as ``X``.

The semantic type of a slash category is the function type from the argument's
type to the result's type:

``sem(X/Y) = sem(X\\Y) = sem(Y) -> sem(X)``

Atomic categories (``s``, ``np``, ``n``) are the leaves.  Aliases such as
``q`` (generalised quantifier), ``vp`` and ``tv`` are expanded when a category
string is parsed; ``q`` for instance expands to ``s/(s\\np)`` whose semantic
type is ``(e -> t) -> t``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .types import E, Fun, T, Type


class CatError(ValueError):
    """Raised for malformed or ill-formed categories."""


@dataclass(frozen=True)
class Cat:
    """A categorial category with its semantic type.

    Exactly one of ``name`` (atomic) or ``(res, slash, arg)`` (complex) is set.
    """

    name: Optional[str] = None
    sem: Type = T
    res: Optional["Cat"] = None
    arg: Optional["Cat"] = None
    slash: Optional[str] = None

    # -- constructors ------------------------------------------------------
    @classmethod
    def atom(cls, name: str, sem: Type) -> "Cat":
        return cls(name=name, sem=sem)

    @classmethod
    def slash_cat(cls, res: "Cat", slash: str, arg: "Cat") -> "Cat":
        if slash not in ("/", "\\"):
            raise CatError(f"invalid slash {slash!r}")
        return cls(sem=Fun(arg.sem, res.sem), res=res, arg=arg, slash=slash)

    # -- queries -----------------------------------------------------------
    @property
    def is_atom(self) -> bool:
        return self.name is not None

    @property
    def is_forward(self) -> bool:
        return self.slash == "/"

    @property
    def is_backward(self) -> bool:
        return self.slash == "\\"

    def children(self) -> Tuple["Cat", ...]:
        return () if self.is_atom else (self.res, self.arg)  # type: ignore[return-value]

    def leaves(self) -> List[str]:
        if self.is_atom:
            return [self.name]  # type: ignore[list-item]
        return self.res.leaves() + self.arg.leaves()  # type: ignore[union-attr]

    def depth(self) -> int:
        if self.is_atom:
            return 0
        return 1 + max(self.res.depth(), self.arg.depth())  # type: ignore[union-attr]

    def __str__(self) -> str:
        if self.is_atom:
            return self.name  # type: ignore[return-value]
        res = str(self.res) if self.res.is_atom else f"({self.res})"  # type: ignore[union-attr]
        arg = str(self.arg) if self.arg.is_atom else f"({self.arg})"  # type: ignore[union-attr]
        return f"{res}{self.slash}{arg}"


#: Atomic categories used by the grammar and their semantic types.
DEFAULT_ATOMS: Dict[str, Type] = {
    "s": T,          # sentence / proposition
    "np": E,         # entity-denoting noun phrase
    "n": Fun(E, T),  # common noun: a predicate
}

#: Category aliases expanded by :func:`parse_cat`.
DEFAULT_ALIASES: Dict[str, str] = {
    "q": "s/(s\\np)",             # generalised quantifier, sem (e>t)>t
    "vp": "s\\np",                # verb phrase, sem e>t
    "tv": "(s\\np)/np",           # transitive verb, sem e>e>t
    "adj": "n/n",                 # attributive adjective
    "pp": "(s\\np)\\(s\\np)",      # prepositional phrase, sem (e>t)>(e>t)
}


def _tokenize_cat(source: str) -> List[str]:
    tokens: List[str] = []
    i = 0
    while i < len(source):
        ch = source[i]
        if ch.isspace():
            i += 1
        elif ch in "()\\/":
            tokens.append(ch)
            i += 1
        elif ch.isalnum() or ch == "_":
            j = i
            while j < len(source) and (source[j].isalnum() or source[j] == "_"):
                j += 1
            tokens.append(source[i:j])
            i = j
        else:
            raise CatError(f"unexpected character {ch!r} in category {source!r}")
    return tokens


class _CatParser:
    def __init__(self, tokens: Sequence[str], source: str, resolve) -> None:
        self.tokens = list(tokens)
        self.pos = 0
        self.source = source
        self.resolve = resolve

    def peek(self) -> Optional[str]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: Optional[str] = None) -> str:
        tok = self.peek()
        if tok is None:
            raise CatError(f"unexpected end of category {self.source!r}")
        if expected is not None and tok != expected:
            raise CatError(f"expected {expected!r}, got {tok!r} in {self.source!r}")
        self.pos += 1
        return tok

    def parse(self) -> Cat:
        cat = self.parse_chain()
        if self.peek() is not None:
            raise CatError(f"trailing input {self.peek()!r} in category {self.source!r}")
        return cat

    def parse_chain(self) -> Cat:
        left = self.parse_unit()
        while self.peek() in ("/", "\\"):
            slash = self.take()
            right = self.parse_unit()
            left = Cat.slash_cat(left, slash, right)
        return left

    def parse_unit(self) -> Cat:
        tok = self.peek()
        if tok is None:
            raise CatError(f"unexpected end of category {self.source!r}")
        if tok == "(":
            self.take("(")
            inner = self.parse_chain()
            self.take(")")
            return inner
        name = self.take()
        return self.resolve(name)


def parse_cat(
    source: str,
    atoms: Optional[Mapping[str, Type]] = None,
    aliases: Optional[Mapping[str, str]] = None,
) -> Cat:
    """Parse a category string such as ``(s\\\\np)/np`` or ``q/n``.

    ``atoms`` declares the semantic type of each atomic category; ``aliases``
    maps shorthand names to full category strings.  Aliases may refer to other
    aliases, but cycles are reported as :class:`CatError`.
    """
    atom_table = dict(DEFAULT_ATOMS)
    if atoms:
        atom_table.update(atoms)
    alias_table = dict(DEFAULT_ALIASES)
    if aliases:
        alias_table.update(aliases)
    cache: Dict[str, Cat] = {}
    resolving: List[str] = []

    def resolve(name: str) -> Cat:
        if name in atom_table:
            return Cat.atom(name, atom_table[name])
        if name in cache:
            return cache[name]
        if name not in alias_table:
            raise CatError(
                f"unknown category {name!r} (known atoms: {sorted(atom_table)})"
            )
        if name in resolving:
            raise CatError(f"cyclic category alias: {' -> '.join(resolving + [name])}")
        resolving.append(name)
        try:
            cat = parse_cat(alias_table[name], atom_table, alias_table)
        finally:
            resolving.pop()
        cache[name] = cat
        return cat

    parser = _CatParser(_tokenize_cat(source), source, resolve)
    return parser.parse()


# ---------------------------------------------------------------------------
# Convenience constants (used by combinators and tests)
# ---------------------------------------------------------------------------

S_CAT = Cat.atom("s", T)
NP_CAT = Cat.atom("np", E)
N_CAT = Cat.atom("n", Fun(E, T))
VP_CAT = parse_cat("vp")
TV_CAT = parse_cat("tv")
Q_CAT = parse_cat("q")
