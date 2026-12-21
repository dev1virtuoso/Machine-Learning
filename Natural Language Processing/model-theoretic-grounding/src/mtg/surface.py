"""Surface syntax for typed lambda terms.

Lexicon files are human readable YAML; writing terms as strings keeps them
reviewable and lets the loader type-check every lexical entry against its
category (see :meth:`mtg.lexicon.Lexicon.validate`).

Syntax (ASCII and the corresponding Unicode forms are both accepted)::

    \\x:e. run(x)                       λx:e. run(x)
    \\P:(e -> t). P(anna)               applicative, parenthesised args
    forall x:e. (man(x) -> run(x))      ∀x:e. (man(x) -> run(x))
    exists x:e. (cat(x) and sleeps(x))
    iota x:e. cat(x)                    ιx:e. cat(x)
    not run(anna)
    likes(anna, ben)                    multiple args = curried application

Precedence, loosest first: ``->``, ``or``, ``and``, ``=``, ``not``,
application.  Terms are parsed into the nodes of :mod:`mtg.terms`.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from .terms import (
    App,
    Bin,
    Const,
    Iota,
    Lam,
    Not,
    Quant,
    SemanticError,
    Term,
    Var,
    infer_type,
)
from .types import Type, parse_type

_TOKEN_RE = re.compile(
    r"""
    \s+
  | (?P<arrow>->)
  | (?P<eq>=)
  | (?P<dot>\.)
  | (?P<colon>:)
  | (?P<comma>,)
  | (?P<lparen>\()
  | (?P<rparen>\))
  | (?P<lambda>\\|λ)
  | (?P<forall>∀|forall\b)
  | (?P<exists>∃|exists\b)
  | (?P<iota>ι|iota\b)
  | (?P<not>¬|not\b)
  | (?P<and>∧|and\b)
  | (?P<or>∨|or\b)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_']*)
    """,
    re.VERBOSE,
)


class TermSyntaxError(ValueError):
    """Raised when a surface term cannot be parsed or is ill typed."""


def _tokenize(source: str) -> List[tuple]:
    tokens: List[tuple] = []
    pos = 0
    while pos < len(source):
        m = _TOKEN_RE.match(source, pos)
        if not m:
            raise TermSyntaxError(
                f"unexpected character {source[pos]!r} at position {pos} in {source!r}"
            )
        pos = m.end()
        kind = m.lastgroup
        if kind is None:  # whitespace
            continue
        tokens.append((kind, m.group()))
    return tokens


class _Parser:
    def __init__(self, tokens: List[tuple], source: str, const_types: Dict[str, Type]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.source = source
        self.const_types = const_types
        self.bound: Dict[str, Type] = {}

    # -- token helpers -----------------------------------------------------
    def peek(self, offset: int = 0) -> Optional[tuple]:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def kind(self, offset: int = 0) -> Optional[str]:
        tok = self.peek(offset)
        return tok[0] if tok else None

    def take(self, kind: Optional[str] = None) -> tuple:
        tok = self.peek()
        if tok is None:
            raise TermSyntaxError(f"unexpected end of term: {self.source!r}")
        if kind is not None and tok[0] != kind:
            raise TermSyntaxError(
                f"expected {kind!r}, got {tok[0]!r} ({tok[1]!r}) in {self.source!r}"
            )
        self.pos += 1
        return tok

    # -- grammar -----------------------------------------------------------
    def parse(self) -> Term:
        term = self.parse_impl()
        if self.peek() is not None:
            raise TermSyntaxError(
                f"trailing input {self.peek()[1]!r} in term {self.source!r}"
            )
        return term

    def parse_impl(self) -> Term:
        left = self.parse_or()
        if self.kind() == "arrow":
            self.take()
            right = self.parse_impl()
            return Bin("impl", left, right)
        return left

    def parse_or(self) -> Term:
        left = self.parse_and()
        while self.kind() == "or":
            self.take()
            left = Bin("or", left, self.parse_and())
        return left

    def parse_and(self) -> Term:
        left = self.parse_eq()
        while self.kind() == "and":
            self.take()
            left = Bin("and", left, self.parse_eq())
        return left

    def parse_eq(self) -> Term:
        left = self.parse_not()
        while self.kind() == "eq":
            self.take()
            left = Bin("eq", left, self.parse_not())
        return left

    def parse_not(self) -> Term:
        if self.kind() == "not":
            self.take()
            return Not(self.parse_not())
        return self.parse_app()

    def parse_app(self) -> Term:
        head = self.parse_atom()
        while True:
            kind = self.kind()
            if kind in ("ident", "lparen", "lambda", "forall", "exists", "iota"):
                if kind == "lparen" and self._is_arg_list():
                    for arg in self._parse_arg_list():
                        head = App(head, arg)
                else:
                    head = App(head, self.parse_atom())
                continue
            break
        return head

    def _is_arg_list(self) -> bool:
        """Distinguish ``f(a, b)`` (argument list) from ``f (g x)``."""
        depth = 0
        idx = self.pos
        saw_comma = False
        while idx < len(self.tokens):
            kind = self.tokens[idx][0]
            if kind == "lparen":
                depth += 1
            elif kind == "rparen":
                depth -= 1
                if depth == 0:
                    return saw_comma
            elif kind == "comma" and depth == 1:
                saw_comma = True
            idx += 1
        return False

    def _parse_arg_list(self) -> List[Term]:
        self.take("lparen")
        args = [self.parse_impl()]
        while self.kind() == "comma":
            self.take("comma")
            args.append(self.parse_impl())
        self.take("rparen")
        return args

    def parse_atom(self) -> Term:
        kind = self.kind()
        if kind == "ident":
            name = self.take()[1]
            if name in self.bound:
                return Var(name, self.bound[name])
            if name in self.const_types:
                return Const(name, self.const_types[name])
            raise TermSyntaxError(
                f"undeclared constant {name!r} in term {self.source!r}"
            )
        if kind == "lparen":
            self.take()
            inner = self.parse_impl()
            self.take("rparen")
            return inner
        if kind == "lambda":
            return self.parse_binder("lam")  # binder kind for lambda is "lam"
        if kind in ("forall", "exists", "iota"):
            return self.parse_binder(kind)
        raise TermSyntaxError(f"unexpected token {self.peek()} in {self.source!r}")

    def parse_binder(self, kind: str) -> Term:
        token_kind = "lambda" if kind == "lam" else kind
        self.take(token_kind)
        var_tok = self.take("ident")
        name = var_tok[1]
        if name in self.bound:
            raise TermSyntaxError(
                f"variable {name!r} shadowed in {self.source!r}; "
                "use a distinct name per binder"
            )
        self.take("colon")
        type_ = self.parse_type_until_dot()
        self.take("dot")
        self.bound[name] = type_
        try:
            body = self.parse_impl()
        finally:
            del self.bound[name]
        var = Var(name, type_)
        if kind == "lam":
            return Lam(var, body)
        if kind == "iota":
            return Iota(var, body)
        return Quant(kind, var, body)

    def parse_type_until_dot(self) -> Type:
        """Collect tokens up to the binder dot and parse them as a type."""
        start = self.pos
        depth = 0
        while True:
            tok = self.peek()
            if tok is None:
                raise TermSyntaxError(f"unterminated type in {self.source!r}")
            if tok[0] == "lparen":
                depth += 1
            elif tok[0] == "rparen":
                depth -= 1
            elif tok[0] == "dot" and depth == 0:
                break
            self.pos += 1
        allowed = {"arrow", "ident", "lparen", "rparen"}
        pieces: List[str] = []
        for kind, text in self.tokens[start : self.pos]:
            if kind not in allowed:
                raise TermSyntaxError(
                    f"unexpected token {text!r} in a type in {self.source!r}"
                )
            pieces.append(text)
        type_source = " ".join(pieces)
        try:
            return parse_type(type_source)
        except ValueError as exc:
            raise TermSyntaxError(
                f"invalid type {type_source!r} in {self.source!r}: {exc}"
            ) from exc


def parse_term(source: str, const_types: Optional[Dict[str, Type]] = None) -> Term:
    """Parse a surface term and type-check it.

    ``const_types`` maps the names of allowed non-logical constants to their
    types.  Any identifier that is neither bound nor declared raises
    :class:`TermSyntaxError`, so typos in a lexicon are load-time errors rather
    than runtime surprises.
    """
    source = source.strip()
    if not source:
        raise TermSyntaxError("empty term")
    tokens = _tokenize(source)
    parser = _Parser(tokens, source, const_types or {})
    term = parser.parse()
    try:
        infer_type(term)
    except SemanticError as exc:
        raise TermSyntaxError(f"ill-typed term {source!r}: {exc}") from exc
    return term
