"""Typed lambda terms: the proof terms of the grammar.

A parse produced by :mod:`mtg.parser` is a derivation in the implicational
fragment of the Lambek calculus.  By the Curry--Howard--Lambek correspondence,
that derivation *is* a typed lambda term (its proof term), and the meaning of
the sentence is obtained by applying the model's interpretation to that term.

Term grammar (abstract syntax)::

    t ::= x                  variable (carries its type)
        | c                  constant (carries its type)
        | t t                application
        | \\x:T. t            abstraction
        | not t              negation
        | t and t | t or t | t -> t
        | t = t              equality (both sides share a type)
        | forall x:T. t
        | exists x:T. t
        | iota x:T. t        definite description (partial: may be undefined)

All terms are immutable and hashable.  Equality is syntactic (alpha-equivalence
is *not* structural equality); use :func:`alpha_key` when you need a canonical
key for deduplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from .types import Fun, T, Type


class SemanticError(Exception):
    """Raised when a term is not well typed or cannot be built."""


# ---------------------------------------------------------------------------
# Term nodes
# ---------------------------------------------------------------------------


class Term:
    """Base class of all term nodes."""

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} {pretty(self)}>"


@dataclass(frozen=True)
class Var(Term):
    """A bound variable, e.g. ``x:e``."""

    name: str
    type: Type

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Const(Term):
    """A non-logical constant, e.g. ``anna:e`` or ``likes:e -> e -> t``."""

    name: str
    type: Type

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class App(Term):
    """Function application ``fn arg``."""

    fn: Term
    arg: Term


@dataclass(frozen=True)
class Lam(Term):
    """Abstraction ``\\var. body``."""

    var: Var
    body: Term


@dataclass(frozen=True)
class Not(Term):
    sub: Term


@dataclass(frozen=True)
class Bin(Term):
    """Binary logical connective.

    ``op`` is one of ``"and"``, ``"or"``, ``"impl"``, ``"eq"``.
    """

    op: str
    left: Term
    right: Term


@dataclass(frozen=True)
class Quant(Term):
    """``forall`` or ``exists`` quantification over a finite base domain."""

    kind: str  # "forall" | "exists"
    var: Var
    body: Term


@dataclass(frozen=True)
class Iota(Term):
    """Definite description ``iota x. body``; type ``e``.

    Its interpretation is partial: it is defined only when exactly one entity
    satisfies ``body``.  This models the presupposition triggered by the
    definite article.
    """

    var: Var
    body: Term


BIN_OPS = ("and", "or", "impl", "eq")
QUANT_KINDS = ("forall", "exists")


# ---------------------------------------------------------------------------
# Type inference
# ---------------------------------------------------------------------------


def infer_type(term: Term, env: Optional[Dict[str, Type]] = None) -> Type:
    """Infer the semantic type of ``term``.

    ``env`` maps free variable names to their types; bound variables are
    introduced by their binders.  Raises :class:`SemanticError` when the term
    is not well typed.
    """
    env = {} if env is None else env

    def rec(t: Term, env: Dict[str, Type]) -> Type:
        if isinstance(t, Var):
            if t.name in env and env[t.name] != t.type:
                raise SemanticError(
                    f"variable {t.name!r} used at conflicting types "
                    f"{env[t.name]} and {t.type}"
                )
            return t.type
        if isinstance(t, Const):
            return t.type
        if isinstance(t, App):
            ftype = rec(t.fn, env)
            if not isinstance(ftype, Fun):
                raise SemanticError(
                    f"application of non-function {pretty(t.fn)} of type {ftype}"
                )
            atype = rec(t.arg, env)
            if ftype.arg != atype:
                raise SemanticError(
                    f"type mismatch in application {pretty(t)}: "
                    f"function expects {ftype.arg}, argument has {atype}"
                )
            return ftype.res
        if isinstance(t, Lam):
            inner = dict(env)
            inner[t.var.name] = t.var.type
            return Fun(t.var.type, rec(t.body, inner))
        if isinstance(t, Not):
            if rec(t.sub, env) != T:
                raise SemanticError(f"'not' applied to non-proposition {pretty(t.sub)}")
            return T
        if isinstance(t, Bin):
            lt, rt = rec(t.left, env), rec(t.right, env)
            if t.op == "eq":
                if lt != rt:
                    raise SemanticError(
                        f"equality between different types {lt} and {rt}"
                    )
                return T
            if t.op not in ("and", "or", "impl"):
                raise SemanticError(f"unknown binary operator {t.op!r}")
            if lt != T or rt != T:
                raise SemanticError(f"'{t.op}' applied to non-propositions")
            return T
        if isinstance(t, Quant):
            if t.kind not in QUANT_KINDS:
                raise SemanticError(f"unknown quantifier {t.kind!r}")
            inner = dict(env)
            inner[t.var.name] = t.var.type
            if rec(t.body, inner) != T:
                raise SemanticError(f"quantifier body is not a proposition: {pretty(t)}")
            return T
        if isinstance(t, Iota):
            inner = dict(env)
            inner[t.var.name] = t.var.type
            if rec(t.body, inner) != T:
                raise SemanticError(f"iota body is not a proposition: {pretty(t)}")
            return t.var.type
        raise SemanticError(f"unknown term node {type(t).__name__}")

    return rec(term, dict(env))


def type_of(term: Term, env: Optional[Dict[str, Type]] = None) -> Type:
    """Alias of :func:`infer_type`, kept for readability at call sites."""
    return infer_type(term, env)


# ---------------------------------------------------------------------------
# Free variables and substitution
# ---------------------------------------------------------------------------


def free_vars(term: Term) -> Set[str]:
    """Names of the free variables of ``term``."""
    out: Set[str] = set()

    def rec(t: Term, bound: Set[str]) -> None:
        if isinstance(t, Var):
            if t.name not in bound:
                out.add(t.name)
        elif isinstance(t, App):
            rec(t.fn, bound)
            rec(t.arg, bound)
        elif isinstance(t, Lam):
            rec(t.body, bound | {t.var.name})
        elif isinstance(t, Not):
            rec(t.sub, bound)
        elif isinstance(t, Bin):
            rec(t.left, bound)
            rec(t.right, bound)
        elif isinstance(t, (Quant, Iota)):
            rec(t.body, bound | {t.var.name})

    rec(term, set())
    return out


def occurs(term: Term, name: str) -> bool:
    """True iff ``name`` occurs (free or bound) anywhere in ``term``."""
    if isinstance(term, Var):
        return term.name == name
    if isinstance(term, Const):
        return False
    if isinstance(term, App):
        return occurs(term.fn, name) or occurs(term.arg, name)
    if isinstance(term, Lam):
        return term.var.name == name or occurs(term.body, name)
    if isinstance(term, Not):
        return occurs(term.sub, name)
    if isinstance(term, Bin):
        return occurs(term.left, name) or occurs(term.right, name)
    if isinstance(term, (Quant, Iota)):
        return term.var.name == name or occurs(term.body, name)
    return False


_fresh_counter = [0]


def fresh_name(base: str = "v") -> str:
    """A globally fresh variable name (deterministic within a process)."""
    _fresh_counter[0] += 1
    return f"_{base}{_fresh_counter[0]}"


def subst(term: Term, name: str, replacement: Term) -> Term:
    """Capture-avoiding substitution of ``replacement`` for ``name``."""
    if isinstance(term, Var):
        return replacement if term.name == name else term
    if isinstance(term, Const):
        return term
    if isinstance(term, App):
        return App(subst(term.fn, name, replacement), subst(term.arg, name, replacement))
    if isinstance(term, Not):
        return Not(subst(term.sub, name, replacement))
    if isinstance(term, Bin):
        return Bin(
            term.op,
            subst(term.left, name, replacement),
            subst(term.right, name, replacement),
        )
    if isinstance(term, (Lam, Quant, Iota)):
        var = term.var
        if var.name == name:
            return term
        body = term.body
        repl_free = free_vars(replacement)
        if var.name in repl_free and occurs(body, name):
            new_name = fresh_name(var.name)
            body = subst(body, var.name, Var(new_name, var.type))
            var = Var(new_name, var.type)
        new_body = subst(body, name, replacement)
        if isinstance(term, Lam):
            return Lam(var, new_body)
        if isinstance(term, Quant):
            return Quant(term.kind, var, new_body)
        return Iota(var, new_body)
    raise SemanticError(f"cannot substitute in {type(term).__name__}")


# ---------------------------------------------------------------------------
# Beta reduction
# ---------------------------------------------------------------------------


def beta_normalize(term: Term, max_steps: int = 100_000) -> Term:
    """Normal-order beta reduction with a step budget.

    The terms produced by the grammar are strongly normalising, but user
    supplied terms can diverge; the budget turns divergence into a
    :class:`SemanticError` instead of a hang.
    """
    counter = [0]

    def rec(t: Term) -> Term:
        counter[0] += 1
        if counter[0] > max_steps:
            raise SemanticError("beta reduction step budget exhausted")
        if isinstance(t, App):
            fn = rec(t.fn)
            if isinstance(fn, Lam):
                reduced = subst(fn.body, fn.var.name, rec(t.arg))
                return rec(reduced)
            return App(fn, rec(t.arg))
        if isinstance(t, Lam):
            return Lam(t.var, rec(t.body))
        if isinstance(t, Not):
            return Not(rec(t.sub))
        if isinstance(t, Bin):
            return Bin(t.op, rec(t.left), rec(t.right))
        if isinstance(t, Quant):
            return Quant(t.kind, t.var, rec(t.body))
        if isinstance(t, Iota):
            return Iota(t.var, rec(t.body))
        return t

    return rec(term)


# ---------------------------------------------------------------------------
# Canonical keys and printing
# ---------------------------------------------------------------------------


def alpha_key(term: Term) -> str:
    """Canonical string for alpha-equivalence classes.

    Bound variables are renamed ``x0, x1, ...`` in the order in which their
    binders are encountered.  Two terms denote the same function iff their
    alpha keys are equal.
    """
    counter = [0]
    env: Dict[str, str] = {}

    def rec(t: Term) -> str:
        if isinstance(t, Var):
            return env.get(t.name, t.name)
        if isinstance(t, Const):
            return f"{t.name}:{t.type}"
        if isinstance(t, App):
            return f"({rec(t.fn)} {rec(t.arg)})"
        if isinstance(t, Not):
            return f"(not {rec(t.sub)})"
        if isinstance(t, Bin):
            return f"({rec(t.left)} {t.op} {rec(t.right)})"
        if isinstance(t, (Lam, Quant, Iota)):
            idx = counter[0]
            counter[0] += 1
            canonical = f"x{idx}"
            old = env.get(t.var.name)
            env[t.var.name] = canonical
            body = rec(t.body)
            if old is None:
                env.pop(t.var.name, None)
            else:
                env[t.var.name] = old
            if isinstance(t, Lam):
                head = "lam"
            elif isinstance(t, Quant):
                head = t.kind
            else:
                head = "iota"
            return f"({head} {canonical}:{t.var.type} {body})"
        raise SemanticError(f"unknown node {type(t).__name__}")

    return rec(term)


def canonicalize(term: Term) -> Term:
    """Put commutative connectives into a canonical order.

    ``and``/``or`` are commutative but the grammar may build their operands in
    either order (forward vs backward application).  For comparing a parse
    against a specification, flatten nested connectives of the same operator
    and sort the operands by alpha key.
    """
    if isinstance(term, App):
        return App(canonicalize(term.fn), canonicalize(term.arg))
    if isinstance(term, Lam):
        return Lam(term.var, canonicalize(term.body))
    if isinstance(term, Not):
        return Not(canonicalize(term.sub))
    if isinstance(term, Bin):
        left = canonicalize(term.left)
        right = canonicalize(term.right)
        if term.op in ("and", "or"):
            operands: List[Term] = []

            def collect(t: Term) -> None:
                if isinstance(t, Bin) and t.op == term.op:
                    collect(t.left)
                    collect(t.right)
                else:
                    operands.append(t)

            collect(Bin(term.op, left, right))
            operands.sort(key=alpha_key)
            out = operands[0]
            for operand in operands[1:]:
                out = Bin(term.op, out, operand)
            return out
        return Bin(term.op, left, right)
    if isinstance(term, Quant):
        return Quant(term.kind, term.var, canonicalize(term.body))
    if isinstance(term, Iota):
        return Iota(term.var, canonicalize(term.body))
    return term


def canonical_key(term: Term) -> str:
    """Alpha- and commutativity-canonical key for comparing meanings.

    Beta-normalises first, so an unreduced parse term and the reduced
    specification it implements compare equal.
    """
    return alpha_key(canonicalize(beta_normalize(term)))


def pretty(term: Term, parent_prec: int = 0) -> str:
    """Human readable rendering of a term.

    Precedence (loosest to tightest): ``->``, ``or``, ``and``, ``=``, ``not``,
    application.
    """
    PREC = {"impl": 1, "or": 2, "and": 3, "eq": 4}
    if isinstance(term, Var):
        return term.name
    if isinstance(term, Const):
        return term.name
    if isinstance(term, Not):
        inner = pretty(term.sub, 5)
        text = f"not {inner}"
        return f"({text})" if parent_prec > 5 else text
    if isinstance(term, Bin):
        prec = PREC[term.op]
        symbol = {"and": "and", "or": "or", "impl": "->", "eq": "="}[term.op]
        text = f"{pretty(term.left, prec)} {symbol} {pretty(term.right, prec + 1)}"
        return f"({text})" if parent_prec > prec else text
    if isinstance(term, (Quant, Iota)):
        head = "forall" if isinstance(term, Quant) and term.kind == "forall" else (
            "exists" if isinstance(term, Quant) else "iota"
        )
        text = f"{head} {term.var.name}:{term.var.type}. {pretty(term.body)}"
        return f"({text})" if parent_prec > 0 else text
    if isinstance(term, Lam):
        text = f"\\{term.var.name}:{term.var.type}. {pretty(term.body)}"
        return f"({text})" if parent_prec > 0 else text
    if isinstance(term, App):
        head, args = _spine(term)
        if isinstance(head, (Const, Var)):
            pieces = [pretty(head)]
            pieces.extend(_wrap(a) for a in args)
            text = f"{pieces[0]}({', '.join(pieces[1:])})"
        else:
            pieces = [f"({pretty(head)})"]
            pieces.extend(_wrap(a) for a in args)
            text = " ".join(pieces)
        return f"({text})" if parent_prec > 6 else text
    raise SemanticError(f"unknown node {type(term).__name__}")


def _spine(t: Term) -> Tuple[Term, List[Term]]:
    args: List[Term] = []
    while isinstance(t, App):
        args.append(t.arg)
        t = t.fn
    args.reverse()
    return t, args


def _wrap(t: Term) -> str:
    text = pretty(t, 7)
    if isinstance(t, (Bin, Lam, Quant, Iota)):
        return f"({pretty(t)})"
    return text


# ---------------------------------------------------------------------------
# Builders used by combinators and lexicons
# ---------------------------------------------------------------------------


def app(fn: Term, *args: Term) -> Term:
    """Left-associative application of zero or more arguments."""
    out = fn
    for arg in args:
        out = App(out, arg)
    return out


def const(name: str, type: Type) -> Const:
    return Const(name, type)


def lam(var: Var, body: Term) -> Term:
    return Lam(var, body)


# ---------------------------------------------------------------------------
# JSON serialisation (used by the HTTP API and by the feature cache)
# ---------------------------------------------------------------------------


def term_to_json(term: Term) -> Any:
    from .types import type_to_json

    if isinstance(term, Var):
        return {"k": "var", "n": term.name, "t": type_to_json(term.type)}
    if isinstance(term, Const):
        return {"k": "const", "n": term.name, "t": type_to_json(term.type)}
    if isinstance(term, App):
        return {"k": "app", "f": term_to_json(term.fn), "a": term_to_json(term.arg)}
    if isinstance(term, Lam):
        return {
            "k": "lam",
            "v": term.var.name,
            "t": type_to_json(term.var.type),
            "b": term_to_json(term.body),
        }
    if isinstance(term, Not):
        return {"k": "not", "s": term_to_json(term.sub)}
    if isinstance(term, Bin):
        return {
            "k": "bin",
            "o": term.op,
            "l": term_to_json(term.left),
            "r": term_to_json(term.right),
        }
    if isinstance(term, Quant):
        return {
            "k": term.kind,
            "v": term.var.name,
            "t": type_to_json(term.var.type),
            "b": term_to_json(term.body),
        }
    if isinstance(term, Iota):
        return {
            "k": "iota",
            "v": term.var.name,
            "t": type_to_json(term.var.type),
            "b": term_to_json(term.body),
        }
    raise SemanticError(f"cannot serialise {type(term).__name__}")


def term_from_json(data: Any) -> Term:
    from .types import type_from_json

    k = data["k"]
    if k == "var":
        return Var(data["n"], type_from_json(data["t"]))
    if k == "const":
        return Const(data["n"], type_from_json(data["t"]))
    if k == "app":
        return App(term_from_json(data["f"]), term_from_json(data["a"]))
    if k == "lam":
        return Lam(Var(data["v"], type_from_json(data["t"])), term_from_json(data["b"]))
    if k == "not":
        return Not(term_from_json(data["s"]))
    if k == "bin":
        return Bin(data["o"], term_from_json(data["l"]), term_from_json(data["r"]))
    if k in ("forall", "exists"):
        return Quant(k, Var(data["v"], type_from_json(data["t"])), term_from_json(data["b"]))
    if k == "iota":
        return Iota(Var(data["v"], type_from_json(data["t"])), term_from_json(data["b"]))
    raise SemanticError(f"cannot deserialise node {k!r}")


def collect_constants(term: Term) -> Set[str]:
    """Names of all non-logical constants occurring in ``term``."""
    out: Set[str] = set()

    def rec(t: Term) -> None:
        if isinstance(t, Const):
            out.add(t.name)
        elif isinstance(t, App):
            rec(t.fn)
            rec(t.arg)
        elif isinstance(t, (Lam, Quant, Iota)):
            rec(t.body)
        elif isinstance(t, Not):
            rec(t.sub)
        elif isinstance(t, Bin):
            rec(t.left)
            rec(t.right)

    rec(term)
    return out
