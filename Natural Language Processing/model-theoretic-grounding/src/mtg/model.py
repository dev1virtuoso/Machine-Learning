"""Finite models and model-theoretic evaluation.

A :class:`Model` is a first-order structure with a finite entity domain.  It
interprets

* entity constants (type ``e``) as elements of the domain,
* predicate constants (types ``e -> ... -> t``) as finite relations,
* propositional constants (type ``t``) as truth values.

Higher-order constants (determiners, quantifiers, adjectives) are *logical*
vocabulary: they are interpreted by the evaluation function itself, exactly as
in Montague semantics, where ``every`` denotes a generalised quantifier rather
than a lexical constant.

Evaluation is total on the fragment and exact: for any well-typed term whose
constants are interpreted, the result is decidable by finite enumeration.  A
term can fail in three ways, each of which is a distinct grounding signal:

``undefined``
    A constant has no extension in the model, or a definite description has no
    unique referent (presupposition failure).
``unsupported``
    The term quantifies over a function space, which this finite evaluator
    does not enumerate.
``ill_typed``
    The term is not a well-typed proposition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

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
    pretty,
)
from .types import E, S, T, Type, arity, strip_arrows, type_from_json, type_to_json

# ---------------------------------------------------------------------------
# Errors used as semantic signals
# ---------------------------------------------------------------------------


class ModelError(Exception):
    """Malformed model (bad extension, dangling entity, arity clash)."""


class EvaluationError(Exception):
    """Evaluation failed; the subclass says why."""


class UndefinedSymbol(EvaluationError):
    """A constant has no extension in the model."""


class PresuppositionFailure(EvaluationError):
    """A definite description does not have exactly one referent."""


class UnsupportedEvaluation(EvaluationError):
    """The term requires enumerating a function space."""


class IllTyped(EvaluationError):
    """The term is not well typed / not a proposition."""


# ---------------------------------------------------------------------------
# Extensions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ext:
    """A finite relation of fixed arity.

    ``Ext(1, {("anna",)})`` is the one-place predicate that holds of ``anna``;
    ``Ext(2, {("anna", "ben")})`` is a two-place relation.  Application is
    relational composition: applying a ``k``-ary relation to one argument
    yields a ``(k-1)``-ary relation (a truth value when ``k == 1``).
    """

    arity: int
    tuples: FrozenSet[Tuple[str, ...]] = frozenset()

    def __post_init__(self) -> None:
        if self.arity < 1:
            raise ModelError("Ext arity must be >= 1")
        for t in self.tuples:
            if len(t) != self.arity:
                raise ModelError(
                    f"extension has arity {self.arity} but contains {len(t)}-tuple {t!r}"
                )

    @classmethod
    def from_args(cls, args: Iterable[Tuple[str, ...]]) -> "Ext":
        tuples = frozenset(tuple(a) for a in args)
        if not tuples:
            raise ModelError("cannot infer arity of an empty extension")
        arities = {len(t) for t in tuples}
        if len(arities) != 1:
            raise ModelError(f"heterogeneous arities in extension: {arities}")
        return cls(arities.pop(), tuples)

    @classmethod
    def unary(cls, names: Iterable[str]) -> "Ext":
        return cls(1, frozenset((n,) for n in names))

    def apply(self, arg: str) -> Union[bool, "Ext"]:
        if self.arity == 1:
            return (arg,) in self.tuples
        return Ext(
            self.arity - 1,
            frozenset(t[1:] for t in self.tuples if t[0] == arg),
        )

    def as_pairs(self) -> List[Tuple[str, ...]]:
        return sorted(self.tuples)

    def to_json(self) -> Dict[str, Any]:
        return {"arity": self.arity, "tuples": [list(t) for t in self.as_pairs()]}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Ext":
        return cls(int(data["arity"]), frozenset(tuple(t) for t in data["tuples"]))


Value = Union[bool, str, Ext]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class Model:
    """A finite first-order model.

    Parameters
    ----------
    entities:
        The entity domain (a tuple of stable string identifiers).
    situations:
        Optional situation domain, reserved for intensional extensions.
    interp:
        Symbol -> value.  Entity constants map to strings, predicates to
        :class:`Ext`, propositional constants to ``bool``.
    types:
        Declared type of every symbol.  Strongly recommended: it makes
        arity validation and world induction exact.
    name:
        Human readable model name (used in explanations).
    metadata:
        Free-form provenance (generator seed, source facts, ...).
    """

    entities: Tuple[str, ...] = ()
    situations: Tuple[str, ...] = ()
    interp: Dict[str, Value] = field(default_factory=dict)
    types: Dict[str, Type] = field(default_factory=dict)
    name: str = "M"
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- construction ------------------------------------------------------
    def add_entity(self, name: str) -> None:
        """Add an entity to the domain, interpreted by its own name."""
        if name not in self.entities:
            self.entities = self.entities + (name,)
        self.types.setdefault(name, E)
        self.interp.setdefault(name, name)

    def declare(self, symbol: str, type: Type) -> None:
        """Declare a symbol and create an empty extension of the right arity."""
        self.types[symbol] = type
        if symbol in self.interp:
            return
        if type == E:
            raise ModelError(
                f"entity symbol {symbol!r} needs an entity; use add_entity()"
            )
        if type == T:
            self.interp[symbol] = False
            return
        args, res = strip_arrows(type)
        if res != T or any(a != E for a in args):
            raise ModelError(
                f"cannot tabulate a finite extension for {symbol!r} of type {type}"
            )
        self.interp[symbol] = Ext(len(args), frozenset())

    def assert_tuple(self, symbol: str, *args: str) -> None:
        """Add ``symbol(args...)`` to the interpretation (first-order only)."""
        if symbol not in self.types:
            raise ModelError(f"symbol {symbol!r} is not declared")
        type = self.types[symbol]
        expected = arity(type)
        if len(args) != expected:
            raise ModelError(
                f"symbol {symbol!r} has arity {expected}, got {len(args)} arguments"
            )
        if type == E:
            raise ModelError(f"{symbol!r} is an entity constant, not a predicate")
        current = self.interp.get(symbol)
        if not isinstance(current, Ext):
            raise ModelError(f"symbol {symbol!r} is not a relation")
        self.interp[symbol] = Ext(current.arity, current.tuples | {(tuple(args))})
        for arg in args:
            if arg not in self.entities:
                raise ModelError(f"unknown entity {arg!r} in fact {symbol}{args}")

    # -- domains -----------------------------------------------------------
    def domain(self, type: Type) -> Tuple[Any, ...]:
        """Enumerate the domain of a base type."""
        if type == E:
            return self.entities
        if type == S:
            return self.situations
        if type == T:
            return (True, False)
        raise UnsupportedEvaluation(
            f"cannot enumerate the function space {type}; only base types are finite"
        )

    def symbol_types(self) -> Dict[str, Type]:
        return dict(self.types)

    def entity_set(self) -> FrozenSet[str]:
        return frozenset(self.entities)

    def fingerprint(self) -> str:
        import hashlib
        import json

        payload = {
            "entities": list(self.entities),
            "situations": list(self.situations),
            "interp": {
                k: (v.to_json() if isinstance(v, Ext) else v)
                for k, v in sorted(self.interp.items())
            },
            "types": {k: str(v) for k, v in sorted(self.types.items())},
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.blake2b(blob.encode(), digest_size=10).hexdigest()

    # -- evaluation --------------------------------------------------------
    def lookup(self, name: str) -> Value:
        if name not in self.interp:
            raise UndefinedSymbol(f"no extension for {name!r} in model {self.name!r}")
        return self.interp[name]

    def apply_value(self, fn: Value, arg: Value) -> Value:
        if isinstance(fn, Ext):
            if not isinstance(arg, str):
                raise IllTyped(f"relation applied to non-entity value {arg!r}")
            return fn.apply(arg)
        raise IllTyped(f"cannot apply non-function value {fn!r}")

    def evaluate(self, term: Term, env: Optional[Dict[str, Value]] = None) -> Value:
        """Evaluate a (beta-normal) term.  Raises :class:`EvaluationError`."""
        env = {} if env is None else dict(env)
        if isinstance(term, Var):
            if term.name not in env:
                raise EvaluationError(f"unbound variable {term.name!r} during evaluation")
            return env[term.name]
        if isinstance(term, Const):
            return self.lookup(term.name)
        if isinstance(term, App):
            return self.apply_value(self.evaluate(term.fn, env), self.evaluate(term.arg, env))
        if isinstance(term, Not):
            return not self._truth(self.evaluate(term.sub, env), term)
        if isinstance(term, Bin):
            if term.op == "eq":
                return self.evaluate(term.left, env) == self.evaluate(term.right, env)
            if term.op == "and":
                left = self._truth(self.evaluate(term.left, env), term)
                return left and self._truth(self.evaluate(term.right, env), term)
            if term.op == "or":
                left = self._truth(self.evaluate(term.left, env), term)
                return left or self._truth(self.evaluate(term.right, env), term)
            if term.op == "impl":
                left = self._truth(self.evaluate(term.left, env), term)
                return (not left) or self._truth(self.evaluate(term.right, env), term)
            raise IllTyped(f"unknown operator {term.op!r}")
        if isinstance(term, Quant):
            domain = self.domain(term.var.type)
            if term.kind == "forall":
                for element in domain:
                    env[term.var.name] = element
                    if not self._truth(self.evaluate(term.body, env), term):
                        return False
                return True
            if term.kind == "exists":
                for element in domain:
                    env[term.var.name] = element
                    if self._truth(self.evaluate(term.body, env), term):
                        return True
                return False
            raise IllTyped(f"unknown quantifier {term.kind!r}")
        if isinstance(term, Iota):
            domain = self.domain(term.var.type)
            hits: List[Value] = []
            for element in domain:
                env[term.var.name] = element
                if self._truth(self.evaluate(term.body, env), term):
                    hits.append(element)
                    if len(hits) > 1:
                        break
            if len(hits) != 1:
                raise PresuppositionFailure(
                    f"iota {term.var.name}: expected exactly one referent, "
                    f"found {len(hits)}"
                )
            return hits[0]
        if isinstance(term, Lam):
            raise UnsupportedEvaluation(
                "unreduced lambda reached the evaluator; beta-normalise the term first"
            )
        raise IllTyped(f"unknown term node {type(term).__name__}")

    @staticmethod
    def _truth(value: Value, term: Term) -> bool:
        if isinstance(value, bool):
            return value
        raise IllTyped(
            f"expected a truth value but {pretty(term)} evaluated to {value!r}"
        )

    def check(self, term: Term) -> "CheckResult":
        """Evaluate a closed proposition and classify the outcome.

        This is the *symbolic* half of the grounding pipeline: it never guesses.
        """
        try:
            inferred = infer_type(term)
        except SemanticError as exc:
            return CheckResult("ill_typed", None, str(exc), term)
        if inferred != T:
            return CheckResult(
                "ill_typed",
                None,
                f"term has type {inferred}, not a proposition (t)",
                term,
            )
        try:
            value = self.evaluate(term)
        except PresuppositionFailure as exc:
            return CheckResult("undefined", None, f"presupposition failure: {exc}", term)
        except UndefinedSymbol as exc:
            return CheckResult("undefined", None, f"undefined symbol: {exc}", term)
        except UnsupportedEvaluation as exc:
            return CheckResult("unsupported", None, str(exc), term)
        except EvaluationError as exc:
            return CheckResult("ill_typed", None, str(exc), term)
        if not isinstance(value, bool):
            return CheckResult(
                "ill_typed", None, f"proposition evaluated to non-truth value {value!r}", term
            )
        return CheckResult("true" if value else "false", value, "", term)

    # -- validation --------------------------------------------------------
    def validate(self) -> List[str]:
        """Structural checks; returns a list of human readable problems."""
        problems: List[str] = []
        if len(set(self.entities)) != len(self.entities):
            problems.append("duplicate entity identifiers")
        for name, type in self.types.items():
            try:
                infer_type(Const(name, type))
            except SemanticError as exc:  # pragma: no cover - defensive
                problems.append(f"symbol {name!r} has invalid type: {exc}")
            if type == E:
                if name not in self.entities:
                    problems.append(f"entity symbol {name!r} is not in the domain")
                if not isinstance(self.interp.get(name), str):
                    problems.append(f"entity symbol {name!r} has no entity extension")
                continue
            value = self.interp.get(name)
            if value is None:
                problems.append(f"symbol {name!r} is declared but has no extension")
                continue
            if type == T:
                if not isinstance(value, bool):
                    problems.append(f"proposition {name!r} must map to bool")
                continue
            if not isinstance(value, Ext):
                problems.append(f"predicate {name!r} must map to an Ext")
                continue
            expected = arity(type)
            if value.arity != expected:
                problems.append(
                    f"predicate {name!r} declared with arity {expected} "
                    f"but extension has arity {value.arity}"
                )
            for tup in value.tuples:
                for element in tup:
                    if element not in self.entities:
                        problems.append(
                            f"predicate {name!r} mentions unknown entity {element!r}"
                        )
            args, res = strip_arrows(type)
            if res != T or any(a != E for a in args):
                problems.append(
                    f"predicate {name!r} has non-first-order type {type}"
                )
        for name in self.interp:
            if name not in self.types:
                problems.append(f"symbol {name!r} has an extension but no declared type")
        return problems

    def truth_table(self) -> Dict[str, str]:
        """Every atom that holds in the model, as ``pred(args) -> "true"``."""
        out: Dict[str, str] = {}
        for name, type in sorted(self.types.items()):
            if type == E:
                continue
            value = self.interp.get(name)
            if isinstance(value, Ext):
                for tup in value.as_pairs():
                    out[f"{name}({', '.join(tup)})"] = "true"
        return out

    # -- serialisation -----------------------------------------------------
    def to_json(self) -> Dict[str, Any]:
        def encode(value: Value) -> Any:
            if isinstance(value, Ext):
                return value.to_json()
            return value

        return {
            "id": self.name,
            "entities": list(self.entities),
            "situations": list(self.situations),
            "types": {k: type_to_json(v) for k, v in sorted(self.types.items())},
            "interp": {k: encode(v) for k, v in sorted(self.interp.items())},
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Model":
        interp: Dict[str, Value] = {}
        for name, value in data.get("interp", {}).items():
            if isinstance(value, dict) and "arity" in value:
                interp[name] = Ext.from_json(value)
            else:
                interp[name] = value
        types = {
            name: type_from_json(t) for name, t in data.get("types", {}).items()
        }
        return cls(
            entities=tuple(data.get("entities", [])),
            situations=tuple(data.get("situations", [])),
            interp=interp,
            types=types,
            name=str(data.get("id", data.get("name", "M"))),
            metadata=dict(data.get("metadata", {})),
        )

    def describe(self, max_predicates: int = 12) -> str:
        """A compact human readable rendering, used in explanations."""
        lines = [f"model {self.name} (|E|={len(self.entities)})"]
        facts: List[str] = []
        for name, type in sorted(self.types.items()):
            if type == E:
                continue
            value = self.interp.get(name)
            if isinstance(value, Ext):
                for tup in value.as_pairs():
                    facts.append(f"{name}({', '.join(tup)})")
                if not value.tuples:
                    facts.append(f"{name}(...)")
            elif isinstance(value, bool) and value:
                facts.append(name)
        if facts:
            lines.append("; ".join(facts[:max_predicates]))
            if len(facts) > max_predicates:
                lines.append(f"... (+{len(facts) - max_predicates} more)")
        return "\n".join(lines)


@dataclass
class CheckResult:
    """Outcome of symbolic model checking.

    ``status`` is one of ``true``, ``false``, ``undefined``, ``unsupported``,
    ``ill_typed``.  Only the first two are *decisions*; the rest mean "this
    sentence has no truth value in this model", which the grounding layer
    reports as a distinct, explainable failure mode instead of silently
    defaulting to false.
    """

    status: str
    value: Optional[bool]
    reason: str
    term: Optional[Term] = None

    @property
    def decided(self) -> bool:
        return self.status in ("true", "false")

    @property
    def truth(self) -> Optional[bool]:
        return self.value

    def to_json(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "value": self.value,
            "reason": self.reason,
            "lf": pretty(self.term) if self.term is not None else None,
        }
