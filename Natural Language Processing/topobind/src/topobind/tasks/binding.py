"""Variable-binding task family: aliasing, overwrites and distractors.

A binding instance is a small program in a tiny imperative language::

    x0 = a
    x1 = x0
    d0 = c          <- distractor (irrelevant to the query)
    x2 = x1
    Query: x2

The *reference semantics* is a plain Python environment (see
:func:`reference_solve`); it is the ground truth the gauge machine must reproduce
exactly.  Distractors touch variables outside the query's dependency cone, which
makes them **exactly irrelevant**: the gauge program executes them (they are real
bookkeeping operations) but they cannot influence the query site.

Instances are rendered twice: as natural-language-ish text (for the Qwen semantic
compiler) and as a formal token stream (for the neural baselines).
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from ..errors import TaskError
from ..groups.core import Element, FiniteGroup
from ..groups.families import get_group

# Value names, one per non-identity group element.
_VALUE_NAMES = "abcdefghijklmnopqrstuvwxyz"


def codebook(group: FiniteGroup) -> tuple[str, ...]:
    """Names of the usable values: one per non-identity element, in group order."""
    elements = [e for e in group.elements if e != group.identity]
    if len(elements) > len(_VALUE_NAMES):
        raise TaskError(f"group {group.name} has too many elements for the value alphabet")
    return tuple(_VALUE_NAMES[: len(elements)])


def value_to_element(group: FiniteGroup, value: str) -> Element:
    """Map a value name to its group element."""
    book = codebook(group)
    if value not in book:
        raise TaskError(f"{value!r} is not a value of the {group.name} codebook")
    elements = [e for e in group.elements if e != group.identity]
    return elements[book.index(value)]


def element_to_value(group: FiniteGroup, element: Element) -> str | None:
    """Map a group element back to a value name (``None`` for the identity)."""
    if tuple(element) == group.identity:
        return None
    book = codebook(group)
    elements = [e for e in group.elements if e != group.identity]
    try:
        return book[elements.index(tuple(element))]
    except ValueError as exc:  # pragma: no cover - defensive
        raise TaskError(f"{element!r} has no value name") from exc


def is_bound(group: FiniteGroup, element: Element) -> bool:
    """A site is bound iff it holds a non-identity charge."""
    return tuple(element) != group.identity


@dataclass(frozen=True)
class Statement:
    """One binding statement."""

    kind: str  # "assign" | "alias" | "overwrite"
    target: str
    source: str | None = None
    value: str | None = None
    is_distractor: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("assign", "alias", "overwrite"):
            raise TaskError(f"unknown statement kind {self.kind!r}")
        if self.kind == "alias":
            if self.source is None:
                raise TaskError("alias statement needs a source variable")
        else:
            if self.value is None:
                raise TaskError(f"{self.kind} statement needs a value")

    def render(self) -> str:
        """Render as a human-readable statement."""
        if self.kind == "alias":
            return f"{self.target} = {self.source}"
        return f"{self.target} = {self.value}"

    def to_json(self) -> dict[str, Any]:
        """JSON-compatible form."""
        return {
            "kind": self.kind,
            "target": self.target,
            "source": self.source,
            "value": self.value,
            "is_distractor": self.is_distractor,
        }

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> Statement:
        """Decode a statement."""
        return cls(
            kind=str(obj["kind"]),
            target=str(obj["target"]),
            source=None if obj.get("source") is None else str(obj["source"]),
            value=None if obj.get("value") is None else str(obj["value"]),
            is_distractor=bool(obj.get("is_distractor", False)),
        )


@dataclass(frozen=True)
class BindingInstance:
    """A complete variable-binding problem with its reference answer."""

    group_name: str
    variables: tuple[str, ...]
    values: tuple[str, ...]
    statements: tuple[Statement, ...]
    query: str
    answer: str
    chain_depth: int = 0
    n_distractors: int = 0
    seed: int = 0
    task: str = "binding"
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ views
    @property
    def n_sites(self) -> int:
        """Number of register sites (= number of variables)."""
        return len(self.variables)

    @property
    def length(self) -> int:
        """Number of statements."""
        return len(self.statements)

    def with_statements(self, statements: Iterable[Statement]) -> BindingInstance:
        """Return a copy with new statements and a recomputed reference answer."""
        stmts = tuple(statements)
        answer = reference_solve_statements(stmts, self.query)
        return replace(self, statements=stmts, answer=answer)

    def render_text(self) -> str:
        """Render the instance as natural-language-like text."""
        lines = [s.render() for s in self.statements]
        lines.append(f"Query: {self.query}")
        return "\n".join(lines)

    def render_tokens(self) -> tuple[str, ...]:
        """Formal token stream used by the neural baselines and the exact compiler."""
        out: list[str] = []
        for s in self.statements:
            if s.kind == "alias":
                out.extend(("ALI", s.target, s.source or ""))
            else:
                out.extend(("ASG", s.target, s.value or ""))
        out.extend(("QRY", self.query))
        return tuple(out)

    def to_json(self) -> dict[str, Any]:
        """JSON-compatible form."""
        return {
            "task": self.task,
            "group": self.group_name,
            "variables": list(self.variables),
            "values": list(self.values),
            "statements": [s.to_json() for s in self.statements],
            "query": self.query,
            "answer": self.answer,
            "chain_depth": self.chain_depth,
            "n_distractors": self.n_distractors,
            "seed": self.seed,
            "metadata": self.metadata,
        }

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> BindingInstance:
        """Decode an instance (answer is recomputed, not trusted)."""
        inst = cls(
            group_name=str(obj["group"]),
            variables=tuple(str(v) for v in obj["variables"]),
            values=tuple(str(v) for v in obj["values"]),
            statements=tuple(Statement.from_json(s) for s in obj["statements"]),
            query=str(obj["query"]),
            answer=str(obj.get("answer", "")),
            chain_depth=int(obj.get("chain_depth", 0)),
            n_distractors=int(obj.get("n_distractors", 0)),
            seed=int(obj.get("seed", 0)),
            task=str(obj.get("task", "binding")),
            metadata=dict(obj.get("metadata") or {}),
        )
        return replace(inst, answer=reference_solve(inst))

    def dependency_cone(self) -> frozenset[str]:
        """Variables the query's answer can depend on (backwards slice)."""
        bound_sources: dict[str, set[str]] = {}
        for s in self.statements:
            if s.kind == "alias":
                bound_sources[s.target] = {s.source} if s.source else set()
            else:
                bound_sources[s.target] = set()
        cone: set[str] = set()
        frontier = [self.query]
        while frontier:
            v = frontier.pop()
            if v in cone:
                continue
            cone.add(v)
            frontier.extend(bound_sources.get(v, set()) - cone)
        return frozenset(cone)


# --------------------------------------------------------------------------- semantics
def reference_solve_statements(statements: Iterable[Statement], query: str) -> str:
    """Reference interpreter: plain environment semantics, no algebra involved."""
    env: dict[str, str | None] = {}
    for s in statements:
        if s.kind == "alias":
            env[s.target] = env.get(s.source) if s.source is not None else None
        else:
            env[s.target] = s.value
    value = env.get(query)
    return "unbound" if value is None else value


def reference_solve(instance: BindingInstance) -> str:
    """Ground-truth answer for an instance (pure Python, independent of the VM)."""
    return reference_solve_statements(instance.statements, instance.query)


# --------------------------------------------------------------------------- generator
class BindingGenerator:
    """Randomised generator for controlled variable-binding problems.

    Parameters
    ----------
    group_name:
        Group supplying the value codebook (``S3`` gives 5 values, ``A4`` 11).
    n_vars:
        Total number of variables (register sites).  Distractors *reuse* the
        non-chain variables, so the state size stays constant while the number of
        statements can grow without bound — this is what makes million-token
        extrapolation experiments possible.
    chain_depth:
        The query depends on ``chain_depth + 1`` variables chained by aliases.
    n_distractors:
        Number of irrelevant statements interleaved into the program.
    seed:
        Deterministic RNG seed.
    """

    def __init__(
        self,
        group_name: str = "S3",
        n_vars: int = 8,
        chain_depth: int = 3,
        n_distractors: int = 0,
        seed: int = 0,
    ) -> None:
        if n_vars < chain_depth + 2:
            raise TaskError(
                f"n_vars={n_vars} is too small for chain_depth={chain_depth} "
                "(need at least chain_depth + 2)"
            )
        self.group_name = group_name
        self.group = get_group(group_name)
        self.values = codebook(self.group)
        self.n_vars = n_vars
        self.chain_depth = chain_depth
        self.n_distractors = n_distractors
        self.seed = seed
        self.variables = tuple(f"x{i}" for i in range(n_vars))
        self._chain_vars = self.variables[: chain_depth + 1]
        self._decoy_vars = self.variables[chain_depth + 1 :]

    # ------------------------------------------------------------------ helpers
    def _rng(self, salt: int = 0) -> random.Random:
        return random.Random((self.seed * 1_000_003) ^ (salt * 7919) ^ 0x5EED)

    def _make_chain(self, rng: random.Random) -> list[Statement]:
        out: list[Statement] = []
        value = rng.choice(self.values)
        out.append(Statement("assign", self._chain_vars[0], value=value))
        for left, right in zip(self._chain_vars, self._chain_vars[1:]):
            out.append(Statement("alias", right, source=left))
        return out

    def _make_distractors(self, rng: random.Random) -> list[Statement]:
        out: list[Statement] = []
        decoys = list(self._decoy_vars)
        bound: set[str] = set()
        for _ in range(self.n_distractors):
            roll = rng.random()
            if roll < 0.5 or not bound:
                target = rng.choice(decoys)
                out.append(Statement("assign", target, value=rng.choice(self.values), is_distractor=True))
                bound.add(target)
            elif roll < 0.85:
                src = rng.choice(sorted(bound))
                dst = rng.choice(decoys)
                out.append(Statement("alias", dst, source=src, is_distractor=True))
                bound.add(dst)
            else:
                target = rng.choice(sorted(bound))
                out.append(
                    Statement("overwrite", target, value=rng.choice(self.values), is_distractor=True)
                )
        return out

    @staticmethod
    def _interleave(
        chain: list[Statement], distractors: list[Statement], rng: random.Random
    ) -> list[Statement]:
        """Shuffle distractors into the chain while preserving the chain order.

        Implemented with one ``rng.sample`` over slot indices instead of a
        per-element coin flip, so million-statement instances stay cheap: the
        merge itself is a single linear pass with no RNG calls.
        """
        n_total = len(chain) + len(distractors)
        if not chain:
            return list(distractors)
        if not distractors:
            return list(chain)
        positions = set(rng.sample(range(n_total), len(chain)))
        out: list[Statement] = []
        ci = di = 0
        for slot in range(n_total):
            if slot in positions:
                out.append(chain[ci])
                ci += 1
            else:
                out.append(distractors[di])
                di += 1
        return out

    # ------------------------------------------------------------------ sampling
    def sample(self, salt: int = 0) -> BindingInstance:
        """Draw one instance."""
        rng = self._rng(salt)
        chain = self._make_chain(rng)
        distractors = self._make_distractors(rng)
        statements = tuple(self._interleave(chain, distractors, rng))
        query = self._chain_vars[-1]
        answer = reference_solve_statements(statements, query)
        return BindingInstance(
            group_name=self.group_name,
            variables=self.variables,
            values=self.values,
            statements=statements,
            query=query,
            answer=answer,
            chain_depth=self.chain_depth,
            n_distractors=self.n_distractors,
            seed=self.seed + salt,
            metadata={"generator": "BindingGenerator", "salt": salt},
        )

    def sample_many(self, k: int) -> list[BindingInstance]:
        """Draw ``k`` distinct-by-seed instances."""
        return [self.sample(salt=i) for i in range(k)]
