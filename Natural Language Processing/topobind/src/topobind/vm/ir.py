"""Instruction set architecture (IR) for the Braided Gauge Register.

A *program* is a small, JSON-serialisable sequence of operations over a fixed
number of sites.  Everything is integer-valued: group elements are referenced by
their index in :attr:`FiniteGroup.elements`, so a program is portable and can be
diffed, hashed and audited without any group object in scope.

Operations
----------
``SET(site, element)``
    Materialise a binding: site ``site`` becomes ``element``.  The reservoir is
    rebalanced by the exact ledger formula (see :mod:`topobind.vm.register`).
``ALIAS(dst, src)``
    Semantic copy: ``site[dst] <- site[src]`` through the ledger.
``RESET(site)``
    Set a site back to the identity (``= ALIAS`` from a fresh ancilla).
``BRAID(i)``
    Physical operation: strands ``i`` and ``i+1`` cross with Aharonov–Bohm
    conjugation ``(a, b) -> (b, b^-1 a b)``.  Exactly conserves the total charge.
``MOVE(dst, src)``
    Adjacent-braid transport of ``src`` towards ``dst`` (a genuine braid word,
    recorded exactly; see :func:`move_generators`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..errors import ProgramError
from ..groups.core import FiniteGroup

IR_VERSION = 1


class OpKind(str, Enum):
    """The closed instruction set of the gauge register."""

    SET = "set"
    ALIAS = "alias"
    RESET = "reset"
    BRAID = "braid"
    BRAID_INV = "braid_inv"
    MOVE = "move"


_PHYSICAL = frozenset({OpKind.BRAID, OpKind.BRAID_INV, OpKind.MOVE})


def is_physical(kind: OpKind) -> bool:
    """``True`` iff the operation must exactly conserve the total charge."""
    return kind in _PHYSICAL


@dataclass(frozen=True)
class Op:
    """One instruction.  ``args`` are non-negative integers (indices)."""

    kind: OpKind
    args: tuple[int, ...]

    def __post_init__(self) -> None:
        args = self.args
        if isinstance(args, int):  # tolerate Op(kind, 3) as shorthand for Op(kind, (3,))
            args = (args,)
        object.__setattr__(self, "args", tuple(int(a) for a in args))

    @property
    def arity(self) -> int:
        """Expected number of arguments for this opcode."""
        return {
            OpKind.SET: 2,
            OpKind.ALIAS: 2,
            OpKind.RESET: 1,
            OpKind.BRAID: 1,
            OpKind.BRAID_INV: 1,
            OpKind.MOVE: 2,
        }[self.kind]

    def to_json(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dictionary."""
        return {"op": self.kind.value, "args": list(self.args)}

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> Op:
        """Deserialise an :class:`Op` from its JSON form."""
        try:
            return cls(OpKind(obj["op"]), tuple(int(a) for a in obj["args"]))
        except (KeyError, ValueError) as exc:
            raise ProgramError(f"malformed operation: {obj!r}") from exc

    def describe(self, group: FiniteGroup | None = None) -> str:
        """Human-readable rendering (resolves element indices when a group is given)."""
        if self.kind is OpKind.SET and group is not None:
            return f"SET({self.args[0]}, {group.element_at(self.args[1])})"
        if self.kind is OpKind.ALIAS:
            return f"ALIAS({self.args[0]} <- {self.args[1]})"
        if self.kind is OpKind.BRAID:
            return f"BRAID({self.args[0]})"
        if self.kind is OpKind.BRAID_INV:
            return f"BRAID_INV({self.args[0]})"
        if self.kind is OpKind.MOVE:
            return f"MOVE({self.args[0]} <- {self.args[1]})"
        return f"{self.kind.value.upper()}({', '.join(map(str, self.args))})"


def move_generators(dst: int, src: int, n_sites: int) -> tuple[int, ...]:
    """The adjacent-braid sequence implementing ``MOVE(dst, src)``.

    Moving a charge *left* (``dst < src``) transports it exactly and conjugates
    the charges it crosses; moving it *right* applies the mirrored word.  Both
    are genuine braid words, so :func:`is_physical` operations conserve the
    total charge exactly.
    """
    if not (0 <= dst < n_sites and 0 <= src < n_sites):
        raise ProgramError(f"MOVE sites out of range for n_sites={n_sites}")
    if dst == src:
        return ()
    if dst < src:
        return tuple(range(src - 1, dst - 1, -1))
    return tuple(range(src, dst))


def move_generators_inverse(dst: int, src: int, n_sites: int) -> tuple[int, ...]:
    """Adjacent-braid sequence implementing the inverse of ``MOVE(dst, src)``.

    Applying :func:`move_generators` with every generator inverted and in reverse
    order undoes the transport exactly.
    """
    gens = move_generators(dst, src, n_sites)
    return tuple(reversed(gens))


@dataclass
class Program:
    """A complete, executable instruction sequence.

    ``initial_charges`` are element *indices* (one per site); an empty tuple means
    "all sites start in the vacuum".  ``answer_site`` is the site whose charge is
    reported as the program's answer (tasks such as ``protected`` may ignore it).
    """

    group_name: str
    n_sites: int
    ops: tuple[Op, ...]
    answer_site: int = 0
    initial_charges: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ops = tuple(self.ops)
        self.initial_charges = tuple(int(x) for x in self.initial_charges)
        self.n_sites = int(self.n_sites)
        self.answer_site = int(self.answer_site)

    # ------------------------------------------------------------------ validation
    def validate(self, group: FiniteGroup | None = None) -> list[str]:
        """Return a list of structural problems (empty when the program is well-formed)."""
        problems: list[str] = []
        if group is not None and group.name != self.group_name:
            problems.append(f"group mismatch: program={self.group_name!r} group={group.name!r}")
        n = self.n_sites
        if n < 1:
            problems.append("n_sites must be >= 1")
        if not (0 <= self.answer_site < max(n, 1)):
            problems.append(f"answer_site {self.answer_site} out of range")
        if self.initial_charges:
            if len(self.initial_charges) != n:
                problems.append(
                    f"initial_charges has length {len(self.initial_charges)}, expected {n}"
                )
            order = len(group) if group is not None else None
            if order is not None:
                for k, idx in enumerate(self.initial_charges):
                    if not 0 <= idx < order:
                        problems.append(f"initial charge {idx} at site {k} out of range")
        for step, op in enumerate(self.ops):
            if len(op.args) != op.arity:
                problems.append(f"op {step} ({op.kind.value}) expects {op.arity} args")
                continue
            if op.kind is OpKind.BRAID or op.kind is OpKind.BRAID_INV:
                if not (0 <= op.args[0] < n - 1):
                    problems.append(f"op {step}: {op.kind.value} index {op.args[0]} out of range")
            elif op.kind is OpKind.SET:
                site, elem = op.args
                if not (0 <= site < n):
                    problems.append(f"op {step}: SET site {site} out of range")
                if group is not None and not (0 <= elem < len(group)):
                    problems.append(f"op {step}: element index {elem} out of range")
            elif op.kind is OpKind.RESET:
                if not (0 <= op.args[0] < n):
                    problems.append(f"op {step}: RESET site {op.args[0]} out of range")
            elif op.kind is OpKind.ALIAS or op.kind is OpKind.MOVE:
                for name, site in zip(("dst", "src"), op.args):
                    if not (0 <= site < n):
                        problems.append(f"op {step}: {name} site {site} out of range")
        return problems

    def require_valid(self, group: FiniteGroup | None = None) -> None:
        """Validate and raise :class:`ProgramError` on the first problem."""
        problems = self.validate(group)
        if problems:
            raise ProgramError("; ".join(problems))

    # ------------------------------------------------------------------ normal form
    def canonical(self, group: FiniteGroup | None = None) -> Program:
        """Deterministic normal form: ``MOVE``/``RESET`` are expanded to primitives."""
        out: list[Op] = []
        for op in self.ops:
            if op.kind is OpKind.MOVE:
                for i in move_generators(op.args[0], op.args[1], self.n_sites):
                    out.append(Op(OpKind.BRAID, (i,)))
            elif op.kind is OpKind.RESET:
                ident = group.identity_index if group is not None else 0
                out.append(Op(OpKind.SET, (op.args[0], ident)))
            else:
                out.append(op)
        return Program(
            group_name=self.group_name,
            n_sites=self.n_sites,
            ops=tuple(out),
            answer_site=self.answer_site,
            initial_charges=self.initial_charges,
            metadata=dict(self.metadata),
        )

    # ------------------------------------------------------------------ serialisation
    def to_json(self) -> dict[str, Any]:
        """Serialise the program to a JSON-compatible dictionary."""
        return {
            "topobind_ir": IR_VERSION,
            "group": self.group_name,
            "n_sites": self.n_sites,
            "answer_site": self.answer_site,
            "initial_charges": list(self.initial_charges),
            "ops": [op.to_json() for op in self.ops],
            "metadata": self.metadata,
        }

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> Program:
        """Deserialise a program from its JSON form."""
        version = obj.get("topobind_ir", IR_VERSION)
        if version != IR_VERSION:
            raise ProgramError(f"unsupported IR version {version!r} (expected {IR_VERSION})")
        try:
            return cls(
                group_name=str(obj["group"]),
                n_sites=int(obj["n_sites"]),
                ops=tuple(Op.from_json(o) for o in obj["ops"]),
                answer_site=int(obj.get("answer_site", 0)),
                initial_charges=tuple(int(x) for x in obj.get("initial_charges", ())),
                metadata=dict(obj.get("metadata") or {}),
            )
        except KeyError as exc:
            raise ProgramError(f"malformed program: missing {exc}") from exc

    def digest(self) -> str:
        """Stable content hash (used by certificates and caches)."""
        payload = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    # ------------------------------------------------------------------ helpers
    def with_metadata(self, **kwargs: Any) -> Program:
        """Return a copy with extra metadata entries."""
        meta = dict(self.metadata)
        meta.update(kwargs)
        return Program(
            group_name=self.group_name,
            n_sites=self.n_sites,
            ops=self.ops,
            answer_site=self.answer_site,
            initial_charges=self.initial_charges,
            metadata=meta,
        )

    def __len__(self) -> int:
        return len(self.ops)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Program({self.group_name}, n={self.n_sites}, ops={len(self.ops)})"


def program_from_ops(
    group: FiniteGroup,
    ops: Sequence[Op],
    *,
    n_sites: int,
    answer_site: int = 0,
    initial_charges: Sequence[int] = (),
    metadata: dict[str, Any] | None = None,
) -> Program:
    """Convenience constructor that validates immediately."""
    program = Program(
        group_name=group.name,
        n_sites=n_sites,
        ops=tuple(ops),
        answer_site=answer_site,
        initial_charges=tuple(initial_charges),
        metadata=dict(metadata or {}),
    )
    program.require_valid(group)
    return program
