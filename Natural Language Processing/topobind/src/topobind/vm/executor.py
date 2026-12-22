"""Exact interpreter for gauge-register programs.

The executor is deliberately small and boring: one loop, no approximation, no
floating point.  That is the point — a 10^6-step program means 10^6 exact group
multiplications and nothing else, which is why length extrapolation is
architectural rather than learned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..errors import ExecutionError, TopoBindError
from ..groups.core import Element, FiniteGroup
from ..groups.families import get_group
from .certificate import Certificate, LedgerEntry
from .ir import Op, OpKind, Program, is_physical, move_generators_inverse
from .register import GaugeRegister, GaugeState

__all__ = [
    "ExecutionResult",
    "apply_op",
    "execute",
    "execute_reversible",
    "invert_ops",
    "replay",
]


@dataclass
class ExecutionResult:
    """Outcome of one exact execution."""

    answer: Element | None
    final_state: GaugeState
    final_word: tuple[Element, ...]
    certificate: Certificate
    answer_site: int
    ok: bool
    error: str | None = None
    trace: tuple[GaugeState, ...] | None = field(default=None, repr=False)

    def summary(self) -> str:
        """One-line human summary."""
        ans = "None" if self.answer is None else str(self.answer)
        status = "ok" if self.ok else f"error={self.error}"
        return f"ExecutionResult(answer={ans}, {status}, {self.certificate.summary()})"

    def to_json(self, group: FiniteGroup | None = None) -> dict[str, Any]:
        """JSON-compatible result (certificate serialised with its ledger)."""
        grp = group or get_group(self.certificate.group_name)
        out: dict[str, Any] = {
            "ok": self.ok,
            "error": self.error,
            "answer": None if self.answer is None else list(grp.to_json(self.answer)),
            "answer_site": self.answer_site,
            "final_word": [list(grp.to_json(e)) for e in self.final_word],
            "final_state": self.final_state.to_json(grp),
            "certificate": self.certificate.to_json(grp),
        }
        return out


def apply_op(register: GaugeRegister, op: Op, group: FiniteGroup) -> None:
    """Apply a single instruction to a live register."""
    kind = op.kind
    if kind is OpKind.SET:
        site, elem = op.args
        register.set_site(site, group.element_at(elem))
    elif kind is OpKind.ALIAS:
        dst, src = op.args
        register.alias(dst, src)
    elif kind is OpKind.RESET:
        register.reset(op.args[0])
    elif kind is OpKind.BRAID:
        register.braid(op.args[0])
    elif kind is OpKind.BRAID_INV:
        register.braid_inverse(op.args[0])
    elif kind is OpKind.MOVE:
        register.move(op.args[0], op.args[1])
    else:  # pragma: no cover - exhaustive enum
        raise ExecutionError(f"unknown opcode {kind!r}")


def _initial_register(program: Program, group: FiniteGroup) -> GaugeRegister:
    """Build the register described by the program header."""
    charges: tuple[Element, ...] | None = None
    if program.initial_charges:
        charges = tuple(group.element_at(i) for i in program.initial_charges)
    return GaugeRegister.initial(group, program.n_sites, charges)


def replay(
    register: GaugeRegister,
    ops: tuple[Op, ...],
    group: FiniteGroup,
) -> GaugeRegister:
    """Apply ``ops`` in order to an existing register and return it."""
    for op in ops:
        apply_op(register, op, group)
    return register


def invert_ops(program: Program, group: FiniteGroup) -> tuple[Op, ...]:
    """Compute a concrete inverse instruction sequence for ``program``.

    ``SET``/``ALIAS``/``RESET`` are position-dependent, so the inverse must be
    derived by replaying the program: this is exactly why the interpreter is
    *reversible data*, not just a function.
    """
    register = _initial_register(program, group)
    blocks: list[tuple[Op, ...]] = []
    for op in program.ops:
        block: list[Op] = []
        if op.kind is OpKind.SET:
            site = op.args[0]
            old = register.word[site]
            block.append(Op(OpKind.SET, (site, group.index_of(old))))
        elif op.kind is OpKind.ALIAS:
            dst = op.args[0]
            old = register.word[dst]
            block.append(Op(OpKind.SET, (dst, group.index_of(old))))
        elif op.kind is OpKind.RESET:
            site = op.args[0]
            old = register.word[site]
            block.append(Op(OpKind.SET, (site, group.index_of(old))))
        elif op.kind is OpKind.BRAID:
            block.append(Op(OpKind.BRAID_INV, (op.args[0],)))
        elif op.kind is OpKind.BRAID_INV:
            block.append(Op(OpKind.BRAID, (op.args[0],)))
        elif op.kind is OpKind.MOVE:
            dst, src = op.args
            for gen in move_generators_inverse(dst, src, program.n_sites):
                block.append(Op(OpKind.BRAID_INV, (gen,)))
        else:  # pragma: no cover - exhaustive enum
            raise ExecutionError(f"cannot invert opcode {op.kind!r}")
        blocks.append(tuple(block))
        apply_op(register, op, group)
    # Reverse the order of blocks, preserving each block's internal order.
    return tuple(op for block in reversed(blocks) for op in block)


def execute(
    program: Program,
    group: FiniteGroup | None = None,
    *,
    collect_trace: bool = False,
    collect_ledger: bool = False,
    verify_reversible: bool = False,
) -> ExecutionResult:
    """Execute ``program`` exactly and return answer + certificate.

    Parameters
    ----------
    program:
        The instruction sequence (validated first).
    group:
        Group instance; inferred from ``program.group_name`` when omitted.
    collect_trace:
        Record the full state after every step (memory: ``O(n_sites * len(program))``).
    collect_ledger:
        Record a per-step conservation ledger in the certificate.
    verify_reversible:
        Additionally replay the concrete inverse program and assert that it
        restores the initial state exactly (a strong exactness proof).
    """
    grp = group or get_group(program.group_name)
    problems = list(program.validate(grp))
    if problems:
        cert = Certificate(
            group_name=program.group_name,
            n_sites=program.n_sites,
            initial_total=grp.identity,
            final_total=grp.identity,
            program_digest=program.digest(),
            n_ops=len(program),
            valid=False,
            problems=tuple(problems),
        ).seal()
        reg = _initial_register(program, grp)
        return ExecutionResult(
            answer=None,
            final_state=reg.snapshot(),
            final_word=reg.word,
            certificate=cert,
            answer_site=program.answer_site,
            ok=False,
            error="; ".join(problems),
        )

    reg = _initial_register(program, grp)
    initial_total = reg.total
    trace: list[GaugeState] | None = [] if collect_trace else None
    ledger: list[LedgerEntry] | None = [] if collect_ledger else None
    violations = 0
    try:
        for step, op in enumerate(program.ops):
            physical = is_physical(op.kind)
            need_totals = physical or ledger is not None
            before = reg.total if need_totals else grp.identity
            apply_op(reg, op, grp)
            if need_totals:
                after = reg.total
                conserved = before == after
            else:
                after = grp.identity
                conserved = True
            if physical and not conserved:
                violations += 1
            if ledger is not None:
                ledger.append(
                    LedgerEntry(
                        step=step,
                        kind=op.kind.value,
                        physical=is_physical(op.kind),
                        conserved=conserved,
                        total_before=before,
                        total_after=after,
                    )
                )
            if trace is not None:
                trace.append(reg.snapshot())
    except TopoBindError as exc:
        cert = Certificate(
            group_name=grp.name,
            n_sites=program.n_sites,
            initial_total=initial_total,
            final_total=reg.total,
            program_digest=program.digest(),
            n_ops=len(program),
            physical_violations=violations,
            valid=False,
            problems=(f"execution error: {exc}",),
        ).seal()
        return ExecutionResult(
            answer=None,
            final_state=reg.snapshot(),
            final_word=reg.word,
            certificate=cert,
            answer_site=program.answer_site,
            ok=False,
            error=str(exc),
        )

    final_state = reg.snapshot()
    answer = final_state.word[program.answer_site]
    cert = Certificate(
        group_name=grp.name,
        n_sites=program.n_sites,
        initial_total=initial_total,
        final_total=final_state.total(grp),
        program_digest=program.digest(),
        n_ops=len(program),
        physical_violations=violations,
        valid=violations == 0,
        problems=() if violations == 0 else (f"{violations} conservation violation(s)",),
        ledger=tuple(ledger) if ledger is not None else None,
    ).seal()

    if verify_reversible:
        reversible = _check_reversible(program, grp, final_state)
        cert.reversible = reversible
        if not reversible:
            cert.valid = False
            cert.problems = cert.problems + ("inverse replay did not restore the initial state",)
        cert.seal()

    return ExecutionResult(
        answer=answer,
        final_state=final_state,
        final_word=final_state.word,
        certificate=cert,
        answer_site=program.answer_site,
        ok=cert.valid,
        error=None if cert.valid else "; ".join(cert.problems),
        trace=tuple(trace) if trace is not None else None,
    )


def _check_reversible(program: Program, group: FiniteGroup, final_state: GaugeState) -> bool:
    """Replay the concrete inverse program and compare with the initial state."""
    initial = _initial_register(program, group).snapshot()
    inverse = invert_ops(program, group)
    register = GaugeRegister.from_snapshot(group, final_state)
    replay(register, inverse, group)
    back = register.snapshot()
    return back.word == initial.word and back.reservoir == initial.reservoir


def execute_reversible(program: Program, group: FiniteGroup | None = None) -> ExecutionResult:
    """Convenience wrapper: execute with reversibility proof enabled."""
    return execute(program, group, verify_reversible=True)
