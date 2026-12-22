"""Decoding and static analysis for gauge-register programs.

Two tools live here:

* :func:`majority_answer` — self-consistency decoding over several independent
  compilations (the practical guard against LLM compile errors);
* :func:`analyze_definedness` — a static dry-run that flags reads of unbound
  sites, which is the most common semantic compilation error for binding tasks.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from ..groups.core import Element, FiniteGroup
from .ir import OpKind, Program

__all__ = ["analyze_definedness", "answer_distribution", "majority_answer"]


def answer_distribution(answers: Iterable[Element | None]) -> Counter:
    """Count observed answers."""
    return Counter(answers)


def majority_answer(answers: Iterable[Element | None]) -> tuple[Element | None, float]:
    """Return the modal answer and the fraction of runs that agree with it.

    Ties are broken deterministically by the answer's natural ordering.
    """
    counts = answer_distribution(answers)
    if not counts:
        return None, 0.0
    total = sum(counts.values())
    best_count = max(counts.values())
    tied = sorted((a for a, c in counts.items() if c == best_count), key=lambda a: (a is None, a))
    winner = tied[0]
    return winner, best_count / total


def analyze_definedness(
    program: Program,
    group: FiniteGroup,
    initially_bound: Iterable[int] = (),
) -> list[str]:
    """Dry-run the program tracking which sites hold a value; report bad reads.

    A site is "bound" iff it holds a non-identity charge.  Braiding permutes
    sites (and conjugates charges, which preserves the bound/unbound status),
    ``SET`` binds a non-identity value or unbinds with the identity, ``RESET``
    unbinds, and ``ALIAS`` propagates boundness.  Reading an unbound source is
    almost always a semantic error, so it is reported as a problem string.
    """
    bound: set[int] = set(initially_bound)
    problems: list[str] = []

    def _site(x: int) -> int:
        return x

    for step, op in enumerate(program.ops):
        if op.kind is OpKind.SET:
            site, elem = op.args
            if elem == group.identity_index:
                bound.discard(_site(site))
            else:
                bound.add(_site(site))
        elif op.kind is OpKind.RESET:
            bound.discard(_site(op.args[0]))
        elif op.kind is OpKind.ALIAS:
            dst, src = op.args
            if src not in bound:
                problems.append(f"step {step}: ALIAS reads unbound site {src}")
            if src in bound:
                bound.add(dst)
            else:
                bound.discard(dst)
        elif op.kind is OpKind.BRAID or op.kind is OpKind.BRAID_INV:
            i = op.args[0]
            left, right = i in bound, i + 1 in bound
            bound.discard(i)
            bound.discard(i + 1)
            if right:
                bound.add(i)
            if left:
                bound.add(i + 1)
        elif op.kind is OpKind.MOVE:
            dst, src = op.args
            # MOVE is a braid word; boundness travels with the strands, so the
            # set is permuted by the same adjacent transpositions.
            gens = range(src - 1, dst - 1, -1) if dst < src else range(src, dst)
            for i in gens:
                left, right = i in bound, i + 1 in bound
                bound.discard(i)
                bound.discard(i + 1)
                if right:
                    bound.add(i)
                if left:
                    bound.add(i + 1)
        else:  # pragma: no cover - exhaustive enum
            problems.append(f"step {step}: unknown opcode {op.kind!r}")
    return problems
