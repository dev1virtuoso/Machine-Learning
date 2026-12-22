"""Reference compilers: task instances -> gauge-register programs.

These compilers are *deterministic* and are the ground-truth "semantic compiler"
used to isolate engine properties from LLM compilation quality.  The Qwen-based
compiler in :mod:`topobind.llm` targets the same high-level statement DSL and is
validated against these programs.
"""

from __future__ import annotations

import random
from typing import Any

from ..errors import ProgramError, TaskError
from ..groups.core import FiniteGroup
from ..groups.families import get_group
from .ir import Op, OpKind, Program, program_from_ops
from .register import GaugeRegister

__all__ = [
    "compile_binding",
    "compile_instance",
    "compile_protected",
    "read_binding_answer",
]


def _site_map(variables: tuple[str, ...]) -> dict[str, int]:
    return {name: i for i, name in enumerate(variables)}


def compile_binding(
    instance: Any,
    group: FiniteGroup | None = None,
    *,
    scramble: int = 0,
    rng: random.Random | None = None,
) -> Program:
    """Compile a :class:`~topobind.tasks.binding.BindingInstance` to a program.

    ``assign``/``overwrite`` become ``SET``; ``alias`` becomes ``ALIAS``.
    ``scramble`` appends a random braid word followed by its exact inverse: a
    topological loop that must leave the answer unchanged (used by the
    invariance experiments).
    """
    from ..tasks.binding import value_to_element

    if getattr(instance, "task", "binding") != "binding":
        raise TaskError(f"expected a binding instance, got task={instance.task!r}")
    grp = group or get_group(instance.group_name)
    if grp.name != instance.group_name:
        raise ProgramError(f"group mismatch: {grp.name} vs {instance.group_name}")
    sites = _site_map(instance.variables)
    for s in instance.statements:
        if s.target not in sites:
            raise TaskError(f"statement targets unknown variable {s.target!r}")
        if s.kind == "alias" and (s.source is None or s.source not in sites):
            raise TaskError(f"alias reads unknown variable {s.source!r}")
    ops: list[Op] = []
    for s in instance.statements:
        target = sites[s.target]
        if s.kind == "alias":
            assert s.source is not None
            ops.append(Op(OpKind.ALIAS, (target, sites[s.source])))
        else:
            assert s.value is not None
            ops.append(Op(OpKind.SET, (target, grp.index_of(value_to_element(grp, s.value)))))
    if scramble > 0:
        r = rng or random.Random(hash(instance.seed) & 0xFFFF)
        word = [r.randrange(instance.n_sites - 1) for _ in range(scramble)]
        ops.extend(Op(OpKind.BRAID, (i,)) for i in word)
        ops.extend(Op(OpKind.BRAID_INV, (i,)) for i in reversed(word))
    program = program_from_ops(
        grp,
        ops,
        n_sites=instance.n_sites,
        answer_site=sites[instance.query],
        metadata={
            "task": "binding",
            "seed": instance.seed,
            "chain_depth": instance.chain_depth,
            "n_distractors": instance.n_distractors,
            "scramble": scramble,
            "n_statements": instance.length,
        },
    )
    return program


def compile_protected(instance: Any, group: FiniteGroup | None = None) -> Program:
    """Compile a :class:`~topobind.tasks.protected.ProtectedInstance` to a program.

    The initial charges are part of the program header; every token is a physical
    braid generator, so the whole program conserves the total charge and the
    certificate's conservation claim is meaningful.
    """
    if getattr(instance, "task", None) != "protected":
        raise TaskError(f"expected a protected instance, got task={instance.task!r}")
    grp = group or get_group(instance.group_name)
    if len(instance.initial_charges) != instance.n_sites:
        raise TaskError("initial_charges length must equal n_sites")
    ops = [Op(OpKind.BRAID, (int(t),)) for t in instance.tokens]
    return program_from_ops(
        grp,
        ops,
        n_sites=instance.n_sites,
        answer_site=0,
        initial_charges=instance.initial_charges,
        metadata={
            "task": "protected",
            "seed": instance.seed,
            "n_braids": len(instance.tokens),
        },
    )


def compile_instance(instance: Any, group: FiniteGroup | None = None) -> Program:
    """Dispatch on ``instance.task``."""
    task = getattr(instance, "task", None)
    if task == "binding":
        return compile_binding(instance, group)
    if task == "protected":
        return compile_protected(instance, group)
    raise TaskError(f"unknown task {task!r}")


def read_binding_answer(result: Any, instance: Any, group: FiniteGroup | None = None) -> str:
    """Decode the element at the answer site back into a value name."""
    from ..tasks.binding import element_to_value

    grp = group or get_group(instance.group_name)
    if result.answer is None:
        return "unbound"
    value = element_to_value(grp, result.answer)
    return "unbound" if value is None else value


def dry_run_state(program: Program, group: FiniteGroup) -> GaugeRegister:
    """Execute a program without recording anything (useful for compilers)."""
    from .executor import replay

    charges = (
        tuple(group.element_at(i) for i in program.initial_charges)
        if program.initial_charges
        else None
    )
    register = GaugeRegister.initial(group, program.n_sites, charges)
    return replay(register, program.ops, group)
