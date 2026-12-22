#!/usr/bin/env python
"""Measure engine throughput on pre-built instruction programs.

This isolates the executor from benchmark-instance generation (which dominates
wall-clock in the million-statement run because it materialises Python objects).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

from topobind.groups import get_group
from topobind.tasks.binding import BindingInstance, Statement, reference_solve_statements
from topobind.vm import Op, OpKind, Program, execute, read_binding_answer

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results"
GROUP = "S3"
N_SITES = 8
DECOY = 7  # a site outside the query's dependency cone


def build_program(n_ops: int) -> tuple[Program, str]:
    """Build a binding program with ``n_ops`` total instructions.

    The chain is a real 4-statement binding; the remaining instructions are
    decoy ``SET`` operations on a site outside the dependency cone, which is
    semantically identical to a distractor statement.
    """
    group = get_group(GROUP)
    variables = tuple(f"x{i}" for i in range(N_SITES))
    chain = [
        Statement("assign", "x0", value="b"),
        Statement("alias", "x1", source="x0"),
        Statement("alias", "x2", source="x1"),
        Statement("alias", "x3", source="x2"),
    ]
    sites = {name: i for i, name in enumerate(variables)}
    ops: list[Op] = []
    chain_ops = [
        Op(OpKind.SET, (sites["x0"], group.index_of(_elem(group, "b")))),
        Op(OpKind.ALIAS, (sites["x1"], sites["x0"])),
        Op(OpKind.ALIAS, (sites["x2"], sites["x1"])),
        Op(OpKind.ALIAS, (sites["x3"], sites["x2"])),
    ]
    filler = n_ops - len(chain_ops)
    for k in range(filler):
        ops.append(Op(OpKind.SET, (DECOY, (k * 7) % len(group))))
    # interleave the chain near the end so the answer is still correct
    ops.extend(chain_ops)
    program = Program(
        group_name=GROUP,
        n_sites=N_SITES,
        ops=tuple(ops),
        answer_site=sites["x3"],
    )
    program.require_valid(group)
    expected = reference_solve_statements(chain, "x3")
    return program, expected


def _elem(group, name: str):
    from topobind.tasks.binding import value_to_element

    return value_to_element(group, name)


def main() -> int:
    """Entry point."""
    results: dict[str, object] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "group": GROUP,
        "n_sites": N_SITES,
        "measurements": [],
    }
    for n_ops in (10_000, 100_000, 1_000_000):
        program, expected = build_program(n_ops)
        group = get_group(GROUP)
        start = time.perf_counter()
        result = execute(program)
        elapsed = time.perf_counter() - start
        read = read_binding_answer(
            result,
            BindingInstance(
                group_name=GROUP,
                variables=tuple(f"x{i}" for i in range(N_SITES)),
                values=tuple("abcde"),
                statements=(),
                query="x3",
                answer=expected,
            ),
            group,
        )
        row = {
            "n_ops": n_ops,
            "seconds": round(elapsed, 3),
            "ops_per_second": round(n_ops / elapsed, 1),
            "ok": bool(result.ok),
            "answer_correct": read == expected,
        }
        results["measurements"].append(row)
        print(json.dumps(row))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "throughput.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[topobind] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    raise SystemExit(main())
