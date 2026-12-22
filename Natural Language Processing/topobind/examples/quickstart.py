#!/usr/bin/env python
"""TopoBind quickstart — the whole pipeline in ~30 lines, offline.

Run:
    python examples/quickstart.py
"""

from __future__ import annotations

from topobind.tasks import BindingGenerator, ProtectedGenerator
from topobind.tasks.protected import invariant_label
from topobind.vm import compile_binding, compile_protected, execute, read_binding_answer


def binding_demo() -> None:
    """Generate a binding problem, compile it to the gauge VM and verify the answer."""
    instance = BindingGenerator(
        "S3", n_vars=8, chain_depth=3, n_distractors=64, seed=7
    ).sample()
    print("=== variable binding ===")
    print(instance.render_text())
    print()

    program = compile_binding(instance)
    result = execute(program, collect_ledger=True, verify_reversible=True)
    answer = read_binding_answer(result, instance)

    print(f"compiled program : {len(program)} instructions")
    print(f"engine answer    : {answer}")
    print(f"reference answer : {instance.answer}")
    print(f"certificate      : {result.certificate.summary()}")
    print(f"reversible       : {result.certificate.reversible}")
    assert answer == instance.answer
    assert result.certificate.verify(program)


def braid_invariance_demo() -> None:
    """Show that braid deformations change the local state but not the invariant."""
    instance = ProtectedGenerator("S3", n_sites=6, length=10, seed=3).sample()
    group = ProtectedGenerator("S3").group
    before = execute(compile_protected(instance))
    baseline = invariant_label(before.final_word, group)
    longer = instance.with_tokens(instance.tokens + (1, 2, 3, 4, 1))
    after_result = execute(compile_protected(longer))
    after = invariant_label(after_result.final_word, group)
    print("=== topological invariance ===")
    print(f"invariant before braid perturbation : {baseline}")
    print(f"invariant after  braid perturbation : {after}")
    print(f"local state changed                 : {after_result.final_word != before.final_word}")
    assert baseline == after


if __name__ == "__main__":
    binding_demo()
    print()
    braid_invariance_demo()
    print("\nOK — every answer above was certified by exact replay.")
