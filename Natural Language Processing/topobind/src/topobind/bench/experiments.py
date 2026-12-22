"""Reproducible side experiments: protection, readout radius, verification value."""

from __future__ import annotations

import random
from typing import Any

from ..groups import get_group
from ..tasks import BindingGenerator, ProtectedGenerator
from ..tasks.binding import Statement, reference_solve_statements
from ..tasks.noise import SemanticCodebook, apply_token_noise
from ..vm import (
    analyze_definedness,
    compile_binding,
    execute,
    read_binding_answer,
)


def protection_experiment(
    group_name: str = "S3",
    n_sites: int = 6,
    length: int = 8,
    n_instances: int = 120,
    n_perturbations: int = 20,
    perturbation_length: int = 12,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure braiding invariance of the protected-task readout.

    For each instance we append random braid words (topological deformations) and
    record whether the gauge-invariant answer changed, and whether the *local*
    charge word changed.  A topological readout should have
    ``P(invariant changes) = 0`` while ``P(local state changes) > 0``.
    """
    gen = ProtectedGenerator(group_name, n_sites=n_sites, length=length, seed=seed)
    group = get_group(group_name)
    rng = random.Random(seed)
    invariant_changes = 0
    local_changes = 0
    trials = 0
    for salt in range(n_instances):
        inst = gen.sample(salt)
        base = inst.answer
        base_word = _final_word(inst, group)
        for _ in range(n_perturbations):
            extra = tuple(rng.randrange(n_sites - 1) for _ in range(perturbation_length))
            longer = inst.with_tokens(inst.tokens + extra)
            trials += 1
            if longer.answer != base:
                invariant_changes += 1
            if _final_word(longer, group) != base_word:
                local_changes += 1
    return {
        "experiment": "protection",
        "group": group_name,
        "n_sites": n_sites,
        "trials": trials,
        "p_invariant_changes_under_braiding": invariant_changes / max(1, trials),
        "p_local_state_changes_under_braiding": local_changes / max(1, trials),
        "note": (
            "Braid-group words are topological deformations: they change the local "
            "charge configuration but not the gauge-invariant readout."
        ),
    }


def _final_word(instance: Any, group: Any) -> tuple:
    from ..tasks.protected import final_word

    return final_word(instance)


def readout_radius_experiment(
    group_name: str = "S3",
    n_instances: int = 120,
    chain_depth: int = 3,
    n_distractors: int = 16,
    sigmas: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8),
    dim: int = 16,
    trials: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Accuracy of the exact pipeline under *continuous* semantic perturbation.

    The continuous perturbation is modelled at the readout boundary: symbol
    vectors are perturbed by Gaussian noise of scale ``sigma`` and quantised to
    the nearest codeword.  The per-symbol flip probability ``p(sigma)`` is
    measured by Monte Carlo, then applied as the token-noise channel.  The
    resulting accuracy-vs-sigma curve exposes the *locally constant* readout: a
    plateau followed by a sharp transition at the Voronoi radius.
    """
    gen = BindingGenerator(
        group_name, n_vars=8, chain_depth=chain_depth, n_distractors=n_distractors, seed=seed
    )
    instances = gen.sample_many(n_instances)
    symbols = tuple(sorted({t for inst in instances for t in inst.render_tokens()}))
    book = SemanticCodebook(symbols, dim=dim, seed=seed)
    group = get_group(group_name)

    curve: list[dict[str, float]] = []
    for sigma in sigmas:
        p_flip = book.flip_probability(sigma, trials=trials, seed=seed)
        correct = []
        for i, inst in enumerate(instances):
            rng = random.Random(seed * 31 + i)
            # the measured per-symbol read error is applied through the same
            # type-aware token channel used by the benchmark runner
            noisy = apply_token_noise(inst, p_flip, rng)
            result = execute(compile_binding(noisy, group))
            got = read_binding_answer(result, noisy, group)
            correct.append(bool(result.ok) and got == inst.answer)
        curve.append(
            {
                "sigma": float(sigma),
                "p_flip": float(p_flip),
                "accuracy": float(sum(correct) / max(1, len(correct))),
            }
        )
    plateau = max((row["sigma"] for row in curve if row["p_flip"] == 0.0), default=0.0)
    return {
        "experiment": "readout_radius",
        "group": group_name,
        "n_instances": n_instances,
        "symbols": list(symbols),
        "guaranteed_radius": book.minimum_clearance(),
        "measured_plateau_sigma": plateau,
        "curve": curve,
        "note": (
            "The quantiser is locally constant: below the Voronoi clearance the "
            "symbol read-out is exactly unchanged, so accuracy stays at 100% "
            "until the measured plateau edge."
        ),
    }



def _mutations(instance: Any, rng: random.Random) -> dict[str, Any]:
    """Produce semantically corrupted variants of a binding instance."""
    stmts = list(instance.statements)
    out: dict[str, Any] = {}
    # 1. drop a statement (the classic LLM omission)
    drop_idx = rng.randrange(len(stmts))
    dropped = tuple(s for i, s in enumerate(stmts) if i != drop_idx)
    out["drop_statement"] = dropped
    # 2. swap a target variable (misread binding site)
    idx = rng.randrange(len(stmts))
    mutated = list(stmts)
    other = rng.choice([v for v in instance.variables if v != mutated[idx].target])
    mutated[idx] = Statement(
        mutated[idx].kind,
        other,
        source=mutated[idx].source,
        value=mutated[idx].value,
        is_distractor=mutated[idx].is_distractor,
    )
    out["wrong_target"] = tuple(mutated)
    # 3. alias from an unbound variable (reading a non-existent binding)
    idx = rng.randrange(len(stmts))
    mutated = list(stmts)
    mutated[idx] = Statement("alias", mutated[idx].target, source="_unbound_")
    out["unbound_alias"] = tuple(mutated)
    return out


def verification_value_experiment(
    group_name: str = "S3",
    n_instances: int = 150,
    seed: int = 0,
) -> dict[str, Any]:
    """How often do structural + definedness checks detect injected compile errors?

    Errors are injected at the statement level (drop / wrong target / unbound
    alias).  A mutation is *detected* when validation, definedness analysis or
    execution reports a problem.  Note that ``wrong_target`` is often a
    well-formed but different program: a purely symbolic checker cannot detect
    semantic ambiguity without grounding, and we report that honestly.
    """
    gen = BindingGenerator(group_name, n_vars=8, chain_depth=3, n_distractors=6, seed=seed)
    group = get_group(group_name)
    rng = random.Random(seed)
    counts: dict[str, list[bool]] = {"drop_statement": [], "wrong_target": [], "unbound_alias": []}
    for salt in range(n_instances):
        inst = gen.sample(salt)
        for name, mutated in _mutations(inst, rng).items():
            from dataclasses import replace

            mutated_answer = reference_solve_statements(mutated, inst.query)
            if mutated_answer == inst.answer:
                # the mutation did not change the semantics: not an injected error
                continue
            try:
                variant = replace(inst, statements=mutated, answer=mutated_answer)
                program = compile_binding(variant, group)
            except Exception:
                counts[name].append(True)
                continue
            problems = list(program.validate(group))
            problems.extend(analyze_definedness(program, group))
            result = execute(program, group)
            detected = bool(problems) or not result.ok or not result.certificate.verify(program)
            counts[name].append(detected)
    return {
        "experiment": "verification_value",
        "group": group_name,
        "n_instances": n_instances,
        "n_semantic_errors": {name: len(flags) for name, flags in counts.items()},
        "detection_rate": {
            name: (sum(flags) / len(flags)) if flags else 0.0 for name, flags in counts.items()
        },
        "note": (
            "Structural checks cannot detect a well-formed program that encodes a "
            "different assignment; grounding or self-consistency is required there."
        ),
    }
