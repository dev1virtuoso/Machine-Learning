"""Tests for the binding / protected task families and noise channels."""

from __future__ import annotations

import random

import pytest

from topobind.errors import NoiseError, TaskError
from topobind.groups import A4, S3, get_group
from topobind.tasks import (
    BindingGenerator,
    BindingInstance,
    NoiseConfig,
    ProtectedGenerator,
    SemanticCodebook,
    Statement,
    apply_statement_noise,
    apply_token_noise,
    class_multiset,
    codebook,
    element_to_value,
    estimate_noise_curve,
    final_word,
    invariant_label,
    parse_tokens,
    reference_solve,
    reference_solve_tokens,
    split,
    token_alternatives,
)
from topobind.tasks.binding import reference_solve_statements, value_to_element
from topobind.vm import compile_binding, compile_protected, execute, read_binding_answer


class TestBindingSemantics:
    def test_reference_interpreter(self) -> None:
        stmts = (
            Statement("assign", "x0", value="a"),
            Statement("alias", "x1", source="x0"),
            Statement("assign", "d0", value="b", is_distractor=True),
            Statement("alias", "x2", source="x1"),
        )
        assert reference_solve_statements(stmts, "x2") == "a"
        assert reference_solve_statements(stmts, "d0") == "b"
        assert reference_solve_statements(stmts, "x0") == "a"

    def test_alias_of_unbound_is_unbound(self) -> None:
        stmts = (Statement("alias", "x1", source="x0"),)
        assert reference_solve_statements(stmts, "x1") == "unbound"

    def test_statement_validation(self) -> None:
        with pytest.raises(TaskError):
            Statement("bogus", "x0", value="a")
        with pytest.raises(TaskError):
            Statement("alias", "x0")
        with pytest.raises(TaskError):
            Statement("assign", "x0")

    def test_codebook(self) -> None:
        assert len(codebook(S3)) == 5
        assert len(codebook(A4)) == 11
        for name in ("a", "b", "c"):
            assert element_to_value(S3, value_to_element(S3, name)) == name
        assert element_to_value(S3, S3.identity) is None
        with pytest.raises(TaskError):
            value_to_element(S3, "zz")


class TestBindingGenerator:
    def test_determinism(self) -> None:
        gen = BindingGenerator("S3", n_vars=8, chain_depth=3, n_distractors=5, seed=42)
        a, b = gen.sample(0), gen.sample(0)
        assert a.to_json() == b.to_json()
        c = gen.sample(1)
        assert a.to_json() != c.to_json()

    def test_structure(self) -> None:
        gen = BindingGenerator("S3", n_vars=8, chain_depth=4, n_distractors=10, seed=1)
        inst = gen.sample(0)
        assert inst.task == "binding"
        assert inst.n_sites == 8
        assert inst.length == 4 + 1 + 10
        assert sum(s.is_distractor for s in inst.statements) == 10
        assert inst.answer == reference_solve(inst)
        assert inst.answer in inst.values
        cone = inst.dependency_cone()
        assert inst.query in cone
        for s in inst.statements:
            if s.is_distractor:
                assert s.target not in cone

    def test_render_and_tokens(self) -> None:
        gen = BindingGenerator("A4", n_vars=7, chain_depth=2, n_distractors=2, seed=3)
        inst = gen.sample(0)
        text = inst.render_text()
        assert "Query:" in text
        tokens = inst.render_tokens()
        assert tokens[-2] == "QRY" and tokens[-1] == inst.query
        stmts, query = parse_tokens(tokens, inst.variables, inst.values)
        assert query == inst.query
        assert [s.to_json() | {"is_distractor": False} for s in stmts] == [
            s.to_json() | {"is_distractor": False} for s in inst.statements
        ]

    def test_json_roundtrip_recomputes_answer(self) -> None:
        gen = BindingGenerator("S3", n_vars=8, chain_depth=3, n_distractors=4, seed=5)
        inst = gen.sample(2)
        payload = inst.to_json()
        payload["answer"] = "tampered"
        clone = BindingInstance.from_json(payload)
        assert clone.answer == reference_solve(inst)

    def test_bad_sizes(self) -> None:
        with pytest.raises(TaskError):
            BindingGenerator("S3", n_vars=3, chain_depth=3)

    def test_split(self) -> None:
        items = list(range(20))
        train, val = split(items, frac=0.25, seed=9)
        assert len(val) == 5 and len(train) == 15
        assert sorted(train + val) == items


class TestBindingExecution:
    def test_engine_matches_reference_exactly(self) -> None:
        for name, n in (("S3", 400), ("A4", 120)):
            gen = BindingGenerator(name, n_vars=8, chain_depth=4, n_distractors=8, seed=11)
            for salt in range(n):
                inst = gen.sample(salt)
                result = execute(compile_binding(inst))
                assert result.ok, result.error
                assert read_binding_answer(result, inst) == inst.answer
                assert result.certificate.verify()

    def test_distractors_do_not_change_answer(self) -> None:
        for n_distractors in (0, 5, 50):
            gen = BindingGenerator("S3", n_vars=8, chain_depth=3, n_distractors=n_distractors, seed=2)
            inst = gen.sample(0)
            assert read_binding_answer(execute(compile_binding(inst)), inst) == inst.answer

    def test_scramble_loop_preserves_answer(self) -> None:
        gen = BindingGenerator("S3", n_vars=8, chain_depth=4, n_distractors=20, seed=7)
        inst = gen.sample(0)
        base = read_binding_answer(execute(compile_binding(inst)), inst)
        for seed in range(8):
            program = compile_binding(inst, scramble=64, rng=random.Random(seed))
            result = execute(program, verify_reversible=True)
            assert result.ok
            assert read_binding_answer(result, inst) == base
            assert result.certificate.reversible

    def test_long_sequence(self) -> None:
        gen = BindingGenerator("S3", n_vars=8, chain_depth=4, n_distractors=20_000, seed=8)
        inst = gen.sample(0)
        result = execute(compile_binding(inst))
        assert result.ok
        assert read_binding_answer(result, inst) == inst.answer
        assert result.certificate.n_ops == inst.length


class TestProtected:
    def test_reference_and_engine_agree(self) -> None:
        for name in ("S3", "A4"):
            gen = ProtectedGenerator(name, n_sites=6, length=15, seed=3)
            for salt in range(80):
                inst = gen.sample(salt)
                result = execute(compile_protected(inst))
                assert result.ok
                word = final_word(inst)
                assert invariant_label(word, get_group(name)) == inst.answer
                assert invariant_label(result.final_word, get_group(name)) == inst.answer
                assert result.certificate.physical_violations == 0
                # pure braiding must conserve the total charge
                assert result.certificate.initial_total == result.certificate.final_total

    def test_invariant_is_braiding_invariant(self) -> None:
        gen = ProtectedGenerator("S3", n_sites=6, length=6, seed=4)
        inst = gen.sample(0)
        baseline = inst.answer
        rng = random.Random(1)
        for _ in range(30):
            extra = tuple(rng.randrange(inst.n_sites - 1) for _ in range(20))
            longer = inst.with_tokens(inst.tokens + extra)
            assert longer.answer == baseline

    def test_local_state_is_not_invariant(self) -> None:
        """Braiding changes the local charge word (while preserving the invariant)."""
        gen = ProtectedGenerator("S3", n_sites=6, length=6, seed=5)
        inst = gen.sample(0)
        base_word = final_word(inst)
        changed = 0
        rng = random.Random(2)
        for _ in range(20):
            extra = tuple(rng.randrange(inst.n_sites - 1) for _ in range(10))
            longer = inst.with_tokens(inst.tokens + extra)
            if final_word(longer) != base_word:
                changed += 1
            assert invariant_label(final_word(longer), S3) == inst.answer
        assert changed >= 15

    def test_json_roundtrip(self) -> None:
        gen = ProtectedGenerator("A4", n_sites=5, length=9, seed=6)
        inst = gen.sample(1)
        from topobind.tasks import ProtectedInstance

        decoded = ProtectedInstance.from_json(inst.to_json())
        assert decoded.answer == inst.answer
        assert decoded.tokens == inst.tokens

    def test_bad_braid_token(self) -> None:
        with pytest.raises(TaskError):
            reference_solve_tokens("S3", (0, 1, 2), (5,))


class TestNoise:
    def test_zero_noise_is_identity(self) -> None:
        gen = BindingGenerator("S3", n_vars=8, chain_depth=3, n_distractors=5, seed=1)
        inst = gen.sample(0)
        rng = random.Random(0)
        assert apply_token_noise(inst, 0.0, rng).to_json() == inst.to_json()
        assert apply_statement_noise(inst, 0.0, rng).to_json() == inst.to_json()

    def test_token_noise_changes_something(self) -> None:
        gen = BindingGenerator("S3", n_vars=8, chain_depth=3, n_distractors=20, seed=2)
        inst = gen.sample(0)
        changed = 0
        for seed in range(50):
            noisy = apply_token_noise(inst, 0.3, random.Random(seed))
            if noisy.statements != inst.statements:
                changed += 1
        assert changed > 40
        assert noisy.answer == reference_solve(noisy)

    def test_statement_noise_is_wellformed(self) -> None:
        gen = BindingGenerator("A4", n_vars=8, chain_depth=3, n_distractors=6, seed=3)
        inst = gen.sample(0)
        noisy = apply_statement_noise(inst, 0.5, random.Random(1))
        assert len(noisy.statements) == len(inst.statements)
        assert noisy.answer == reference_solve(noisy)

    def test_noise_config_validation(self) -> None:
        with pytest.raises(NoiseError):
            NoiseConfig("bogus", 0.1)
        with pytest.raises(NoiseError):
            NoiseConfig("token", 1.5)

    def test_corrupt_sequence_alternatives(self) -> None:
        alts = token_alternatives(("x0", "x1"), ("a", "b"))
        assert "x1" in alts["x0"]
        assert alts["a"] == ["b"]

    def test_semantic_codebook(self) -> None:
        book = SemanticCodebook(list("abcde"), dim=16, seed=0)
        assert book.flip_probability(0.0, trials=200) == 0.0
        assert 0.0 <= book.flip_probability(0.5, trials=200) <= 1.0
        assert book.minimum_clearance() > 0.0
        small = book.flip_probability(0.01, trials=300)
        large = book.flip_probability(0.8, trials=300)
        assert small <= large
        assert estimate_noise_curve(list("abc"), [0.0, 0.5], trials=100)[0.0] == 0.0


class TestClassMultiset:
    def test_class_multiset_canonical(self) -> None:
        word = (S3.element_at(0), S3.element_at(1), S3.element_at(4))
        first = class_multiset(word, S3)
        rng = random.Random(0)
        for _ in range(20):
            shuffled = tuple(word[i] for i in rng.sample(range(3), 3))
            assert class_multiset(shuffled, S3) == first
        assert len(first) <= 3
