"""Tests for the gauge register, IR, executor and certificates."""

from __future__ import annotations

import random

import pytest

from topobind.errors import CertificateError, ExecutionError, ProgramError
from topobind.groups import get_group
from topobind.vm import (
    Certificate,
    GaugeRegister,
    Op,
    OpKind,
    Program,
    analyze_definedness,
    braid_pair,
    execute,
    execute_reversible,
    invert_ops,
    majority_answer,
    program_from_ops,
    replay,
)

GROUPS = ("S3", "A4", "Q8", "D4")


def random_program(group_name: str, n_sites: int, length: int, seed: int) -> Program:
    from topobind.groups import get_group as gg

    grp = gg(group_name)
    rng = random.Random(seed)
    ops: list[Op] = []
    for _ in range(length):
        kind = rng.choice([OpKind.SET, OpKind.ALIAS, OpKind.BRAID, OpKind.MOVE, OpKind.RESET])
        if kind is OpKind.SET:
            ops.append(Op(kind, (rng.randrange(n_sites), rng.randrange(len(grp)))))
        elif kind is OpKind.ALIAS:
            ops.append(Op(kind, (rng.randrange(n_sites), rng.randrange(n_sites))))
        elif kind is OpKind.BRAID:
            ops.append(Op(kind, (rng.randrange(n_sites - 1),)))
        elif kind is OpKind.MOVE:
            ops.append(Op(kind, (rng.randrange(n_sites), rng.randrange(n_sites))))
        else:
            ops.append(Op(kind, (rng.randrange(n_sites),)))
    return program_from_ops(grp, ops, n_sites=n_sites, answer_site=rng.randrange(n_sites))


class TestBraidAction:
    def test_braid_relations_on_register(self) -> None:
        rng = random.Random(11)
        for name in GROUPS:
            grp = get_group(name)
            n = 5
            for _ in range(100):
                state = tuple(grp.random_element(rng) for _ in range(n))

                def run(gens, grp=grp, n=n, state=state):
                    reg = GaugeRegister.initial(grp, n, state)
                    for g in gens:
                        reg.braid(g)
                    return reg.word

                assert run([1, 2, 1]) == run([2, 1, 2])
                assert run([0, 1, 0]) == run([1, 0, 1])
                # far-apart generators commute
                assert run([0, 2]) == run([2, 0])
            # far commutation
            a, b = (grp.random_element(rng) for _ in range(2))
            reg1 = GaugeRegister.initial(grp, 4, (a, b, grp.identity, grp.identity))
            reg1.braid(0)
            reg1.braid(2)
            reg2 = GaugeRegister.initial(grp, 4, (a, b, grp.identity, grp.identity))
            reg2.braid(2)
            reg2.braid(0)
            assert reg1.word == reg2.word

    def test_braid_pair_matches_register(self) -> None:
        rng = random.Random(3)
        for name in GROUPS:
            grp = get_group(name)
            for _ in range(50):
                a, b = (grp.random_element(rng) for _ in range(2))
                new_b, conj = braid_pair(grp, a, b)
                assert new_b == b
                assert conj == grp.mul(grp.inv(b), grp.mul(a, b))
                reg = GaugeRegister.initial(grp, 2, (a, b))
                reg.braid(0)
                assert reg.word == (b, conj)

    def test_inverse_braid(self) -> None:
        rng = random.Random(5)
        for name in GROUPS:
            grp = get_group(name)
            state = tuple(grp.random_element(rng) for _ in range(5))
            reg = GaugeRegister.initial(grp, 5, state)
            rng2 = random.Random(9)
            for _ in range(100):
                i = rng2.randrange(4)
                reg.braid(i)
                reg.braid_inverse(i)
            assert reg.word == state

    def test_total_charge_is_conserved_by_physical_ops(self) -> None:
        rng = random.Random(13)
        for name in GROUPS:
            grp = get_group(name)
            state = tuple(grp.random_element(rng) for _ in range(6))
            reg = GaugeRegister.initial(grp, 6, state)
            total = reg.total
            for _ in range(500):
                if rng.random() < 0.7:
                    reg.braid(rng.randrange(5))
                else:
                    reg.move(rng.randrange(6), rng.randrange(6))
                assert reg.total == total

    def test_move_inverse(self) -> None:
        rng = random.Random(17)
        grp = get_group("S3")
        for _ in range(100):
            state = tuple(grp.random_element(rng) for _ in range(6))
            reg = GaugeRegister.initial(grp, 6, state)
            dst, src = rng.randrange(6), rng.randrange(6)
            reg.move(dst, src)
            reg.move_inverse(dst, src)
            assert reg.word == state


class TestLedger:
    def test_set_keeps_closed_system(self) -> None:
        rng = random.Random(23)
        for name in GROUPS:
            grp = get_group(name)
            state = tuple(grp.random_element(rng) for _ in range(5))
            reg = GaugeRegister.initial(grp, 5, state)
            total = reg.total
            for _ in range(200):
                i = rng.randrange(5)
                if rng.random() < 0.5:
                    reg.set_site(i, grp.random_element(rng))
                else:
                    reg.alias(i, rng.randrange(5))
                assert reg.total == total, name

    def test_conservation_check(self) -> None:
        grp = get_group("S3")
        reg = GaugeRegister.initial(grp, 3)
        reg.check_conservation()
        reg.set_site(0, grp.element_at(1))
        assert reg.conservation_violation() is None
        assert reg.total == grp.identity

    def test_invalid_site(self) -> None:
        grp = get_group("S3")
        reg = GaugeRegister.initial(grp, 3)
        with pytest.raises(ExecutionError):
            reg.braid(5)
        with pytest.raises(ExecutionError):
            reg.set_site(-1, grp.identity)


class TestIR:
    def test_json_roundtrip_and_digest(self) -> None:
        grp = get_group("S3")
        ops = [Op(OpKind.SET, (0, 1)), Op(OpKind.BRAID, (0,)), Op(OpKind.MOVE, (0, 2))]
        program = program_from_ops(grp, ops, n_sites=3, answer_site=2)
        clone = Program.from_json(program.to_json())
        assert clone.digest() == program.digest()
        assert clone.ops == program.ops

    def test_op_shorthand(self) -> None:
        assert Op(OpKind.BRAID, 2).args == (2,)

    def test_validation_catches_bad_programs(self) -> None:
        grp = get_group("S3")
        bad = Program(group_name="S3", n_sites=3, ops=(Op(OpKind.BRAID, (9,)),), answer_site=1)
        problems = bad.validate(grp)
        assert problems
        with pytest.raises(ProgramError):
            bad.require_valid(grp)
        mismatch = Program(group_name="A4", n_sites=3, ops=())
        assert mismatch.validate(grp)

    def test_canonical_expands_move(self) -> None:
        grp = get_group("S3")
        program = program_from_ops(
            grp, [Op(OpKind.MOVE, (0, 3)), Op(OpKind.RESET, (1,))], n_sites=4
        )
        canon = program.canonical(grp)
        assert all(op.kind in (OpKind.BRAID, OpKind.SET, OpKind.ALIAS) for op in canon.ops)
        res_original = execute(program)
        res_canon = execute(canon)
        assert res_original.final_word == res_canon.final_word


class TestExecutor:
    def test_random_programs_are_reversible(self) -> None:
        for seed in range(20):
            program = random_program("S3", 5, 30, seed)
            result = execute_reversible(program)
            assert result.ok, result.error
            assert result.certificate.reversible
            assert result.certificate.verify(program)

    def test_inverse_ops_restore_state(self) -> None:
        grp = get_group("A4")
        program = random_program("A4", 5, 25, 1)
        result = execute(program)
        inv = invert_ops(program, grp)
        reg = GaugeRegister.initial(grp, program.n_sites)
        replay(reg, program.ops, grp)
        replay(reg, inv, grp)
        assert reg.word == GaugeRegister.initial(grp, program.n_sites).word
        assert result.ok

    def test_trace_and_ledger(self) -> None:
        program = random_program("S3", 4, 10, 2)
        result = execute(program, collect_trace=True, collect_ledger=True)
        assert result.trace is not None and len(result.trace) == len(program)
        assert result.certificate.ledger is not None
        assert len(result.certificate.ledger) == len(program)
        for row in result.certificate.ledger:
            if row.physical:
                assert row.conserved

    def test_physical_violation_is_detected(self) -> None:
        """A tampered ledger entry must invalidate the certificate."""
        program = random_program("S3", 4, 6, 3)
        result = execute(program, collect_ledger=True)
        cert = result.certificate
        assert cert.verify(program)
        tampered = Certificate(**{**cert.__dict__})
        tampered.final_total = (1, 2, 0)
        tampered.digest = ""
        assert not tampered.verify(program)

    def test_invalid_program_returns_error(self) -> None:
        program = Program(group_name="S3", n_sites=2, ops=(Op(OpKind.BRAID, (5,)),))
        result = execute(program)
        assert not result.ok and result.error
        assert not result.certificate.valid

    def test_require_valid_raises(self) -> None:
        program = random_program("S3", 3, 5, 4)
        cert = execute(program).certificate
        cert.require_valid(program)
        bad = Certificate(**{**cert.__dict__, "valid": False})
        with pytest.raises(CertificateError):
            bad.require_valid(program)


class TestDecoding:
    def test_majority_answer(self) -> None:
        grp = get_group("S3")
        a, b = grp.element_at(1), grp.element_at(2)
        winner, agreement = majority_answer([a, a, b])
        assert winner == a and agreement == pytest.approx(2 / 3)
        assert majority_answer([]) == (None, 0.0)

    def test_definedness_flags_unbound_alias(self) -> None:
        grp = get_group("S3")
        program = program_from_ops(
            grp, [Op(OpKind.ALIAS, (1, 0))], n_sites=3, answer_site=1
        )
        problems = analyze_definedness(program, grp)
        assert problems and "unbound" in problems[0]
        ok_program = program_from_ops(
            grp, [Op(OpKind.SET, (0, 1)), Op(OpKind.ALIAS, (1, 0))], n_sites=3
        )
        assert analyze_definedness(ok_program, grp) == []
