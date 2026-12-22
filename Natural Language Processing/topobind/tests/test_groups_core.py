"""Tests for the finite-group algebra core and concrete families."""

from __future__ import annotations

import random

import pytest

from topobind.errors import ElementError, GroupError
from topobind.groups import (
    A4,
    Q8,
    S3,
    FiniteGroup,
    cyclic_group,
    dihedral_group,
    direct_product,
    get_group,
    perm_cycles,
    perm_from_cycles,
    perm_order,
    perm_sign,
    symmetric_group,
)
from topobind.groups.perm import perm_inv, perm_mul


class TestCore:
    def test_s3_structure(self) -> None:
        assert len(S3) == 6
        assert not S3.is_abelian()
        assert sorted(len(c) for c in S3.conjugacy_classes()) == [1, 2, 3]
        assert S3.verify()

    def test_a4_and_q8(self) -> None:
        assert len(A4) == 12
        assert A4.verify()
        assert [len(c) for c in A4.conjugacy_classes()] == [1, 3, 4, 4]
        assert len(Q8) == 8
        assert Q8.verify()
        assert [len(c) for c in Q8.conjugacy_classes()] == [1, 1, 2, 2, 2]

    def test_identity_and_inverse(self) -> None:
        e = S3.identity
        for a in S3:
            assert S3.mul(a, e) == a
            assert S3.mul(e, a) == a
            assert S3.mul(a, S3.inv(a)) == e
            assert S3.mul(S3.inv(a), a) == e

    def test_power_and_order(self) -> None:
        for a in S3:
            order = S3.element_order(a)
            assert S3.power(a, order) == S3.identity
            assert S3.power(a, -1) == S3.inv(a)
            assert S3.power(a, 0) == S3.identity
            if order > 1:
                assert S3.power(a, order - 1) != S3.identity

    def test_associativity_random_triples(self) -> None:
        rng = random.Random(7)
        for _ in range(500):
            a, b, c = (S3.random_element(rng) for _ in range(3))
            assert S3.mul(S3.mul(a, b), c) == S3.mul(a, S3.mul(b, c))

    def test_centralizer_is_a_subgroup(self) -> None:
        for a in S3:
            cent = S3.centralizer(a)
            assert S3.identity in cent
            for x in cent:
                for y in cent:
                    assert S3.mul(x, y) in cent
            assert len(cent) == len(S3) // len(S3.conjugacy_class(a))

    def test_conjugacy_is_an_equivalence(self) -> None:
        classes = S3.conjugacy_classes()
        flat = [e for c in classes for e in c]
        assert sorted(flat) == sorted(S3.elements)
        for cls in classes:
            assert all(S3.conjugacy_class(e) == cls for e in cls)

    def test_subgroup(self) -> None:
        sub = S3.subgroup([(1, 0, 2), (0, 2, 1)])
        assert len(sub) == 6
        assert sub.verify()
        rotation = (1, 2, 0)
        cyc = S3.subgroup([rotation])
        assert len(cyc) == 3 and cyc.is_abelian()

    def test_json_roundtrip(self) -> None:
        for g in (S3, A4, Q8, get_group("D4")):
            for e in g.elements[: min(4, len(g))]:
                assert g.from_json(g.to_json(e)) == e
        with pytest.raises(ElementError):
            S3.index_of((9, 9, 9))

    def test_describe(self) -> None:
        info = S3.describe()
        assert info["order"] == 6 and info["abelian"] is False
        assert info["n_conjugacy_classes"] == 3


class TestFamilies:
    def test_cyclic(self) -> None:
        for n in (1, 2, 5, 12):
            g = cyclic_group(n)
            assert len(g) == n and g.is_abelian() and g.verify()

    def test_dihedral(self) -> None:
        for n in (3, 4, 5):
            g = dihedral_group(n)
            assert len(g) == 2 * n and g.verify() and not g.is_abelian()
        assert [len(c) for c in dihedral_group(4).conjugacy_classes()] == [1, 1, 2, 2, 2]

    def test_quaternion_group(self) -> None:
        assert len(Q8) == 8 and not Q8.is_abelian() and Q8.verify()
        # every non-central element has order 4
        center = {e for e in Q8 if Q8.centralizer(e) == frozenset(Q8.elements)}
        assert len(center) == 2
        for e in Q8:
            if e not in center:
                assert Q8.element_order(e) == 4

    def test_direct_product(self) -> None:
        g = direct_product(S3, S3)
        assert len(g) == 36 and g.verify() and not g.is_abelian()

    def test_registry(self) -> None:
        assert get_group("S3") is get_group("S3")
        assert len(get_group("S4")) == 24
        assert len(get_group("S3xS3")) == 36
        with pytest.raises(GroupError):
            get_group("not-a-group")
        with pytest.raises(GroupError):
            symmetric_group(9)

    def test_symmetric_group_matches_known(self) -> None:
        s4 = symmetric_group(4)
        assert len(s4) == 24 and s4.verify()
        assert [len(c) for c in s4.conjugacy_classes()] == [1, 3, 6, 6, 8]


class TestPermutations:
    def test_composition_and_inverse(self) -> None:
        a = perm_from_cycles([[0, 1, 2]], 4)
        b = (1, 0, 2, 3)
        assert perm_mul(a, b) == tuple(a[b[i]] for i in range(4))
        assert perm_mul(a, perm_inv(a)) == (0, 1, 2, 3)

    def test_sign_and_order(self) -> None:
        assert perm_sign(perm_from_cycles([[0, 1]], 3)) == -1
        assert perm_sign(perm_from_cycles([[0, 1, 2]], 3)) == 1
        assert perm_order(perm_from_cycles([[0, 1], [2, 3]], 4)) == 2
        assert perm_order(perm_from_cycles([[0, 1, 2], [3, 4]], 5)) == 6

    def test_cycles_roundtrip(self) -> None:
        p = perm_from_cycles([[0, 3], [1, 2, 4]], 5)
        rebuild = perm_from_cycles(perm_cycles(p), 5)
        assert rebuild == p


class TestGroupAudit:
    def test_broken_table_is_rejected(self) -> None:
        with pytest.raises(GroupError):
            FiniteGroup("bad", [(0,)], [[5]], 0)
        with pytest.raises(GroupError):
            FiniteGroup("bad", [(0,), (0,)], [[0, 0], [0, 0]], 0)
