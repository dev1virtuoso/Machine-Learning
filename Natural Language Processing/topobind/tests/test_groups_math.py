"""Mathematical correctness tests for TopoBind's group-theory modules.

Run with::

    .venv/bin/python -m pytest tests/test_groups_math.py -q

All tests are offline and deterministic.  The identities are re-derived independently
(brute-force class algebra, direct permutation simulation, an explicit Galois-orbit
test, and the closed-form Fourier matrix of abelian doubles) instead of being trusted
from the modules under test.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from topobind.errors import GroupError
from topobind.groups import Element, FiniteGroup, get_group
from topobind.groups.braid import BraidAction
from topobind.groups.characters import CharacterTable
from topobind.groups.families import cyclic_group
from topobind.groups.quantum_double import AnyonType, QuantumDouble

# --------------------------------------------------------------------------- constants
KNOWN_IRREP_DIMS: dict[str, tuple[int, ...]] = {
    "S3": (1, 1, 2),
    "A4": (1, 1, 1, 3),
    "S4": (1, 1, 2, 3, 3),
    "A5": (1, 3, 3, 4, 5),
    "Q8": (1, 1, 1, 1, 2),
    "D4": (1, 1, 1, 1, 2),
    "Z6": (1, 1, 1, 1, 1, 1),
    "S3xS3": (1, 1, 1, 1, 2, 2, 2, 2, 4),
}
DOUBLE_GROUP_NAMES = ("S3", "A4", "S4", "A5", "Q8", "D4", "Z6", "S3xS3")
BRAID_GROUP_NAMES = ("S3", "A4", "Q8", "D4")


# --------------------------------------------------------------------------- helpers
def _brute_force_class_algebra(
    group: FiniteGroup,
) -> tuple[
    list[frozenset[Element]],
    list[int],
    list[list[list[int]]],
    dict[Element, int],
]:
    """Independent (loop-based) computation of classes and structure constants."""
    classes = group.conjugacy_classes()
    sizes = [len(cls) for cls in classes]
    class_of = {element: index for index, cls in enumerate(classes) for element in cls}
    count = len(classes)
    counts = [[[0] * count for _ in range(count)] for _ in range(count)]
    for i, left_class in enumerate(classes):
        for j, right_class in enumerate(classes):
            for left in left_class:
                for right in right_class:
                    counts[i][j][class_of[group.mul(left, right)]] += 1
    structure = [
        [[counts[i][j][k] // sizes[k] for k in range(count)] for j in range(count)]
        for i in range(count)
    ]
    return classes, sizes, structure, class_of


def _identity_state(action: BraidAction) -> tuple[Element, ...]:
    """The all-identity charge word of an action."""
    return tuple(action.group.identity for _ in range(action.n))


@pytest.fixture(scope="module", params=sorted(KNOWN_IRREP_DIMS))
def character_table(
    request: pytest.FixtureRequest,
) -> tuple[str, FiniteGroup, CharacterTable]:
    """Module-scoped ``(name, group, table)`` for every reference group."""
    name = request.param
    group = get_group(name)
    return name, group, CharacterTable.compute(group)


@pytest.fixture(scope="module", params=DOUBLE_GROUP_NAMES)
def double(
    request: pytest.FixtureRequest,
) -> tuple[str, FiniteGroup, QuantumDouble]:
    """Module-scoped ``(name, group, QuantumDouble)`` for every reference group."""
    name = request.param
    group = get_group(name)
    return name, group, QuantumDouble(group)


# =========================================================================== characters
def test_known_irrep_dimensions(
    character_table: tuple[str, FiniteGroup, CharacterTable],
) -> None:
    """Every reference group has the textbook irreducible dimensions."""
    name, group, table = character_table
    assert table.dims == KNOWN_IRREP_DIMS[name]
    assert table.irrep_count() == len(group.conjugacy_classes())
    assert len(table.values) == table.irrep_count()
    assert sum(dimension * dimension for dimension in table.dims) == len(group)
    assert table.verify()


def test_character_table_basic_invariants(
    character_table: tuple[str, FiniteGroup, CharacterTable],
) -> None:
    """Dimensions are positive integers, chi(e) == dim, and labels are unique."""
    _, group, table = character_table
    identity_class = next(
        index for index, cls in enumerate(table.classes) if group.identity in cls
    )
    assert len(set(table.labels)) == table.irrep_count()
    for irrep, dimension in enumerate(table.dims):
        assert isinstance(dimension, int)
        assert dimension > 0
        assert abs(table.values[irrep][identity_class] - dimension) < 1e-9
    assert all(order > 0 for order in table.class_orders)
    assert sum(1 for _ in table.values) == table.irrep_count()


@pytest.mark.parametrize("name", ["S4", "A4"])
def test_full_orthogonality_relations(name: str) -> None:
    """Full row and column orthogonality for ``S4`` and ``A4``, checked by hand."""
    group = get_group(name)
    table = CharacterTable.compute(group)
    sizes = [len(cls) for cls in table.classes]
    values = np.asarray(table.values, dtype=np.complex128)
    order = len(group)
    # Row orthogonality: sum_i |C_i| chi_a(g_i) conj(chi_b(g_i)) == |G| delta_ab.
    for left in range(table.irrep_count()):
        for right in range(table.irrep_count()):
            total = sum(
                sizes[i] * values[left][i] * np.conj(values[right][i])
                for i in range(len(sizes))
            )
            expected = order if left == right else 0.0
            assert abs(total - expected) < 1e-6 * (1 + order)
    # Column orthogonality: sum_a chi_a(g_i) conj(chi_a(g_j)) == (|G|/|C_i|) delta_ij.
    for i in range(len(sizes)):
        for j in range(len(sizes)):
            total = sum(
                float(np.real(values[irrep][i] * np.conj(values[irrep][j])))
                for irrep in range(table.irrep_count())
            )
            expected = order / sizes[i] if i == j else 0.0
            assert abs(total - expected) < 1e-6 * (1 + order)


@pytest.mark.parametrize("name", ["S4", "A4"])
def test_character_values_are_galois_integers(name: str) -> None:
    """Each value's full Galois orbit yields a monic integer polynomial."""
    group = get_group(name)
    table = CharacterTable.compute(group)
    class_of = {element: index for index, cls in enumerate(table.classes) for element in cls}
    for cls in table.classes:
        representative = min(cls, key=group.index_of)
        order = group.element_order(representative)
        orbit = [
            class_of[group.power(representative, a)]
            for a in range(1, order)
            if math.gcd(a, order) == 1
        ]
        for row in table.values:
            if not orbit:
                continue
            coefficients = np.poly([complex(row[index]) for index in orbit])
            assert np.max(np.abs(coefficients.imag)) < 1e-6
            assert np.max(np.abs(coefficients.real - np.round(coefficients.real))) < 1e-6


def test_s3x_s3_has_nine_irreducible_characters() -> None:
    """The direct product S3 x S3 has ``3 * 3 = 9`` irreducible characters."""
    group = get_group("S3xS3")
    table = CharacterTable.compute(group)
    assert table.irrep_count() == 9
    assert table.dims == KNOWN_IRREP_DIMS["S3xS3"]
    assert table.verify()


def test_s3_character_rows_match_textbook() -> None:
    """The S3 table equals the textbook rows (classes ordered e, 3-cycles, transpositions)."""
    group = get_group("S3")
    table = CharacterTable.compute(group)
    rows = sorted(tuple(round(float(value.real), 6) for value in row) for row in table.values)
    assert rows == sorted([(1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (2.0, -1.0, 0.0)])


def test_z6_character_table_is_the_fourier_matrix() -> None:
    """Every Z6 character row is ``k -> omega^(a k)`` for exactly one exponent ``a``."""
    group = get_group("Z6")
    table = CharacterTable.compute(group)
    omega = np.exp(2j * np.pi / 6)
    representatives = [min(cls, key=group.index_of) for cls in table.classes]
    matched: set[int] = set()
    for row in table.values:
        for exponent in range(6):
            expected = np.array([omega ** (exponent * element[0]) for element in representatives])
            if np.allclose(np.asarray(row), expected, atol=1e-9):
                assert exponent not in matched
                matched.add(exponent)
                break
        else:  # pragma: no cover - diagnostic only
            raise AssertionError("character row is not a power of the Fourier character")
    assert matched == set(range(6))


def test_trivial_group_character_table() -> None:
    """The order-one group has exactly one one-dimensional character."""
    table = CharacterTable.compute(cyclic_group(1))
    assert table.dims == (1,)
    assert table.irrep_count() == 1
    assert table.verify()


def test_verify_rejects_tampered_tables() -> None:
    """A corrupted table is rejected by :meth:`CharacterTable.verify`."""
    group = get_group("Q8")
    table = CharacterTable.compute(group)

    bad_dims = replace(table, dims=table.dims[:-1] + (table.dims[-1] + 1,))
    assert not bad_dims.verify()

    bad_labels = replace(table, labels=table.labels[:-1])
    assert not bad_labels.verify()

    broken_values = [list(row) for row in table.values]
    broken_values[0][0] = complex(broken_values[0][0]) + 1.0
    bad_values = replace(table, values=tuple(tuple(row) for row in broken_values))
    assert not bad_values.verify()


def test_character_table_to_json(
    character_table: tuple[str, FiniteGroup, CharacterTable],
) -> None:
    """:meth:`CharacterTable.to_json` is a JSON-serialisable, self-consistent summary."""
    name, group, table = character_table
    payload = table.to_json()
    text = json.dumps(payload)
    round_tripped = json.loads(text)
    assert round_tripped["group"] == name
    assert round_tripped["order"] == len(group)
    assert round_tripped["dims"] == list(table.dims)
    assert len(round_tripped["values"]) == table.irrep_count()
    assert len(round_tripped["classes"]) == len(table.classes)
    assert all(len(row) == len(table.classes) for row in round_tripped["values"])


# =========================================================================== quantum double
def test_double_dimension_sum_rule(
    double: tuple[str, FiniteGroup, QuantumDouble],
) -> None:
    """``sum d_i^2 == |G|^2`` exactly, quantum dimensions are positive integers."""
    name, group, quantum_double = double
    dimensions = [anyon.quantum_dim for anyon in quantum_double.anyons]
    assert all(isinstance(dimension, int) and dimension > 0 for dimension in dimensions)
    assert sum(dimension * dimension for dimension in dimensions) == len(group) ** 2
    assert quantum_double.quantum_dimension == pytest.approx(float(len(group)))
    assert len({anyon.label for anyon in quantum_double.anyons}) == len(dimensions)
    for anyon in quantum_double.anyons:
        assert anyon.centralizer_order > 0
        assert len(anyon.conjugacy_class) * anyon.centralizer_order == len(group)
    assert quantum_double.verify(), f"D({name}) failed verification"


def test_s3_anyon_content() -> None:
    """D(S3) has 8 anyons with quantum dimensions 1,1,2,2,2,2,3,3."""
    quantum_double = QuantumDouble(get_group("S3"))
    assert sorted(anyon.quantum_dim for anyon in quantum_double.anyons) == [
        1, 1, 2, 2, 2, 2, 3, 3,
    ]
    assert quantum_double.vacuum.quantum_dim == 1
    assert len(quantum_double.flux_anyons) == len(get_group("S3").conjugacy_classes())


def test_anyon_lookup_and_validation() -> None:
    """Label lookup is exact; foreign anyons and bad indices raise ``GroupError``."""
    group = get_group("S3")
    quantum_double = QuantumDouble(group)
    for anyon in quantum_double.anyons:
        assert quantum_double.anyon(anyon.label) is anyon
    with pytest.raises(GroupError):
        quantum_double.anyon("not-an-anyon")
    foreign = AnyonType(
        label="foreign",
        conjugacy_class=frozenset({(9, 9, 9)}),
        irrep_index=0,
        quantum_dim=1,
        centralizer_order=len(group),
    )
    with pytest.raises(GroupError):
        quantum_double.flux_fusion(foreign, quantum_double.vacuum)
    with pytest.raises(GroupError):
        quantum_double.braid_flux((group.identity, group.identity), 3)


def test_anyons_are_deterministic() -> None:
    """Two constructions of D(S3) produce the same ordered anyon labels."""
    group = get_group("S3")
    first = QuantumDouble(group)
    second = QuantumDouble(group)
    assert tuple(anyon.label for anyon in first.anyons) == tuple(
        anyon.label for anyon in second.anyons
    )


@pytest.mark.parametrize("name", DOUBLE_GROUP_NAMES)
def test_flux_fusion_matches_brute_force(name: str) -> None:
    """Flux fusion multiplicities equal an independent brute-force class algebra."""
    group = get_group(name)
    quantum_double = QuantumDouble(group)
    classes, sizes, structure, _ = _brute_force_class_algebra(group)
    for left in range(len(classes)):
        for right in range(len(classes)):
            result = quantum_double.flux_fusion(
                quantum_double.flux_anyons[left], quantum_double.flux_anyons[right]
            )
            expected = {
                quantum_double.flux_anyons[target].label: structure[left][right][target]
                for target in range(len(classes))
                if structure[left][right][target]
            }
            assert result == expected, (name, left, right)
            assert all(isinstance(value, int) and value > 0 for value in result.values())
            assert sum(
                size * multiplicity
                for size, multiplicity in zip(sizes, structure[left][right])
            ) == sizes[left] * sizes[right]


@pytest.mark.parametrize("name", DOUBLE_GROUP_NAMES)
def test_flux_fusion_ring_identities(name: str) -> None:
    """Flux fusion is associative and symmetric under charge conjugation."""
    group = get_group(name)
    quantum_double = QuantumDouble(group)
    flux_anyons = quantum_double.flux_anyons
    classes = group.conjugacy_classes()
    prefix_to_class = {
        str(sorted(cls)[0]): index for index, cls in enumerate(classes)
    }
    inverse_class = [
        group.conjugacy_class(group.inv(min(cls, key=group.index_of))) for cls in classes
    ]
    inverse_flux = [
        next(anyon for anyon in flux_anyons if anyon.conjugacy_class == inverse_class[index])
        for index in range(len(classes))
    ]

    for first in flux_anyons:
        for second in flux_anyons:
            for third in flux_anyons:
                left_product: dict[str, int] = {}
                for middle_label, middle_multiplicity in quantum_double.flux_fusion(
                    first, second
                ).items():
                    for result_label, result_multiplicity in quantum_double.flux_fusion(
                        quantum_double.anyon(middle_label), third
                    ).items():
                        left_product[result_label] = (
                            left_product.get(result_label, 0)
                            + middle_multiplicity * result_multiplicity
                        )
                right_product: dict[str, int] = {}
                for middle_label, middle_multiplicity in quantum_double.flux_fusion(
                    second, third
                ).items():
                    for result_label, result_multiplicity in quantum_double.flux_fusion(
                        first, quantum_double.anyon(middle_label)
                    ).items():
                        right_product[result_label] = (
                            right_product.get(result_label, 0)
                            + middle_multiplicity * result_multiplicity
                        )
                assert left_product == right_product

    for left in range(len(classes)):
        for right in range(len(classes)):
            original = quantum_double.flux_fusion(flux_anyons[left], flux_anyons[right])
            conjugated = quantum_double.flux_fusion(inverse_flux[left], inverse_flux[right])
            expected_conjugated = {
                inverse_flux[prefix_to_class[label.split("|chi")[0]]].label: multiplicity
                for label, multiplicity in original.items()
            }
            assert conjugated == expected_conjugated


@pytest.mark.parametrize("name", DOUBLE_GROUP_NAMES)
def test_braid_flux_equals_braid_action(name: str) -> None:
    """``QuantumDouble.braid_flux`` is exactly ``BraidAction.apply`` and conserves charge."""
    group = get_group(name)
    quantum_double = QuantumDouble(group)
    n = 5
    action = BraidAction(group, n)
    rng = random.Random(DOUBLE_GROUP_NAMES.index(name))
    for _ in range(6):
        state = action.random_state(rng)
        i = rng.randrange(n - 1)
        braided = quantum_double.braid_flux(state, i)
        assert braided == action.apply(state, i)
        assert group.product(braided) == group.product(state)


@pytest.mark.parametrize("name", DOUBLE_GROUP_NAMES)
def test_s_matrix_modular_properties(name: str) -> None:
    """The D(G) S-matrix is symmetric, unitary, normalised and squares to conjugation."""
    group = get_group(name)
    quantum_double = QuantumDouble(group)
    smatrix = quantum_double.s_matrix()
    count = len(quantum_double.anyons)
    assert smatrix.shape == (count, count)
    assert np.all(np.isfinite(smatrix))
    np.testing.assert_allclose(smatrix, smatrix.T, atol=1e-9)
    np.testing.assert_allclose(smatrix @ smatrix.conj().T, np.eye(count), atol=1e-9)
    dimensions = np.array([float(anyon.quantum_dim) for anyon in quantum_double.anyons])
    np.testing.assert_allclose(
        smatrix[quantum_double.anyons.index(quantum_double.vacuum)],
        dimensions / len(group),
        atol=1e-9,
    )
    squared = smatrix @ smatrix
    assert np.max(np.abs(squared.imag)) < 1e-9
    conjugation = np.round(squared.real)
    np.testing.assert_allclose(conjugation, squared.real, atol=1e-9)
    assert set(np.unique(conjugation)) <= {0.0, 1.0}
    np.testing.assert_allclose(conjugation.sum(axis=0), 1.0)
    np.testing.assert_allclose(conjugation.sum(axis=1), 1.0)


@pytest.mark.parametrize("name", ["Z2", "Z6"])
def test_abelian_s_matrix_matches_closed_form(name: str) -> None:
    """For abelian G, ``S[(g, rho), (h, sigma)] = rho(h) sigma(g) / |G|``."""
    group = get_group(name)
    quantum_double = QuantumDouble(group)
    table = CharacterTable.compute(group)
    class_of = {element: index for index, cls in enumerate(table.classes) for element in cls}
    anyons = quantum_double.anyons
    expected = np.zeros((len(anyons), len(anyons)), dtype=np.complex128)
    for i, left_anyon in enumerate(anyons):
        left_element = next(iter(left_anyon.conjugacy_class))
        left_row = table.values[left_anyon.irrep_index]
        for j, right_anyon in enumerate(anyons):
            right_element = next(iter(right_anyon.conjugacy_class))
            right_row = table.values[right_anyon.irrep_index]
            expected[i, j] = (
                left_row[class_of[right_element]]
                * right_row[class_of[left_element]]
                / len(group)
            )
    np.testing.assert_allclose(quantum_double.s_matrix(), expected, atol=1e-10)


def test_s_matrix_flux_for_abelian_and_nonabelian() -> None:
    """``s_matrix_flux`` equals the full S for Z6 and is refused for non-abelian S3."""
    abelian = QuantumDouble(get_group("Z6"))
    np.testing.assert_allclose(abelian.s_matrix_flux(), abelian.s_matrix(), atol=1e-12)
    nonabelian = QuantumDouble(get_group("S3"))
    with pytest.raises(NotImplementedError):
        nonabelian.s_matrix_flux()


# =========================================================================== braid
@pytest.mark.parametrize("name", BRAID_GROUP_NAMES)
def test_braid_relations(name: str) -> None:
    """The braid relations hold on ``G^5`` for S3, A4, Q8, D4."""
    action = BraidAction(get_group(name), 5)
    assert action.satisfies_braid_relations(samples=128)
    assert action.satisfies_braid_relations(samples=32, rng=random.Random(11))


@pytest.mark.parametrize("name", BRAID_GROUP_NAMES)
def test_inverse_word_undoes(name: str) -> None:
    """``inverse_word`` returns the signed word that undoes the original one."""
    action = BraidAction(get_group(name), 5)
    rng = random.Random(3)
    for _ in range(8):
        generators = action.random_word(rng.randrange(1, 10), rng)
        state = action.word(generators)
        recovered = action.apply_generators(state, action.inverse_word(generators))
        assert recovered == _identity_state(action)
        i = rng.randrange(action.n - 1)
        assert action.apply_inverse(action.apply(state, i), i) == state


@pytest.mark.parametrize("name", BRAID_GROUP_NAMES)
def test_total_charge_is_conserved(name: str) -> None:
    """Every braid move preserves the ordered total charge."""
    group = get_group(name)
    action = BraidAction(group, 5)
    rng = random.Random(17)
    for _ in range(12):
        state = action.random_state(rng)
        i = rng.randrange(action.n - 1)
        assert action.total_charge(action.apply(state, i)) == action.total_charge(state)
        assert action.total_charge(action.apply_inverse(state, i)) == action.total_charge(state)
    assert action.total_charge(action.word([1, 2, 3, 2, 1])) == group.identity


def test_permutation_part_matches_direct_simulation() -> None:
    """``permutation_part`` agrees with an independent position-array simulation."""
    action = BraidAction(get_group("S3"), 5)
    rng = random.Random(9)
    for _ in range(10):
        generators = action.random_word(rng.randrange(0, 8), rng)
        positions = list(range(action.n))  # positions[position] = original strand
        for generator in generators:
            pair = abs(generator) - 1
            positions[pair], positions[pair + 1] = positions[pair + 1], positions[pair]
        expected_output_of = [0] * action.n
        for position, strand in enumerate(positions):
            expected_output_of[strand] = position
        assert action.permutation_part(generators) == tuple(expected_output_of)


def test_permutation_part_abelian_charges() -> None:
    """With abelian charges the braid action is literally the position permutation."""
    group = get_group("Z6")
    action = BraidAction(group, 4)
    rng = random.Random(23)
    state = tuple(group.element_at(index) for index in (0, 3, 1, 4))
    generators = action.random_word(9, rng)
    image = action.apply_generators(state, generators)
    permutation = action.permutation_part(generators)
    for strand, position in enumerate(permutation):
        assert image[position] == state[strand]


def test_permutation_part_generators() -> None:
    """Single generators act as adjacent transpositions; identity acts trivially."""
    action = BraidAction(get_group("S3"), 4)
    assert action.permutation_part([]) == (0, 1, 2, 3)
    assert action.permutation_part([1]) == (1, 0, 2, 3)
    assert action.permutation_part([3]) == (0, 1, 3, 2)
    assert action.permutation_part([1, 2, 1]) == (2, 1, 0, 3)


def test_unitary_permutation_matrix() -> None:
    """The permutation representation on C[S3^3] is a real unitary braid representation."""
    group = get_group("S3")
    action = BraidAction(group, 3)
    first = action.unitary_permutation_matrix([1])
    second = action.unitary_permutation_matrix([2])
    assert first.shape == (len(group) ** 3, len(group) ** 3)
    np.testing.assert_allclose(first @ first.T, np.eye(first.shape[0]), atol=1e-12)
    assert set(np.unique(first)) <= {0.0, 1.0}
    np.testing.assert_allclose(first.sum(axis=0), 1.0)
    np.testing.assert_allclose(first.sum(axis=1), 1.0)
    # Composition order: applying generator 1 then generator 2 is matrix_2 @ matrix_1.
    product = action.unitary_permutation_matrix([1, 2])
    np.testing.assert_allclose(product, second @ first, atol=1e-12)
    # Yang-Baxter relation at the matrix level.
    np.testing.assert_allclose(
        action.unitary_permutation_matrix([1, 2, 1]),
        action.unitary_permutation_matrix([2, 1, 2]),
        atol=1e-12,
    )


def test_braid_invalid_inputs() -> None:
    """Structural violations raise ``GroupError`` (never a bare exception)."""
    group = get_group("S3")
    action = BraidAction(group, 5)
    with pytest.raises(GroupError):
        BraidAction(group, 1)
    with pytest.raises(GroupError):
        action.apply((group.identity,) * 4, 0)  # wrong length
    with pytest.raises(GroupError):
        action.apply((group.identity,) * 5, -1)
    with pytest.raises(GroupError):
        action.apply((group.identity,) * 5, 4)
    with pytest.raises(GroupError):
        action.word([0])
    with pytest.raises(GroupError):
        action.word([5])
    with pytest.raises(GroupError):
        action.inverse_word([6])
    with pytest.raises(GroupError):
        action.random_word(-1)
    with pytest.raises(GroupError):
        BraidAction(group, 2).satisfies_braid_relations()
    with pytest.raises(GroupError):
        action.unitary_permutation_matrix([1] * 30)  # exceeds the dense budget


def test_random_sampling_is_deterministic_and_in_range() -> None:
    """Seeded sampling is reproducible and stays inside the generator range."""
    action = BraidAction(get_group("A4"), 5)
    first = action.random_word(20, random.Random(5))
    second = action.random_word(20, random.Random(5))
    assert first == second
    assert all(1 <= generator <= action.n - 1 for generator in first)
    assert action.random_word(0, random.Random(1)) == []
    state_a = action.random_state(random.Random(5))
    state_b = action.random_state(random.Random(5))
    assert state_a == state_b
    assert all(element in action.group for element in state_a)


def test_cross_module_consistency_braid_group_permutation() -> None:
    """The permutation part is the shadow of the braid action on abelianised charges."""
    action = BraidAction(get_group("Q8"), 4)
    rng = random.Random(31)
    for _ in range(5):
        generators = action.random_word(6, rng)
        state = action.random_state(rng)
        image = action.apply_generators(state, generators)
        total_before = action.total_charge(state)
        total_after = action.total_charge(image)
        assert total_before == total_after
        # Each image charge is conjugate to the initial charge at the pre-image site.
        permutation = action.permutation_part(generators)
        position_of_strand = {position: strand for strand, position in enumerate(permutation)}
        for position, element in enumerate(image):
            original = state[position_of_strand[position]]
            conjugates = {
                action.group.conjugate(conjugator, original) for conjugator in action.group
            }
            assert element in conjugates
