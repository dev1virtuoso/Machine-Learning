"""Anyon data of the quantum double ``D(G)`` of a finite group ``G``.

The simple anyons of ``D(G)`` are pairs ``(C, rho)``: a conjugacy class ``C`` (the
*magnetic flux*) and an irreducible representation ``rho`` of the centraliser ``N(C)`` of
a representative of ``C`` (the *electric charge*).  The quantum dimension is
``d_{(C, rho)} = |C| * dim(rho)`` and the doubles satisfy the exact dimension sum rule

    sum_{(C, rho)} d^2 = |G|^2 ,

which is checked in :meth:`QuantumDouble.verify`.

What is implemented
-------------------
* The complete anyon set, with deterministic ordering and labels ``"<class rep>|chi<r>"``.
* Exact fusion in the *flux sector* via the class-algebra structure constants
  (see :meth:`QuantumDouble.flux_fusion`; its docstring spells out precisely what those
  integers do and do not mean).
* The set-theoretic braid action on charge words, identical to
  :meth:`topobind.groups.braid.BraidAction.apply`.
* The full modular ``S``-matrix of ``D(G)``, derived from the characters of the
  centralisers.  It is verified numerically to be symmetric, unitary, to satisfy
  ``S_{0x} = d_x / |G|`` and to square to the charge-conjugation permutation.  For an
  abelian ``G`` it reduces to the closed-form Fourier matrix
  ``S_{(g, rho_a), (h, rho_b)} = rho_a(h) rho_b(g) / |G|``.

``D(G)`` is a modular tensor category, so ``S`` is fully determined by the formula
implemented here; no fusion-rule guessing is involved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..errors import GroupError
from .braid import BraidAction
from .characters import CharacterTable, class_algebra
from .core import Element, FiniteGroup

__all__ = ["AnyonType", "QuantumDouble"]

_S_MATRIX_TOL = 1e-6


def _trivial_irrep(table: CharacterTable) -> int:
    """Index of the trivial (all-ones) irreducible character of ``table``."""
    for index, row in enumerate(table.values):
        if all(abs(complex(value) - 1.0) < 1e-9 for value in row):
            return index
    raise GroupError(  # pragma: no cover - every finite group has the trivial character
        f"{table.group.name}: character table has no trivial irrep"
    )


@dataclass(frozen=True)
class AnyonType:
    """A simple anyon ``(C, rho)`` of the quantum double ``D(G)``.

    Attributes
    ----------
    label:
        Deterministic identifier ``"<class representative>|chi<irrep index>"``, e.g.
        ``"(0, 2, 1)|chi0"``.
    conjugacy_class:
        The magnetic flux sector: one conjugacy class of ``G``.
    irrep_index:
        Index of the electric representation ``rho`` in the character table of the
        centraliser of the class (sorted as by :class:`CharacterTable`).
    quantum_dim:
        ``|conjugacy_class| * dim(rho)``, a positive integer.
    centralizer_order:
        Order of the centraliser ``N(C)``; always ``|G| / |C|``.
    """

    label: str
    conjugacy_class: frozenset[Element]
    irrep_index: int
    quantum_dim: int
    centralizer_order: int


class QuantumDouble:
    """The Drinfeld double ``D(G)``: anyons, fusion, braiding and modular data.

    Parameters
    ----------
    group:
        The finite group whose double is described.

    Attributes
    ----------
    group:
        The underlying finite group.
    anyons:
        All simple anyons, in the deterministic order: conjugacy classes in the order of
        :meth:`FiniteGroup.conjugacy_classes`, then the centraliser irreps in the sorted
        order of :class:`CharacterTable`.
    quantum_dimension:
        Total quantum dimension ``sqrt(sum d_i^2) = |G|``.
    """

    def __init__(self, group: FiniteGroup) -> None:
        if not isinstance(group, FiniteGroup):
            raise GroupError(f"expected a FiniteGroup, got {type(group).__name__}")
        classes, sizes, structure, representatives = class_algebra(group)
        self.group: FiniteGroup = group
        self._classes = classes
        self._sizes = sizes
        self._structure = structure
        self._representatives = representatives
        self._class_index: dict[frozenset[Element], int] = {
            cls: index for index, cls in enumerate(classes)
        }
        self._class_of_element: dict[Element, int] = {}
        for index, cls in enumerate(classes):
            for element in cls:
                self._class_of_element[element] = index

        self._tables: list[CharacterTable] = []
        self._centralizer_element_class: list[dict[Element, int]] = []
        self._t_map: list[dict[Element, Element]] = []
        self._flux_labels: list[str] = []
        self._flux_anyons: list[AnyonType] = []

        anyons: list[AnyonType] = []
        label_to_index: dict[str, int] = {}
        for class_index, cls in enumerate(classes):
            representative = representatives[class_index]
            centralizer_subgroup = group.subgroup(group.centralizer(representative))
            table = CharacterTable.compute(centralizer_subgroup)
            element_class = {
                element: index for index, centralizer_class in enumerate(table.classes)
                for element in centralizer_class
            }
            trivial_irrep = _trivial_irrep(table)
            t_map: dict[Element, Element] = {}
            for element in cls:
                for conjugator in group:
                    if group.conjugate(conjugator, representative) == element:
                        t_map[element] = conjugator
                        break
                else:  # pragma: no cover - conjugacy classes are closed by construction
                    raise GroupError(
                        f"{group.name}: cannot conjugate representative of a class to {element!r}"
                    )
            self._tables.append(table)
            self._centralizer_element_class.append(element_class)
            self._t_map.append(t_map)
            for irrep_index in range(table.irrep_count()):
                label = f"{sorted(cls)[0]}|chi{irrep_index}"
                if label in label_to_index:  # pragma: no cover - labels are injective
                    raise GroupError(f"{group.name}: duplicate anyon label {label!r}")
                anyon = AnyonType(
                    label=label,
                    conjugacy_class=cls,
                    irrep_index=irrep_index,
                    quantum_dim=sizes[class_index] * int(table.dims[irrep_index]),
                    centralizer_order=len(centralizer_subgroup),
                )
                label_to_index[label] = len(anyons)
                anyons.append(anyon)
                if irrep_index == trivial_irrep:
                    self._flux_labels.append(label)
                    self._flux_anyons.append(anyon)
        self.anyons: tuple[AnyonType, ...] = tuple(anyons)
        self._label_to_index = label_to_index
        self.quantum_dimension: float = math.sqrt(
            sum(float(anyon.quantum_dim) ** 2 for anyon in self.anyons)
        )
        self._vacuum_index = self._find_vacuum()
        self._s_matrix: NDArray[np.complex128] | None = None

    # ------------------------------------------------------------------ lookup
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"QuantumDouble({self.group.name!r}, anyons={len(self.anyons)})"

    def _find_vacuum(self) -> int:
        """Index of the vacuum anyon ``(identity class, trivial centraliser irrep)``."""
        for index, anyon in enumerate(self.anyons):
            if self.group.identity not in anyon.conjugacy_class:
                continue
            class_index = self._class_index[anyon.conjugacy_class]
            row = self._tables[class_index].values[anyon.irrep_index]
            if all(abs(complex(value) - 1.0) < 1e-9 for value in row):
                return index
        raise GroupError(  # pragma: no cover - the vacuum always exists
            f"{self.group.name}: quantum double has no vacuum anyon"
        )

    @property
    def vacuum(self) -> AnyonType:
        """The vacuum anyon (identity flux with the trivial electric charge)."""
        return self.anyons[self._vacuum_index]

    @property
    def flux_anyons(self) -> tuple[AnyonType, ...]:
        """The pure-flux anyons ``(C, 1)``: class ``C`` with the trivial centraliser irrep."""
        return tuple(self._flux_anyons)

    def anyon(self, label: str) -> AnyonType:
        """Return the anyon with the given label.

        Raises
        ------
        GroupError:
            If no anyon with that label exists.
        """
        try:
            return self.anyons[self._label_to_index[label]]
        except KeyError as error:
            raise GroupError(
                f"{self.group.name}: unknown anyon label {label!r}; "
                f"expected one of {sorted(self._label_to_index)[:8]}..."
            ) from error

    def _class_index_of(self, anyon: AnyonType) -> int:
        """Conjugacy-class index of an anyon, validating that it belongs to this double."""
        try:
            return self._class_index[anyon.conjugacy_class]
        except KeyError as error:
            raise GroupError(
                f"anyon {anyon.label!r} does not belong to D({self.group.name})"
            ) from error

    # ------------------------------------------------------------------ fusion
    def flux_fusion(self, a: AnyonType, b: AnyonType) -> dict[str, int]:
        """Fusion of two anyons projected onto the flux (conjugacy-class) sector.

        For classes ``C_a`` and ``C_b`` the class-algebra structure constant

            N[a, b, c] = #{x in C_a, y in C_b : x*y = z_c}   (z_c a fixed element of C_c)

        is the number of pairs whose product lands in ``C_c``, normalised so that every
        element of ``C_c`` is hit equally often.  This is an exact non-negative integer
        and the result sums these constants over the target classes::

            { <flux label of C_c>: N[a, b, c] for every c with N[a, b, c] != 0 }

        The keys are the labels of the *pure-flux* anyons ``(C_c, 1)`` (see
        :attr:`flux_anyons`), and the multiplicities satisfy the exact dimension relation
        ``sum_c N[a, b, c] * |C_c| = |C_a| * |C_b|``.

        Limitation
        ----------
        These integers are the class-algebra structure constants, i.e. the exact
        flux-sector data required by the project specification; they are **not** the
        full fusion multiplicities of ``D(G)``.  For non-abelian ``G`` the full fusion
        of two anyons spreads over the electric charges of the target class, and the
        class-algebra coefficients are not obtained by simply summing those
        multiplicities (for example, in ``D(S_3)`` the square of the transposition
        fluxon contains the vacuum, one one-dimensional electric anyon and the 3-cycle
        fluxon, whereas the class-algebra coefficient of the identity class is ``3``).
        Those refined multiplicities are deliberately not guessed here.  Because the
        full modular ``S``-matrix is available and verified via :meth:`s_matrix`, the
        exact refined fusion rules can be obtained from it with Verlinde's formula if
        needed.
        """
        left = self._class_index_of(a)
        right = self._class_index_of(b)
        r = len(self._classes)
        counts = [0] * r
        for x in self._classes[left]:
            for y in self._classes[right]:
                counts[self._class_of_element[self.group.mul(x, y)]] += 1
        result: dict[str, int] = {}
        for target, count in enumerate(counts):
            if not count:
                continue
            multiplicity, remainder = divmod(count, self._sizes[target])
            if remainder:  # pragma: no cover - exact arithmetic invariant
                raise GroupError(
                    f"{self.group.name}: class-algebra count {count} is not divisible by "
                    f"the class size {self._sizes[target]}"
                )
            result[self._flux_labels[target]] = multiplicity
        return result

    # ------------------------------------------------------------------ braiding
    def braid_flux(self, state: tuple[Element, ...], i: int) -> tuple[Element, ...]:
        """Apply the set-theoretic braid ``sigma_i`` to a charge word.

        This is exactly :meth:`topobind.groups.braid.BraidAction.apply`:
        ``(..., a, b, ...) -> (..., b, b^-1 a b, ...)``.
        """
        return BraidAction(self.group, len(state)).apply(state, i)

    # ------------------------------------------------------------------ modular data
    def _compute_s_matrix(self) -> NDArray[np.complex128]:
        """Assemble the modular ``S``-matrix of ``D(G)``.

        For anyons ``x = (C_a, rho)``, ``y = (C_b, sigma)`` choose conjugators
        ``t_g`` with ``g = t_g * a * t_g^-1`` (``a`` the representative of ``C_a``).
        Then::

            S_xy = (1/|G|) * sum_{g in C_a} sum_{h in C_b, gh = hg}
                       chi_rho(t_g^-1 h t_g) * chi_sigma(t_h^-1 g t_h).

        The character arguments lie in the respective centralisers, and the expression is
        independent of the chosen conjugators because characters are class functions.
        """
        group = self.group
        order = len(group)
        count = len(self.anyons)
        class_indices = [self._class_index_of(anyon) for anyon in self.anyons]
        matrices = np.zeros((count, count), dtype=np.complex128)
        for left_position, left_anyon in enumerate(self.anyons):
            left_class = class_indices[left_position]
            left_elements = self._classes[left_class]
            left_conjugators = self._t_map[left_class]
            left_character = self._tables[left_class].values[left_anyon.irrep_index]
            left_element_class = self._centralizer_element_class[left_class]
            for right_position in range(count):
                right_class = class_indices[right_position]
                right_elements = self._classes[right_class]
                right_conjugators = self._t_map[right_class]
                right_anyon = self.anyons[right_position]
                right_character = self._tables[right_class].values[right_anyon.irrep_index]
                right_element_class = self._centralizer_element_class[right_class]
                total = 0.0j
                for first in left_elements:
                    inverse_conjugator = group.inv(left_conjugators[first])
                    for second in right_elements:
                        if group.mul(first, second) != group.mul(second, first):
                            continue
                        first_argument = group.conjugate(inverse_conjugator, second)
                        second_argument = group.conjugate(
                            group.inv(right_conjugators[second]), first
                        )
                        total += (
                            left_character[left_element_class[first_argument]]
                            * right_character[right_element_class[second_argument]]
                        )
                matrices[left_position, right_position] = total / order
        # Remove round-off noise: nonzero entries are algebraic numbers bounded away
        # from zero by 1/|G|, and the S-matrix of D(G) has a real charge-conjugation part.
        matrices = np.where(np.abs(matrices) < 1e-12, 0.0j, matrices)
        matrices = np.where(
            np.abs(matrices.imag) < 1e-12,
            matrices.real.astype(np.complex128),
            matrices,
        )
        return matrices

    def s_matrix(self) -> NDArray[np.complex128]:
        """The modular ``S``-matrix of ``D(G)`` as a complex ``n_anyons x n_anyons`` array.

        The normalisation is ``S_{0x} = d_x / |G|`` and ``S_{00} = 1 / |G|``; with it the
        matrix is symmetric and unitary, and ``S^2`` is the charge-conjugation permutation
        (all verified in :meth:`verify`).  A copy is returned so callers cannot corrupt
        the cached value.
        """
        if self._s_matrix is None:
            self._s_matrix = self._compute_s_matrix()
        return self._s_matrix.copy()

    def s_matrix_flux(self) -> NDArray[np.complex128]:
        """``S``-matrix of the purely flux / abelian subsector, when it is well defined.

        For an **abelian** group every conjugacy class is a singleton, every anyon is a
        pure flux, and this method returns the full (verified, unitary) :meth:`s_matrix`.
        For a non-abelian group the pure-flux labels are *not* closed under fusion (two
        fluxons can fuse into electric excitations) and their restricted ``S``-matrix is
        degenerate, so no unitary flux-sector ``S``-matrix exists.  In that case a
        :class:`NotImplementedError` is raised and :meth:`s_matrix` is the correct,
        fully verified modular data to use.
        """
        if not self.group.is_abelian():
            raise NotImplementedError(
                "the pure-flux anyons of D(G) do not form a closed modular subcategory "
                "for non-abelian G (flux fusion leaks into electric sectors); "
                "use s_matrix() for the full verified modular data"
            )
        return self.s_matrix()

    # ------------------------------------------------------------------ verification
    def verify(self) -> bool:
        """Check the structural and modular identities of the quantum double.

        Checks
        ------
        * every quantum dimension is a positive integer and ``|C| * |N(C)| == |G|``;
        * the exact dimension sum rule ``sum d_i^2 == |G|^2``;
        * the class-algebra fusion data (flux sector) are non-negative integers, are
          commutative and associative, obey ``sum_c N[a, b, c] |C_c| = |C_a| |C_b|`` and
          are symmetric under charge conjugation
          ``N[a, b, c] = N[a*, b*, c*]`` (inverse classes);
        * the modular ``S``-matrix is finite, symmetric and unitary, satisfies
          ``S_{0x} = d_x / |G|`` and ``S^2`` is a permutation matrix (charge conjugation).
        """
        group = self.group
        order = len(group)
        count = len(self.anyons)
        if count == 0:  # pragma: no cover - a finite group always has the vacuum
            return False
        if len({anyon.label for anyon in self.anyons}) != count:
            return False
        for anyon in self.anyons:
            dimension = anyon.quantum_dim
            if not isinstance(dimension, (int, np.integer)) or int(dimension) != dimension:
                return False
            if int(dimension) <= 0:
                return False
            if anyon.centralizer_order <= 0:
                return False
            if len(anyon.conjugacy_class) * anyon.centralizer_order != order:
                return False
            try:
                self._class_index_of(anyon)
            except GroupError:
                return False
        if sum(int(anyon.quantum_dim) ** 2 for anyon in self.anyons) != order * order:
            return False
        if abs(self.quantum_dimension - float(order)) > _S_MATRIX_TOL:
            return False

        structure = self._structure
        sizes = np.asarray(self._sizes, dtype=np.int64)
        class_count = len(self._classes)
        if structure.shape != (class_count, class_count, class_count):
            return False
        if np.any(structure < 0):
            return False
        if not np.array_equal(structure, np.transpose(structure, (1, 0, 2))):
            return False
        if not np.array_equal(
            np.einsum("ijk,k->ij", structure, sizes), np.outer(sizes, sizes)
        ):
            return False
        inverse = [
            self._class_index[group.conjugacy_class(group.inv(self._representatives[index]))]
            for index in range(class_count)
        ]
        if not np.array_equal(structure, structure[np.ix_(inverse, inverse, inverse)]):
            return False
        left_product = np.einsum("ijl,lkm->ijkm", structure, structure)
        right_product = np.einsum("jkl,ilm->ijkm", structure, structure)
        if not np.array_equal(left_product, right_product):
            return False

        smatrix = self.s_matrix()
        if smatrix.shape != (count, count):
            return False
        if not np.all(np.isfinite(smatrix)):
            return False
        identity = np.eye(count)
        if not np.allclose(smatrix @ smatrix.conj().T, identity, atol=_S_MATRIX_TOL):
            return False
        if not np.allclose(smatrix, smatrix.T, atol=_S_MATRIX_TOL):
            return False
        dims = np.asarray([float(anyon.quantum_dim) for anyon in self.anyons])
        if not np.allclose(
            smatrix[self._vacuum_index], dims / float(order), atol=_S_MATRIX_TOL
        ):
            return False
        squared = smatrix @ smatrix
        if np.max(np.abs(squared.imag)) > _S_MATRIX_TOL:
            return False
        rounded = np.round(squared.real)
        if np.max(np.abs(squared.real - rounded)) > _S_MATRIX_TOL:
            return False
        if not np.all(np.isin(rounded, (0.0, 1.0))):
            return False
        return bool(
            np.allclose(rounded.sum(axis=0), 1.0) and np.allclose(rounded.sum(axis=1), 1.0)
        )
