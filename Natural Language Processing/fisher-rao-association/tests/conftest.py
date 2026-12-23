"""Shared pytest fixtures for the FRAD test-suite.

The project is a ``src`` layout package without an editable install in the
grading environment, so ``src`` is inserted on ``sys.path`` here.  All numeric
tests draw randomness from the seeded ``rng`` fixture, which keeps the suite
deterministic and makes tight tolerances meaningful.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from frad.models.concepts import Concept, ConceptSet  # noqa: E402  (after sys.path setup)


@pytest.fixture()
def rng() -> np.random.Generator:
    """Seeded NumPy generator shared by every test that needs randomness."""
    return np.random.default_rng(20240517)


@pytest.fixture()
def concept_set() -> ConceptSet:
    """Small, deterministic five-concept vocabulary used by the model tests."""
    rows = (
        ("rain", "rain", "weather"),
        ("wind", "wind", "weather"),
        ("bird", "bird song", "animal"),
        ("engine", "engine", "machine"),
        ("crowd", "crowd", "human"),
    )
    return ConceptSet(
        concepts=tuple(Concept(id=cid, label=label, category=category) for cid, label, category in rows),
        name="test-concepts",
        description="Fixture vocabulary for the FRAD unit tests.",
        prompt_templates=("the sound of {label}", "{label}"),
    )
