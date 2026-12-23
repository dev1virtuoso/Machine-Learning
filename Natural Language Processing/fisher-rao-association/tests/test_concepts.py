"""Tests for the concept vocabulary (``Concept`` / ``ConceptSet``).

Covers the auditable YAML format: round-trips, duplicate rejection, subset
selection and prompt-template validation.
"""

from __future__ import annotations

import yaml
import pytest

from frad.errors import ConfigError
from frad.models.concepts import Concept, ConceptSet

CONCEPT_PAYLOAD = {
    "name": "fixture",
    "description": "Round-trip fixture for the concept vocabulary.",
    "prompt_templates": ["the sound of {label}", "{label}"],
    "concepts": [
        {
            "id": "rain",
            "label": "rain",
            "category": "weather",
            "description": "rain falling",
            "token": "rain",
            "aliases": ["drizzle", "downpour"],
        },
        {"id": "wind", "label": "wind", "category": "weather"},
        {"id": "bird", "label": "bird song", "category": "animal", "token": "bird"},
    ],
}


def _write_yaml(tmp_path, payload: dict, name: str = "concepts.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_yaml_fixture_roundtrip(tmp_path) -> None:
    path = _write_yaml(tmp_path, CONCEPT_PAYLOAD)

    concept_set = ConceptSet.from_yaml(path)
    assert concept_set.name == "fixture"
    assert concept_set.description.startswith("Round-trip")
    assert concept_set.ids == ["rain", "wind", "bird"]
    assert concept_set.labels == ["rain", "wind", "bird song"]
    assert concept_set.prompt_templates == ("the sound of {label}", "{label}")
    assert concept_set.source_path == path

    # Concept-level translation of the YAML fields.
    rain = concept_set[0]
    assert rain.category == "weather"
    assert rain.description == "rain falling"
    assert rain.token == "rain"
    assert rain.aliases == ("drizzle", "downpour")
    assert "rain" in concept_set
    assert concept_set.index == {"rain": 0, "wind": 1, "bird": 2}
    assert concept_set.label_of("bird") == "bird song"
    assert len(concept_set) == 3
    assert [c.id for c in concept_set] == concept_set.ids
    assert concept_set.prompts("rain") == ["the sound of rain", "rain"]
    assert concept_set.all_prompts() == [
        ["the sound of rain", "rain"],
        ["the sound of wind", "wind"],
        ["the sound of bird song", "bird song"],
    ]

    # Serialise -> YAML -> load again: ids, labels, aliases and templates survive.
    roundtrip_path = _write_yaml(tmp_path, concept_set.to_dict(), name="roundtrip.yaml")
    reloaded = ConceptSet.from_yaml(roundtrip_path)
    assert reloaded.ids == concept_set.ids
    assert reloaded.labels == concept_set.labels
    assert reloaded.prompt_templates == concept_set.prompt_templates
    assert reloaded[2].token == "bird"
    assert reloaded[0].aliases == ("drizzle", "downpour")
    assert reloaded.fingerprint() == concept_set.fingerprint()
    # Fingerprint is content-addressed and stable across loads.
    assert ConceptSet.from_yaml(path).fingerprint() == concept_set.fingerprint()


def test_duplicate_ids_are_rejected(tmp_path) -> None:
    rain = Concept(id="rain", label="rain")
    wind = Concept(id="wind", label="wind")

    with pytest.raises(ConfigError, match="duplicate concept ids"):
        ConceptSet(concepts=(rain, wind, Concept(id="rain", label="rain again")))

    duplicated = dict(CONCEPT_PAYLOAD)
    duplicated["concepts"] = [
        {"id": "rain", "label": "rain"},
        {"id": "rain", "label": "rain again"},
    ]
    with pytest.raises(ConfigError, match="duplicate concept ids"):
        ConceptSet.from_yaml(_write_yaml(tmp_path, duplicated, name="duplicates.yaml"))


def test_concept_set_requires_at_least_two_concepts(tmp_path) -> None:
    only_one = dict(CONCEPT_PAYLOAD)
    only_one["concepts"] = [{"id": "rain", "label": "rain"}]
    with pytest.raises(ConfigError, match="at least two concepts"):
        ConceptSet.from_yaml(_write_yaml(tmp_path, only_one, name="one.yaml"))

    rain = Concept(id="rain", label="rain")
    with pytest.raises(ConfigError, match="at least two concepts"):
        ConceptSet(concepts=(rain,))


def test_subset_preserves_order_and_metadata(tmp_path) -> None:
    path = _write_yaml(tmp_path, CONCEPT_PAYLOAD)
    concept_set = ConceptSet.from_yaml(path)

    subset = concept_set.subset(["bird", "rain"])
    assert subset.ids == ["rain", "bird"]  # original ordering, not request ordering
    assert subset.name == concept_set.name
    assert subset.description == concept_set.description
    assert subset.prompt_templates == concept_set.prompt_templates
    assert subset.source_path == concept_set.source_path

    with pytest.raises(ConfigError, match="unknown concepts requested"):
        concept_set.subset(["rain", "thunder"])
    # A subset that would leave fewer than two concepts is invalid.
    with pytest.raises(ConfigError, match="at least two concepts"):
        concept_set.subset(["rain"])


def test_include_and_exclude_filters(tmp_path) -> None:
    path = _write_yaml(tmp_path, CONCEPT_PAYLOAD)

    selected = ConceptSet.from_yaml(path, include=["rain", "wind", "bird"], exclude=["wind"])
    assert selected.ids == ["rain", "bird"]

    selected = ConceptSet.from_yaml(path, include=["bird", "rain"])
    assert selected.ids == ["rain", "bird"]

    with pytest.raises(ConfigError, match="at least two"):
        ConceptSet.from_yaml(path, include=["rain"])
    with pytest.raises(ConfigError, match="at least two"):
        ConceptSet.from_yaml(path, exclude=["rain", "wind"])


def test_prompt_template_validation(tmp_path) -> None:
    missing_placeholder = dict(CONCEPT_PAYLOAD)
    missing_placeholder["prompt_templates"] = ["the sound of nothing"]
    path = _write_yaml(tmp_path, missing_placeholder, name="bad_template.yaml")
    with pytest.raises(ConfigError, match=r"must contain '\{label\}'"):
        ConceptSet.from_yaml(path)

    rain = Concept(id="rain", label="rain")
    wind = Concept(id="wind", label="wind")
    with pytest.raises(ConfigError, match="at least one prompt template"):
        ConceptSet(concepts=(rain, wind), prompt_templates=())

    # An explicit override wins over the templates stored in the file.
    override = ConceptSet.from_yaml(_write_yaml(tmp_path, CONCEPT_PAYLOAD), prompt_templates=["{label}!"])
    assert override.prompt_templates == ("{label}!",)
    assert override.prompts("rain") == ["rain!"]


def test_concept_validation_and_surface_forms() -> None:
    with pytest.raises(ConfigError, match="id must be non-empty"):
        Concept(id="", label="rain")
    with pytest.raises(ConfigError, match="empty label"):
        Concept(id="rain", label="   ")
    with pytest.raises(ConfigError, match="must not contain spaces"):
        Concept(id="heavy rain", label="rain")

    assert Concept(id="rain", label="rain").lm_token == "rain"
    assert Concept(id="heavy", label="heavy rain shower").lm_token == "heavy"
    assert Concept(id="heavy", label="heavy rain shower", token="downpour").lm_token == "downpour"
    assert Concept(id="rain", label="rain").prompt("{label} ({id})") == "rain (rain)"

    payload = Concept(id="rain", label="rain", category="weather", aliases=("drizzle",), token="rain").to_dict()
    assert payload["id"] == "rain"
    assert payload["aliases"] == ["drizzle"]
    assert payload["token"] == "rain"


def test_from_concepts_and_missing_file(tmp_path) -> None:
    rain = Concept(id="rain", label="rain")
    wind = Concept(id="wind", label="wind")
    concept_set = ConceptSet.from_concepts([rain, wind], name="custom")
    assert concept_set.ids == ["rain", "wind"]
    assert concept_set.name == "custom"
    assert len(concept_set.prompt_templates) >= 1
    assert all("{label}" in template for template in concept_set.prompt_templates)
    assert concept_set.fingerprint()

    with pytest.raises(ConfigError, match="not found"):
        ConceptSet.from_yaml(tmp_path / "absent.yaml")

    root_not_mapping = tmp_path / "root.yaml"
    root_not_mapping.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="root must be a mapping"):
        ConceptSet.from_yaml(root_not_mapping)
