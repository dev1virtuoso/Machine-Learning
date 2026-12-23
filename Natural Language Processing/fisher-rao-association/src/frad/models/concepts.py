"""Concept vocabulary: the coordinates of the association manifold.

A concept is a named region of semantic space.  It carries three strings:

* ``id``    - stable machine key used everywhere (never shown to a model);
* ``label`` - human/model-facing phrase used in text prompts;
* ``token`` - optional single word used when a language model must emit the
  concept as one token (Qwen backend).

The YAML format is intentionally boring: a list of concepts plus prompt
templates.  That keeps the vocabulary auditable and diff-able, which matters for
a theory whose predictions depend on the concept set.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import yaml

from ..errors import ConfigError

__all__ = ["Concept", "ConceptSet"]


@dataclass(frozen=True)
class Concept:
    """One concept in the vocabulary."""

    id: str
    label: str
    category: str = "general"
    description: str | None = None
    token: str | None = None
    aliases: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ConfigError("concept id must be non-empty")
        if not self.label or not self.label.strip():
            raise ConfigError(f"concept {self.id!r} has an empty label")
        if " " in self.id:
            raise ConfigError(f"concept id {self.id!r} must not contain spaces")

    @property
    def lm_token(self) -> str:
        """Single-word surface form used for next-token scoring."""
        if self.token:
            return self.token
        return self.label.split()[0]

    def prompt(self, template: str) -> str:
        return template.format(label=self.label, id=self.id)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "category": self.category,
            "description": self.description,
            "token": self.token,
            "aliases": list(self.aliases),
            "metadata": dict(self.metadata),
        }


@dataclass
class ConceptSet:
    """An ordered, validated collection of concepts."""

    concepts: tuple[Concept, ...]
    name: str = "concepts"
    description: str = ""
    prompt_templates: tuple[str, ...] = ("the sound of {label}", "a recording of {label}", "{label}")
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if len(self.concepts) < 2:
            raise ConfigError("a concept set needs at least two concepts")
        ids = [c.id for c in self.concepts]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ConfigError(f"duplicate concept ids: {sorted(duplicates)}")
        if not self.prompt_templates:
            raise ConfigError("at least one prompt template is required")

    # --------------------------------------------------------------- dunder
    def __len__(self) -> int:
        return len(self.concepts)

    def __iter__(self) -> Iterator[Concept]:
        return iter(self.concepts)

    def __getitem__(self, index: int) -> Concept:
        return self.concepts[index]

    def __contains__(self, concept_id: object) -> bool:
        return concept_id in self.index

    @property
    def ids(self) -> list[str]:
        return [c.id for c in self.concepts]

    @property
    def labels(self) -> list[str]:
        return [c.label for c in self.concepts]

    @property
    def index(self) -> dict[str, int]:
        return {c.id: i for i, c in enumerate(self.concepts)}

    def label_of(self, concept_id: str) -> str:
        return self.concepts[self.index[concept_id]].label

    def subset(self, ids: Sequence[str]) -> ConceptSet:
        wanted = set(ids)
        missing = wanted - set(self.index)
        if missing:
            raise ConfigError(f"unknown concepts requested: {sorted(missing)}")
        return ConceptSet(
            concepts=tuple(c for c in self.concepts if c.id in wanted),
            name=self.name,
            description=self.description,
            prompt_templates=self.prompt_templates,
            source_path=self.source_path,
        )

    def prompts(self, concept: Concept | str) -> list[str]:
        if isinstance(concept, str):
            concept = self.concepts[self.index[concept]]
        return [template.format(label=concept.label, id=concept.id) for template in self.prompt_templates]

    def all_prompts(self) -> list[list[str]]:
        """Prompts per concept, ``(C, n_templates)`` nested list."""
        return [self.prompts(c) for c in self.concepts]

    def fingerprint(self) -> str:
        """Content hash used to cache prepared model-side concept tensors."""
        digest = hashlib.sha1()
        for concept in self.concepts:
            digest.update(concept.id.encode())
            digest.update(concept.label.encode())
        for template in self.prompt_templates:
            digest.update(template.encode())
        return digest.hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "prompt_templates": list(self.prompt_templates),
            "n_concepts": len(self),
            "concepts": [c.to_dict() for c in self.concepts],
            "fingerprint": self.fingerprint(),
        }

    # --------------------------------------------------------------- loading
    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
        prompt_templates: Iterable[str] | None = None,
    ) -> ConceptSet:
        path = Path(path).expanduser()
        if not path.exists():
            raise ConfigError(f"concept file not found: {path}")
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ConfigError("concept file root must be a mapping with a 'concepts' key")
        raw_concepts = payload.get("concepts")
        if not isinstance(raw_concepts, list) or not raw_concepts:
            raise ConfigError(f"concept file {path} has no concepts")
        concepts: list[Concept] = []
        for item in raw_concepts:
            if not isinstance(item, dict):
                raise ConfigError(f"concept entry must be a mapping, got {type(item).__name__}")
            concepts.append(
                Concept(
                    id=str(item["id"]),
                    label=str(item.get("label", item["id"])),
                    category=str(item.get("category", "general")),
                    description=item.get("description"),
                    token=item.get("token"),
                    aliases=tuple(item.get("aliases", ()) or ()),
                    metadata=dict(item.get("metadata", {}) or {}),
                )
            )
        selected = concepts
        include_set = set(include or [])
        exclude_set = set(exclude or [])
        if include_set:
            selected = [c for c in selected if c.id in include_set]
        if exclude_set:
            selected = [c for c in selected if c.id not in exclude_set]
        if len(selected) < 2:
            raise ConfigError(f"a concept set needs at least two concepts; selection left {len(selected)}")
        templates = tuple(prompt_templates or payload.get("prompt_templates") or cls.__dataclass_fields__["prompt_templates"].default)
        for template in templates:
            if "{label}" not in template:
                raise ConfigError(f"prompt template must contain '{{label}}': {template!r}")
        return cls(
            concepts=tuple(selected),
            name=str(payload.get("name", path.stem)),
            description=str(payload.get("description", "")),
            prompt_templates=templates,
            source_path=path,
        )

    @classmethod
    def from_concepts(
        cls,
        concepts: Sequence[Concept],
        name: str = "custom",
        prompt_templates: Sequence[str] | None = None,
    ) -> ConceptSet:
        templates = tuple(prompt_templates or cls.__dataclass_fields__["prompt_templates"].default)
        return cls(concepts=tuple(concepts), name=name, prompt_templates=templates)
