"""JSONL manifests: the auditable record of which audio belongs to which concept.

A manifest is line-oriented JSON so it can be generated, diffed, streamed and
regenerated without a schema migration.  Every line describes exactly one clip:

.. code-block:: json

    {"id": "1-100032-A-0", "audio_path": "audio/1-100032-A-0.wav",
     "concept_id": "dog", "split": "train", "metadata": {"fold": 1}}

``audio_path`` is *relative to the manifest's parent directory* whenever the
audio lives inside the dataset tree.  That keeps a dataset relocatable as long
as the tree moves together; absolute paths are preserved verbatim so a manifest
can also point at a shared corpus.  Loading resolves every path back to an
absolute ``Path`` and, by default, verifies that the audio actually exists.

The manifest deliberately stores no waveform data: clips are decoded on demand
by :func:`frad.data.loaders.materialize_clips`.
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np

from ..errors import DataError
from ..models.concepts import ConceptSet

__all__ = [
    "ManifestItem",
    "load_manifest",
    "save_manifest",
    "split_train_test",
    "group_by_concept",
    "manifest_stats",
]

#: Valid values of :attr:`ManifestItem.split`.
SPLITS: tuple[str, ...] = ("train", "test")

#: The complete set of top-level keys allowed on a manifest line.
MANIFEST_FIELDS: tuple[str, ...] = ("id", "audio_path", "concept_id", "split", "metadata")

_REQUIRED_FIELDS: tuple[str, ...] = ("id", "audio_path", "concept_id")


def _serialize_path(audio_path: Path, base_dir: Path | None) -> str:
    """Render ``audio_path`` relative to ``base_dir`` when that stays inside it.

    Both sides are resolved first so symlinked temp directories (``/var`` ->
    ``/private/var`` on macOS) still produce portable relative paths.
    """
    path = Path(audio_path)
    if base_dir is None:
        return str(path)
    try:
        relative = Path(os.path.relpath(path.resolve(), Path(base_dir).resolve()))
    except (ValueError, OSError):  # pragma: no cover - different Windows drives
        return str(path)
    if relative.is_absolute() or any(part == ".." for part in relative.parts):
        return str(path)
    return relative.as_posix()


def _resolve_path(value: Any, base_dir: Path) -> Path:
    """Resolve a serialised ``audio_path`` against the manifest directory."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise DataError("audio_path must be a non-empty string")
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path.resolve()


@dataclass
class ManifestItem:
    """One labelled audio clip.

    Parameters
    ----------
    id:
        Dataset-wide unique identifier (becomes :attr:`frad.types.AudioClip.id`).
    audio_path:
        Path to the audio file.  Loaded manifests always carry an absolute path.
    concept_id:
        Id of the concept this clip belongs to; must exist in the ``ConceptSet``.
    split:
        ``"train"``, ``"test"`` or ``None`` when no split has been assigned yet.
    metadata:
        Free-form JSON-serialisable payload (fold, source URL, speaker, ...).
    """

    id: str
    audio_path: Path
    concept_id: str
    split: Literal["train", "test"] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("id", "concept_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise DataError(f"manifest item {name!r} must be a non-empty string, got {value!r}")
        if self.split is not None and self.split not in SPLITS:
            raise DataError(f"manifest item {self.id!r} has invalid split {self.split!r}; expected one of {SPLITS} or None")
        if not isinstance(self.audio_path, (str, Path)):
            raise DataError(f"manifest item {self.id!r} has a non-path audio_path: {self.audio_path!r}")
        self.audio_path = Path(self.audio_path).expanduser()
        if self.metadata is None:
            self.metadata = {}
        if not isinstance(self.metadata, dict):
            raise DataError(f"manifest item {self.id!r} metadata must be a JSON object, got {type(self.metadata).__name__}")

    # ------------------------------------------------------------------ io
    def to_dict(self, base_dir: str | Path | None = None) -> dict[str, Any]:
        """Serialise to the manifest-line schema.

        ``base_dir`` is the directory the manifest lives in; relative audio paths
        are emitted when the file is inside that directory.
        """
        base = Path(base_dir).expanduser() if base_dir is not None else None
        return {
            "id": self.id,
            "audio_path": _serialize_path(self.audio_path, base),
            "concept_id": self.concept_id,
            "split": self.split,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], base_dir: str | Path) -> ManifestItem:
        """Validate one decoded JSON line and resolve its audio path."""
        if not isinstance(payload, dict):
            raise DataError(f"manifest line must be a JSON object, got {type(payload).__name__}")
        missing = [key for key in _REQUIRED_FIELDS if key not in payload]
        if missing:
            raise DataError(f"manifest line is missing required field(s) {missing}")
        unknown = sorted(set(payload) - set(MANIFEST_FIELDS))
        if unknown:
            raise DataError(f"manifest line has unknown field(s) {unknown}; allowed: {list(MANIFEST_FIELDS)}")
        metadata = payload.get("metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise DataError("manifest line 'metadata' must be a JSON object")
        return cls(
            id=payload["id"],
            audio_path=_resolve_path(payload["audio_path"], Path(base_dir).expanduser()),
            concept_id=payload["concept_id"],
            split=payload.get("split"),
            metadata=metadata,
        )


def load_manifest(
    path: str | Path,
    *,
    validate: bool = True,
    concept_set: ConceptSet | None = None,
) -> list[ManifestItem]:
    """Load a JSONL manifest.

    Parameters
    ----------
    path:
        Manifest file.  Relative ``audio_path`` values resolve against its parent
        directory.
    validate:
        When true (default) every referenced audio file must exist; when false
        the manifest is only structurally validated, which is useful for
        inspecting manifests before the audio is staged.
    concept_set:
        Optional vocabulary.  When given, any ``concept_id`` outside the set is
        rejected, which catches label drift between the corpus and the prompts.

    Raises
    ------
    DataError
        For missing files, malformed lines, duplicate item ids, missing audio or
        unknown concept ids.  Messages carry ``<path>:<line>`` locations.
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise DataError(f"manifest not found: {path}")
    if not path.is_file():
        raise DataError(f"manifest path is not a file: {path}")
    base_dir = path.parent
    items: list[ManifestItem] = []
    seen: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            try:
                item = ManifestItem.from_dict(payload, base_dir)
            except DataError as exc:
                raise DataError(f"{path}:{lineno}: {exc}") from exc
            if item.id in seen:
                raise DataError(f"{path}:{lineno}: duplicate manifest id {item.id!r} (first seen on line {seen[item.id]})")
            seen[item.id] = lineno
            if concept_set is not None and item.concept_id not in concept_set:
                raise DataError(
                    f"{path}:{lineno}: unknown concept id {item.concept_id!r} "
                    f"(not in concept set {concept_set.name!r})"
                )
            if validate and not item.audio_path.exists():
                raise DataError(f"{path}:{lineno}: audio file not found: {item.audio_path}")
            items.append(item)
    return items


def save_manifest(
    items: Iterable[ManifestItem],
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Write ``items`` as JSONL and return the manifest path.

    Audio paths are made relative to ``base_dir`` (default: the manifest's parent
    directory) when possible, so generated manifests stay portable.  Parent
    directories are created automatically.
    """
    path = Path(path).expanduser()
    base = Path(base_dir).expanduser() if base_dir is not None else path.parent
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            if item.id in seen:
                raise DataError(f"duplicate manifest id {item.id!r}; one id may appear only once")
            seen.add(item.id)
            handle.write(json.dumps(item.to_dict(base_dir=base), ensure_ascii=False) + "\n")
    return path


def split_train_test(
    items: Sequence[ManifestItem],
    *,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[list[ManifestItem], list[ManifestItem]]:
    """Deterministically split items into train/test, stratified by concept.

    The split is a pure function of the *multiset* of items, ``test_fraction``
    and ``seed``: reordering the input cannot change the result.  Within each
    concept, items are sorted by id and shuffled by a NumPy generator seeded with
    ``seed``; every concept with at least two clips contributes at least one
    train and one test clip.  Returned copies carry ``split`` set to
    ``"train"``/``"test"`` and are sorted by id.

    Parameters
    ----------
    items:
        Manifest items to partition.  The input objects are not mutated.
    test_fraction:
        Target fraction of the data in the test split, in ``[0, 1)``.
    seed:
        RNG seed; the same seed always reproduces the same split.
    """
    if not 0.0 <= float(test_fraction) < 1.0:
        raise DataError(f"test_fraction must lie in [0, 1), got {test_fraction!r}")
    grouped: dict[str, list[ManifestItem]] = {}
    for item in items:
        grouped.setdefault(item.concept_id, []).append(item)
    rng = np.random.default_rng(int(seed))
    train: list[ManifestItem] = []
    test: list[ManifestItem] = []
    for concept_id in sorted(grouped):
        group = sorted(grouped[concept_id], key=lambda item: item.id)
        n_items = len(group)
        n_test = int(round(float(test_fraction) * n_items))
        if test_fraction > 0.0 and n_items >= 2:
            # keep at least one train and one test clip per concept
            n_test = min(max(n_test, 1), n_items - 1)
        else:
            n_test = 0
        permutation = rng.permutation(n_items)
        test_indices = set(permutation[:n_test].tolist())
        for index, item in enumerate(group):
            if index in test_indices:
                test.append(dataclasses.replace(item, split="test"))
            else:
                train.append(dataclasses.replace(item, split="train"))
    train.sort(key=lambda item: item.id)
    test.sort(key=lambda item: item.id)
    return train, test


def group_by_concept(items: Iterable[ManifestItem]) -> dict[str, list[ManifestItem]]:
    """Group items by ``concept_id``, preserving order within each group."""
    grouped: dict[str, list[ManifestItem]] = {}
    for item in items:
        grouped.setdefault(item.concept_id, []).append(item)
    return grouped


def manifest_stats(items: Sequence[ManifestItem]) -> dict[str, Any]:
    """Compact, JSON-serialisable summary for run logs and experiment reports."""
    per_concept: dict[str, int] = {}
    per_split = {"train": 0, "test": 0, "unassigned": 0}
    for item in items:
        per_concept[item.concept_id] = per_concept.get(item.concept_id, 0) + 1
        if item.split is None:
            per_split["unassigned"] += 1
        else:
            per_split[item.split] += 1
    return {
        "n_items": len(items),
        "n_concepts": len(per_concept),
        "n_train": per_split["train"],
        "n_test": per_split["test"],
        "n_unassigned": per_split["unassigned"],
        "per_concept": dict(sorted(per_concept.items())),
    }
