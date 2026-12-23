"""Dataset adapters: turn public audio corpora into FRAD manifests.

Every adapter returns the same pair ``(ConceptSet, list[ManifestItem])`` so the
rest of the package never needs to know which corpus produced a clip.  The
adapters are read-only and network-free by default; :func:`ensure_esc50` is the
only function that downloads, and callers must invoke it explicitly.

Supported corpora
-----------------
* **ESC-50** (:func:`load_esc50`) -- 50 environmental-sound classes, 40 clips
  each, 5-second 44.1 kHz recordings.  Official fold 5 is used as the test split.
* **Google Speech Commands** (:func:`load_speech_commands`) -- one concept per
  spoken keyword; ``testing_list.txt`` is honoured when present.

Audio is decoded lazily with :func:`materialize_clips`; a manifest is enough to
describe a corpus, so loading metadata costs no I/O beyond a CSV/file listing.
"""

from __future__ import annotations

import csv
import re
import shutil
import stat
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable, Sequence

from ..errors import DataError
from ..models.concepts import Concept, ConceptSet
from ..types import AudioClip
from .manifest import ManifestItem, split_train_test

__all__ = [
    "ESC50_URL",
    "slugify",
    "load_esc50",
    "load_speech_commands",
    "materialize_clips",
    "ensure_esc50",
    "safe_extract_zip",
]

#: Canonical download URL for the ESC-50 corpus (GitHub archive of ``master``).
ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"

#: Columns required in ``meta/esc50.csv``.
_ESC50_COLUMNS: tuple[str, ...] = ("filename", "fold", "target", "category")

#: Directories that are never treated as speech-command classes.
_SPEECH_COMMANDS_IGNORED_DIRS = frozenset({"_background_noise_", "_invalid", "background_noise"})

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    """Turn a human label into a stable, space-free concept id.

    ``"Car Horn"`` -> ``"car_horn"``, ``"glass breaking"`` -> ``"glass_breaking"``.
    """
    if not isinstance(value, str):
        raise DataError(f"cannot slugify non-string value {value!r}")
    slug = _SLUG_RE.sub("_", value.strip().lower()).strip("_")
    if not slug:
        raise DataError(f"cannot derive a concept id from {value!r}")
    return slug


def _make_concepts(
    labels: Sequence[str],
    *,
    name: str,
    category: str,
    description: str = "",
) -> ConceptSet:
    """Build a validated :class:`ConceptSet`, rejecting slug collisions."""
    concepts: list[Concept] = []
    seen: dict[str, str] = {}
    for label in labels:
        concept_id = slugify(label)
        if concept_id in seen:
            raise DataError(
                f"concept ids collide for labels {seen[concept_id]!r} and {label!r}: {concept_id!r}"
            )
        seen[concept_id] = label
        concepts.append(
            Concept(
                id=concept_id,
                label=label,
                category=category,
                metadata={"source_label": label},
            )
        )
    if len(concepts) < 2:
        raise DataError(
            f"dataset {name!r} exposes {len(concepts)} concept(s); a ConceptSet needs at least two"
        )
    return ConceptSet(concepts=tuple(concepts), name=name, description=description)


def _check_unique_ids(items: Sequence[ManifestItem]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for item in items:
        if item.id in seen:
            duplicates.append(item.id)
        seen.add(item.id)
    if duplicates:
        raise DataError(f"dataset contains duplicate item ids: {sorted(set(duplicates))[:10]}")


# --------------------------------------------------------------------- ESC-50
def _resolve_esc50_root(root: Path) -> Path:
    """Find the directory that actually contains ``meta/esc50.csv``."""
    candidates = (root, root / "ESC-50-master", root / "ESC-50")
    for candidate in candidates:
        if (candidate / "meta" / "esc50.csv").is_file():
            return candidate
    raise DataError(
        f"ESC-50 layout not found under {root}: expected '<root>/meta/esc50.csv' and '<root>/audio/'. "
        "Run ensure_esc50(root) to download the corpus, or point root at the extracted dataset."
    )


def _read_esc50_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        missing = [column for column in _ESC50_COLUMNS if column not in fieldnames]
        if missing:
            raise DataError(f"{csv_path}: missing required column(s) {missing}; found {fieldnames}")
        return [dict(row) for row in reader]


def load_esc50(
    root: str | Path,
    *,
    validate: bool = True,
    test_fold: int | None = 5,
    folds: Iterable[int] | None = None,
) -> tuple[ConceptSet, list[ManifestItem]]:
    """Load ESC-50 metadata into a concept set plus manifest.

    One concept is created per ESC-50 category (``id = slugified category``,
    ``label = category``) using the default FRAD prompt templates.  ESC-50 ships
    5 folds; by convention ``test_fold=5`` becomes the test split and every other
    fold becomes train.  Manifest order follows ``meta/esc50.csv``.

    Parameters
    ----------
    root:
        Dataset root containing ``meta/esc50.csv`` and ``audio/``.  A
        ``root/ESC-50-master`` layout (as produced by the GitHub archive) is
        auto-detected.
    validate:
        Verify that each referenced WAV exists (default true).
    test_fold:
        Fold assigned to ``split="test"``; ``None`` leaves every split unset.
    folds:
        Optional fold filter for cross-validation subsets.

    Returns
    -------
    tuple[ConceptSet, list[ManifestItem]]
    """
    root = Path(root).expanduser()
    if not root.exists():
        raise DataError(f"ESC-50 root not found: {root} (run ensure_esc50(root) to download it)")
    dataset_root = _resolve_esc50_root(root)
    csv_path = dataset_root / "meta" / "esc50.csv"
    rows = _read_esc50_rows(csv_path)
    if not rows:
        raise DataError(f"{csv_path}: no rows found")
    wanted_folds = {int(fold) for fold in folds} if folds is not None else None

    label_by_slug: dict[str, str] = {}
    target_by_slug: dict[str, int] = {}
    items: list[ManifestItem] = []
    for row in rows:
        filename = (row.get("filename") or "").strip()
        category = (row.get("category") or "").strip()
        if not filename or not category:
            raise DataError(f"{csv_path}: row is missing filename/category: {row!r}")
        try:
            fold = int((row.get("fold") or "").strip())
            target = int((row.get("target") or "").strip())
        except ValueError as exc:
            raise DataError(f"{csv_path}: malformed fold/target in row {row!r}") from exc
        if wanted_folds is not None and fold not in wanted_folds:
            continue
        concept_id = slugify(category)
        label_by_slug.setdefault(concept_id, category)
        target_by_slug[concept_id] = min(target, target_by_slug.get(concept_id, target))
        audio_path = dataset_root / "audio" / filename
        if validate and not audio_path.is_file():
            raise DataError(f"audio file not found: {audio_path} (from {csv_path.name}, filename={filename!r})")
        split = None if test_fold is None else ("test" if fold == int(test_fold) else "train")
        items.append(
            ManifestItem(
                id=Path(filename).stem,
                audio_path=audio_path.resolve(),
                concept_id=concept_id,
                split=split,
                metadata={"fold": fold, "target": target, "category": category, "filename": filename},
            )
        )
    if not items:
        raise DataError(f"{csv_path}: fold filter {sorted(wanted_folds or [])} selected no clips")
    _check_unique_ids(items)
    ordered_labels = [
        label_by_slug[concept_id]
        for concept_id in sorted(label_by_slug, key=lambda cid: (target_by_slug[cid], cid))
    ]
    concept_set = _make_concepts(
        ordered_labels,
        name="esc50",
        category="esc50",
        description="ESC-50 environmental sound classes (one concept per category).",
    )
    return concept_set, items


# ---------------------------------------------------------- speech commands
def _read_list_file(path: Path) -> set[str]:
    """Read a speech-commands ``*_list.txt`` into POSIX relative paths."""
    entries: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            entries.add(Path(stripped).as_posix())
    return entries


def load_speech_commands(
    root: str | Path,
    *,
    validate: bool = True,
    words: Iterable[str] | None = None,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[ConceptSet, list[ManifestItem]]:
    """Load Google Speech Commands (a folder-per-word layout) into a manifest.

    The layout expected is the stock distribution::

        <root>/yes/0a7c2a8d_nohash_0.wav
        <root>/no/...wav
        <root>/testing_list.txt        # optional, official test split
        <root>/validation_list.txt     # optional

    One concept is created per keyword directory.  When ``testing_list.txt`` is
    present it defines the test split (validation clips stay in train); otherwise
    a stratified deterministic split is produced with :func:`split_train_test`.
    """
    root = Path(root).expanduser()
    if not root.exists():
        raise DataError(f"speech-commands root not found: {root}")
    if not root.is_dir():
        raise DataError(f"speech-commands root is not a directory: {root}")
    requested = {str(word).strip() for word in words} if words is not None else None
    word_dirs: dict[str, Path] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name in _SPEECH_COMMANDS_IGNORED_DIRS:
            continue
        if requested is not None and child.name not in requested:
            continue
        if any(child.glob("*.wav")):
            word_dirs[child.name] = child
    if len(word_dirs) < 2:
        raise DataError(
            f"speech-commands root {root} exposes {len(word_dirs)} word folder(s); "
            "expected one folder per spoken keyword containing .wav files"
        )
    testing_list = root / "testing_list.txt"
    official_test = _read_list_file(testing_list) if testing_list.is_file() else None

    items: list[ManifestItem] = []
    for word, directory in sorted(word_dirs.items()):
        concept_id = slugify(word)
        for wav_path in sorted(directory.glob("*.wav")):
            relative = wav_path.relative_to(root).as_posix()
            if validate and not wav_path.is_file():
                raise DataError(f"audio file not found: {wav_path}")
            if official_test is not None:
                split: str | None = "test" if relative in official_test else "train"
            else:
                split = None
            items.append(
                ManifestItem(
                    id=Path(relative).with_suffix("").as_posix(),
                    audio_path=wav_path.resolve(),
                    concept_id=concept_id,
                    split=split,
                    metadata={"word": word, "relative_path": relative},
                )
            )
    if not items:
        raise DataError(f"speech-commands root {root}: no .wav clips found in selected word folders")
    _check_unique_ids(items)
    concept_set = _make_concepts(
        sorted(word_dirs),
        name="speech_commands",
        category="speech_commands",
        description="Google Speech Commands keyword classes (one concept per word).",
    )
    if official_test is None:
        train, test = split_train_test(items, test_fraction=test_fraction, seed=seed)
        items = sorted(train + test, key=lambda item: item.id)
    return concept_set, items


# ------------------------------------------------------------------ decoding
def materialize_clips(
    items: Sequence[ManifestItem],
    limit: int | None = None,
    *,
    target_sr: int | None = None,
) -> list[AudioClip]:
    """Decode manifest items into :class:`~frad.types.AudioClip` objects.

    Each clip carries ``label = concept_id`` and a ``metadata`` copy augmented
    with ``concept_id``, ``split`` and ``manifest_id`` so downstream code can
    trace every embedding back to its manifest line.

    Parameters
    ----------
    items:
        Manifest items to decode (order is preserved).
    limit:
        Optional cap on the number of clips returned (useful for smoke tests).
    target_sr:
        Optional resampling target; ESC-50 clips are 44.1 kHz and CLAP expects
        48 kHz, so this is the natural place to convert.
    """
    if limit is not None:
        limit = int(limit)
        if limit < 0:
            raise DataError(f"limit must be non-negative, got {limit}")
        items = list(items)[:limit]
    clips: list[AudioClip] = []
    for item in items:
        clip = AudioClip.from_file(item.audio_path, target_sr=target_sr, id=item.id)
        clip.label = item.concept_id
        clip.metadata = {
            **item.metadata,
            "concept_id": item.concept_id,
            "split": item.split,
            "manifest_id": item.id,
        }
        clips.append(clip)
    return clips


# ---------------------------------------------------------------- downloader
def safe_extract_zip(archive: str | Path, destination: str | Path) -> Path:
    """Extract a zip archive, rejecting path traversal and unsafe symlinks.

    Returns the destination directory.  Extraction is atomic per entry but the
    caller is responsible for using a disposable destination when the archive is
    untrusted (as GitHub archives are).
    """
    archive = Path(archive).expanduser()
    destination = Path(destination).expanduser()
    if not archive.is_file():
        raise DataError(f"zip archive not found: {archive}")
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            # Normalise Windows separators before inspecting the member path.
            name = member.filename.replace("\\", "/")
            member_path = Path(name)
            if not name or member_path.is_absolute() or ".." in member_path.parts:
                raise DataError(f"unsafe path in archive {archive.name}: {member.filename!r}")
            target = (destination / member_path).resolve()
            if not target.is_relative_to(destination_root):
                raise DataError(f"unsafe path in archive {archive.name}: {member.filename!r}")
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise DataError(f"archive {archive.name} contains a symbolic link: {member.filename!r}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)
    return destination


def ensure_esc50(
    root: str | Path = "data/esc50",
    *,
    url: str = ESC50_URL,
    force: bool = False,
) -> Path:
    """Ensure an extracted ESC-50 corpus exists under ``root`` and return it.

    The download is an explicit, network-using operation (plain ``urllib``, no
    extra dependency).  If the corpus is already present the function is a no-op
    unless ``force=True``.  The archive is extracted with
    :func:`safe_extract_zip` into a temporary directory and only then moved into
    place, so an interrupted download cannot leave a half-populated corpus.

    Raises
    ------
    DataError
        If the download fails or the extracted tree has no ``meta/esc50.csv``.
    """
    root = Path(root).expanduser()
    if not force:
        try:
            return _resolve_esc50_root(root)
        except DataError:
            pass
    root.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - explicit user opt-in
            payload = response.read()
    except Exception as exc:  # pragma: no cover - network dependent
        raise DataError(f"failed to download ESC-50 from {url}: {exc}") from exc
    with tempfile.TemporaryDirectory(prefix="frad-esc50-") as tmp:
        archive_path = Path(tmp) / "esc50.zip"
        archive_path.write_bytes(payload)
        extract_dir = Path(tmp) / "extract"
        safe_extract_zip(archive_path, extract_dir)
        children = [child for child in extract_dir.iterdir() if child.name != "__MACOSX"]
        source = children[0] if len(children) == 1 and children[0].is_dir() else extract_dir
        root.mkdir(parents=True, exist_ok=True)
        for child in source.iterdir():
            if child.name == "__MACOSX":
                continue
            target = root / child.name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
            shutil.move(str(child), str(target))
    if not (root / "meta" / "esc50.csv").is_file():
        raise DataError(f"ESC-50 extraction did not produce {root / 'meta' / 'esc50.csv'}")
    return root
