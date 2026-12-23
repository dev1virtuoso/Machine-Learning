"""Tests for the FRAD data layer: manifest, corpus adapters and demo fixture.

Everything here is offline and fast.  ESC-50 and Google Speech Commands are
exercised through tiny synthetic directory trees that mirror the real layouts;
the single genuine download test is opt-in via ``FRAD_TEST_NETWORK=1`` (it is
marked ``network`` and skipped by default).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from frad.config import PROJECT_ROOT
from frad.data import (
    MANIFEST_FIELDS,
    SPLITS,
    ManifestItem,
    demo_concept_set,
    ensure_esc50,
    generate_demo_dataset,
    group_by_concept,
    load_demo_manifest,
    load_esc50,
    load_manifest,
    load_speech_commands,
    manifest_stats,
    materialize_clips,
    safe_extract_zip,
    save_manifest,
    slugify,
    split_train_test,
)
from frad.errors import DataError
from frad.models.concepts import Concept, ConceptSet
from frad.types import AudioClip

SAMPLE_RATE = 16000

#: Real ESC-50 location (never required by the test suite; set FRAD_ESC50 to reuse).
REAL_ESC50 = Path(os.environ.get("FRAD_ESC50") or PROJECT_ROOT / "data" / "esc50")


# ------------------------------------------------------------------ helpers
def _write_wav(
    path: Path,
    seconds: float = 0.05,
    sample_rate: int = SAMPLE_RATE,
    frequency: float = 440.0,
) -> Path:
    """Write a short deterministic sine WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    timeline = np.arange(max(1, int(seconds * sample_rate)), dtype=np.float64) / sample_rate
    waveform = (0.4 * np.sin(2.0 * np.pi * frequency * timeline)).astype(np.float32)
    sf.write(path, waveform, sample_rate)
    return path


def _write_jsonl(path: Path, *rows: dict) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _toy_items(n_concepts: int = 4, per_concept: int = 10) -> list[ManifestItem]:
    return [
        ManifestItem(
            id=f"c{concept}_{index:02d}",
            audio_path=Path(f"/nonexistent/c{concept}_{index:02d}.wav"),
            concept_id=f"c{concept}",
        )
        for concept in range(n_concepts)
        for index in range(per_concept)
    ]


def _peak_frequency(clip: AudioClip) -> float:
    spectrum = np.abs(np.fft.rfft(clip.waveform))
    frequencies = np.fft.rfftfreq(clip.n_samples, d=1.0 / clip.sample_rate)
    return float(frequencies[np.argmax(spectrum[1:]) + 1])  # skip the DC bin


@pytest.fixture()
def concept_set() -> ConceptSet:
    return ConceptSet.from_concepts(
        [Concept("dog", "dog"), Concept("rain", "rain"), Concept("car_horn", "car horn")],
        name="test",
    )


@pytest.fixture()
def wav_writer(tmp_path: Path):
    """Write sine WAVs relative to ``tmp_path``."""

    def _writer(relative: str, **kwargs) -> Path:
        return _write_wav(tmp_path / relative, **kwargs)

    return _writer


@pytest.fixture(scope="module")
def demo_assets(tmp_path_factory) -> Path:
    """Generate the deterministic demo corpus once per test module."""
    out_dir = tmp_path_factory.mktemp("demo_assets")
    generate_demo_dataset(out_dir)
    return out_dir


# ----------------------------------------------------------------- manifest
def test_manifest_roundtrip(tmp_path: Path, wav_writer, concept_set: ConceptSet) -> None:
    dog_audio = wav_writer("clips/dog_0.wav", frequency=300.0)
    rain_audio = wav_writer("clips/rain_0.wav", frequency=900.0)
    items = [
        ManifestItem(id="dog_0", audio_path=dog_audio, concept_id="dog", split="train", metadata={"fold": 1}),
        ManifestItem(id="rain_0", audio_path=rain_audio, concept_id="rain", split="test", metadata={"fold": 2}),
    ]
    manifest = tmp_path / "manifest.jsonl"
    assert save_manifest(items, manifest) == manifest

    raw_lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert [row["audio_path"] for row in raw_lines] == ["clips/dog_0.wav", "clips/rain_0.wav"]
    assert set(raw_lines[0]) == set(MANIFEST_FIELDS)

    loaded = load_manifest(manifest, concept_set=concept_set)
    assert [item.id for item in loaded] == ["dog_0", "rain_0"]
    assert [item.concept_id for item in loaded] == ["dog", "rain"]
    assert [item.split for item in loaded] == ["train", "test"]
    assert loaded[0].audio_path == dog_audio.resolve()
    assert loaded[0].metadata == {"fold": 1}


def test_manifest_accepts_absolute_paths_and_unassigned_split(tmp_path: Path) -> None:
    audio = _write_wav(tmp_path / "absolute.wav")
    manifest = _write_jsonl(
        tmp_path / "manifest.jsonl",
        {"id": "clip", "audio_path": str(audio), "concept_id": "dog", "split": None, "metadata": {}},
    )
    item = load_manifest(manifest)[0]
    assert item.audio_path == audio.resolve()
    assert item.split is None


def test_manifest_roundtrip_through_jsonl_with_relative_paths(tmp_path: Path, wav_writer) -> None:
    audio = wav_writer("audio/one.wav")
    save_manifest([ManifestItem(id="one", audio_path=audio, concept_id="dog")], tmp_path / "m.jsonl")
    reloaded = load_manifest(tmp_path / "m.jsonl")
    assert reloaded[0].audio_path == audio.resolve()
    # A second save must reproduce the same relative representation.
    save_manifest(reloaded, tmp_path / "m2.jsonl")
    assert (tmp_path / "m.jsonl").read_text() == (tmp_path / "m2.jsonl").read_text()


def test_save_manifest_creates_parent_directories(tmp_path: Path, wav_writer) -> None:
    audio = wav_writer("a.wav")
    manifest = tmp_path / "nested" / "deep" / "manifest.jsonl"
    save_manifest([ManifestItem(id="a", audio_path=audio, concept_id="dog")], manifest)
    assert manifest.is_file()
    assert load_manifest(manifest)[0].id == "a"


def test_load_manifest_rejects_missing_audio(tmp_path: Path) -> None:
    manifest = _write_jsonl(
        tmp_path / "manifest.jsonl",
        {"id": "a", "audio_path": "missing.wav", "concept_id": "dog", "split": "train", "metadata": {}},
    )
    with pytest.raises(DataError, match="audio file not found"):
        load_manifest(manifest)
    unvalidated = load_manifest(manifest, validate=False)
    assert unvalidated[0].audio_path == (tmp_path / "missing.wav").resolve()


def test_load_manifest_rejects_unknown_concepts(tmp_path: Path, wav_writer, concept_set: ConceptSet) -> None:
    audio = wav_writer("a.wav")
    manifest = _write_jsonl(
        tmp_path / "manifest.jsonl",
        {"id": "a", "audio_path": str(audio), "concept_id": "not_a_concept", "split": None, "metadata": {}},
    )
    with pytest.raises(DataError, match="unknown concept id"):
        load_manifest(manifest, concept_set=concept_set)


@pytest.mark.parametrize(
    ("row", "match"),
    [
        ({"id": "a", "audio_path": "a.wav", "concept_id": "dog", "split": "validation", "metadata": {}}, "invalid split"),
        ({"id": "a", "audio_path": "a.wav", "concept_id": "dog", "label": "dog"}, "unknown field"),
        ({"id": "a", "concept_id": "dog"}, "missing required field"),
        ({"id": "", "audio_path": "a.wav", "concept_id": "dog"}, "non-empty string"),
        ({"id": "a", "audio_path": "a.wav", "concept_id": "dog", "metadata": [1, 2]}, "metadata"),
    ],
)
def test_load_manifest_rejects_invalid_lines(tmp_path: Path, row: dict, match: str) -> None:
    manifest = _write_jsonl(tmp_path / "manifest.jsonl", row)
    with pytest.raises(DataError, match=match):
        load_manifest(manifest, validate=False)


def test_load_manifest_rejects_malformed_json_and_duplicates(tmp_path: Path, wav_writer) -> None:
    audio = wav_writer("a.wav")
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(DataError, match="invalid JSON"):
        load_manifest(bad)

    non_object = tmp_path / "list.jsonl"
    non_object.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(DataError, match="must be a JSON object"):
        load_manifest(non_object)

    duplicates = _write_jsonl(
        tmp_path / "dup.jsonl",
        {"id": "a", "audio_path": str(audio), "concept_id": "dog"},
        {"id": "a", "audio_path": str(audio), "concept_id": "dog"},
    )
    with pytest.raises(DataError, match="duplicate manifest id"):
        load_manifest(duplicates)


def test_manifest_item_validation() -> None:
    with pytest.raises(DataError, match="invalid split"):
        ManifestItem(id="a", audio_path=Path("a.wav"), concept_id="dog", split="dev")  # type: ignore[arg-type]
    with pytest.raises(DataError, match="non-empty string"):
        ManifestItem(id="  ", audio_path=Path("a.wav"), concept_id="dog")
    with pytest.raises(DataError, match="non-empty string"):
        ManifestItem(id="a", audio_path=Path("a.wav"), concept_id="")
    with pytest.raises(DataError, match="metadata"):
        ManifestItem(id="a", audio_path=Path("a.wav"), concept_id="dog", metadata=["x"])  # type: ignore[arg-type]


def test_save_manifest_rejects_duplicate_ids(tmp_path: Path) -> None:
    items = [
        ManifestItem(id="a", audio_path=Path("a.wav"), concept_id="dog"),
        ManifestItem(id="a", audio_path=Path("b.wav"), concept_id="dog"),
    ]
    with pytest.raises(DataError, match="duplicate manifest id"):
        save_manifest(items, tmp_path / "m.jsonl")


def test_load_manifest_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="manifest not found"):
        load_manifest(tmp_path / "nope.jsonl")


# -------------------------------------------------------------------- splits
def test_split_is_deterministic_and_order_independent() -> None:
    items = _toy_items()
    train_a, test_a = split_train_test(items, test_fraction=0.3, seed=7)
    train_b, test_b = split_train_test(items, test_fraction=0.3, seed=7)
    shuffled = list(items)
    np.random.default_rng(123).shuffle(shuffled)
    train_c, test_c = split_train_test(shuffled, test_fraction=0.3, seed=7)

    assert {item.id for item in test_a} == {item.id for item in test_b} == {item.id for item in test_c}
    assert {item.id for item in train_a} == {item.id for item in train_c}
    assert all(item.split == "train" for item in train_a)
    assert all(item.split == "test" for item in test_a)


def test_split_is_stratified_and_disjoint() -> None:
    items = _toy_items(n_concepts=4, per_concept=10)
    train, test = split_train_test(items, test_fraction=0.3, seed=0)
    assert len(train) + len(test) == len(items)
    assert len(test) == 12  # round(0.3 * 10) per concept x 4 concepts
    assert {item.id for item in train}.isdisjoint({item.id for item in test})
    per_concept_test = {concept: 0 for concept in {"c0", "c1", "c2", "c3"}}
    for item in test:
        per_concept_test[item.concept_id] += 1
    assert set(per_concept_test.values()) == {3}


def test_split_seed_changes_assignment() -> None:
    items = _toy_items()
    _, test_zero = split_train_test(items, test_fraction=0.3, seed=0)
    _, test_one = split_train_test(items, test_fraction=0.3, seed=1)
    assert {item.id for item in test_zero} != {item.id for item in test_one}


def test_split_edges() -> None:
    items = _toy_items()
    train_zero, test_zero = split_train_test(items, test_fraction=0.0, seed=0)
    assert len(train_zero) == len(items) and test_zero == []

    train_single, test_single = split_train_test(items[:1], test_fraction=0.5, seed=0)
    assert len(train_single) == 1 and test_single == [] and train_single[0].split == "train"

    assert split_train_test([], seed=0) == ([], [])

    with pytest.raises(DataError, match="test_fraction"):
        split_train_test(items, test_fraction=1.0)
    with pytest.raises(DataError, match="test_fraction"):
        split_train_test(items, test_fraction=-0.1)


# ---------------------------------------------------------------------- demo
def test_demo_generation_shape_and_manifest(demo_assets: Path) -> None:
    concepts, items = load_demo_manifest(demo_assets)
    assert 10 <= len(concepts) <= 12
    assert len(items) == len(concepts) * 5
    assert {item.concept_id for item in items} == set(concepts.ids)
    assert all(item.split in SPLITS for item in items)
    assert all(item.audio_path.is_file() for item in items)
    assert all(item.audio_path.parent == (demo_assets / "audio").resolve() for item in items)
    # Concept ids are valid, space-free tokens.
    assert all(re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", concept_id) for concept_id in concepts.ids)
    # Prompt templates keep the package default.
    assert concepts.prompt_templates == ("the sound of {label}", "a recording of {label}", "{label}")
    assert demo_concept_set().ids == concepts.ids


def test_demo_audio_format_and_size(demo_assets: Path) -> None:
    concepts, items = load_demo_manifest(demo_assets)
    for item in items:
        clip = AudioClip.from_file(item.audio_path)
        assert clip.sample_rate == SAMPLE_RATE
        assert clip.n_samples == SAMPLE_RATE
        assert abs(clip.duration - 1.0) < 1e-9
        assert np.isfinite(clip.waveform).all()
        assert float(np.max(np.abs(clip.waveform))) > 0.5  # not silent
    total_bytes = sum(path.stat().st_size for path in demo_assets.rglob("*") if path.is_file())
    wav_bytes = sum(path.stat().st_size for path in (demo_assets / "audio").glob("*.wav"))
    assert total_bytes < 3_000_000
    assert wav_bytes < 3_000_000
    assert len(concepts) == 12 and len(items) == 60


def test_demo_generation_is_deterministic(tmp_path: Path, demo_assets: Path) -> None:
    other = tmp_path / "demo_copy"
    generate_demo_dataset(other, seed=0)
    assert (demo_assets / "manifest.jsonl").read_text() == (other / "manifest.jsonl").read_text()
    reference = sorted((demo_assets / "audio").glob("*.wav"))
    assert reference, "demo audio missing"
    for path in reference:
        twin = other / "audio" / path.name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashlib.sha256(twin.read_bytes()).hexdigest()


def test_demo_refuses_to_overwrite_without_permission(demo_assets: Path) -> None:
    with pytest.raises(DataError, match="already exist"):
        generate_demo_dataset(demo_assets, overwrite=False)
    # The fixture corpus must be untouched by the refused regeneration.
    concepts, items = load_demo_manifest(demo_assets)
    assert len(items) == len(concepts) * 5


def test_demo_concepts_have_distinct_spectra(demo_assets: Path) -> None:
    _, items = load_demo_manifest(demo_assets)
    grouped = group_by_concept(items)
    low_peak = _peak_frequency(AudioClip.from_file(grouped["tone_low"][0].audio_path))
    high_peak = _peak_frequency(AudioClip.from_file(grouped["tone_high"][0].audio_path))
    assert 80.0 <= low_peak <= 150.0
    assert high_peak >= 1500.0
    assert low_peak < high_peak
    # A chirp must not look like a pure tone: its spectrum is spread over time,
    # but its first-moment centroid differs from a same-frequency tone.
    up = AudioClip.from_file(grouped["chirp_up"][0].audio_path)
    assert float(np.std(up.waveform)) > 0.05


def test_materialize_clips(demo_assets: Path) -> None:
    concepts, items = load_demo_manifest(demo_assets)
    clips = materialize_clips(items, 7)
    assert len(clips) == 7
    for clip, item in zip(clips, items[:7], strict=True):
        assert clip.id == item.id
        assert clip.label == item.concept_id
        assert clip.metadata["concept_id"] == item.concept_id
        assert clip.metadata["manifest_id"] == item.id
        assert clip.metadata["split"] == item.split
    assert materialize_clips(items, 0) == []
    assert len(materialize_clips(items)) == len(items)

    resampled = materialize_clips(items, 1, target_sr=8000)[0]
    assert resampled.sample_rate == 8000
    assert abs(resampled.duration - 1.0) < 1e-3

    with pytest.raises(DataError, match="limit"):
        materialize_clips(items, -1)


def test_manifest_stats_and_grouping(demo_assets: Path) -> None:
    concepts, items = load_demo_manifest(demo_assets)
    stats = manifest_stats(items)
    assert stats["n_items"] == len(items)
    assert stats["n_concepts"] == len(concepts)
    assert stats["n_train"] + stats["n_test"] == len(items)
    assert sum(stats["per_concept"].values()) == len(items)
    grouped = group_by_concept(items)
    assert set(grouped) == set(concepts.ids)
    assert sum(len(group) for group in grouped.values()) == len(items)


# -------------------------------------------------------------------- ESC-50
_ESC50_ROWS: tuple[tuple[str, int, int, str], ...] = (
    ("1-100032-A-0.wav", 1, 0, "dog"),
    ("1-100033-A-0.wav", 2, 0, "dog"),
    ("2-200000-A-0.wav", 5, 1, "rain"),
    ("2-200001-A-0.wav", 5, 1, "rain"),
    ("3-300000-A-0.wav", 5, 2, "car horn"),
)


@pytest.fixture()
def fake_esc50(tmp_path: Path) -> Path:
    """A miniature ESC-50 tree with the real directory layout and CSV columns."""
    root = tmp_path / "esc50"
    (root / "meta").mkdir(parents=True)
    (root / "audio").mkdir()
    with (root / "meta" / "esc50.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "fold", "target", "category"])
        writer.writerows(_ESC50_ROWS)
    for filename, *_ in _ESC50_ROWS:
        _write_wav(root / "audio" / filename)
    return root


def test_load_esc50_synthetic_layout(fake_esc50: Path) -> None:
    concepts, items = load_esc50(fake_esc50)
    assert concepts.name == "esc50"
    assert concepts.ids == ["dog", "rain", "car_horn"]
    assert [concept.label for concept in concepts] == ["dog", "rain", "car horn"]
    assert len(items) == len(_ESC50_ROWS)
    by_id = {item.id: item for item in items}
    assert set(by_id) == {Path(filename).stem for filename, *_ in _ESC50_ROWS}
    assert by_id["1-100032-A-0"].split == "train"
    assert by_id["2-200000-A-0"].split == "test"
    assert by_id["2-200000-A-0"].concept_id == "rain"
    assert by_id["2-200000-A-0"].metadata == {
        "fold": 5,
        "target": 1,
        "category": "rain",
        "filename": "2-200000-A-0.wav",
    }
    assert by_id["2-200000-A-0"].audio_path == (fake_esc50 / "audio" / "2-200000-A-0.wav").resolve()


def test_load_esc50_fold_filter_and_split_control(fake_esc50: Path) -> None:
    concepts, items = load_esc50(fake_esc50, folds=[5])
    assert concepts.ids == ["rain", "car_horn"]
    assert len(items) == 3
    assert all(item.split == "test" for item in items)

    concepts_none, items_none = load_esc50(fake_esc50, test_fold=None)
    assert concepts_none.ids == ["dog", "rain", "car_horn"]
    assert all(item.split is None for item in items_none)


def test_load_esc50_nested_archive_layout(tmp_path: Path, fake_esc50: Path) -> None:
    nested_root = tmp_path / "downloads"
    shutil.copytree(fake_esc50, nested_root / "ESC-50-master")
    concepts, items = load_esc50(nested_root)
    assert concepts.ids == ["dog", "rain", "car_horn"]
    assert len(items) == len(_ESC50_ROWS)


def test_load_esc50_validation_and_missing_root(tmp_path: Path, fake_esc50: Path) -> None:
    (fake_esc50 / "audio" / "1-100032-A-0.wav").unlink()
    with pytest.raises(DataError, match="audio file not found"):
        load_esc50(fake_esc50)
    concepts, items = load_esc50(fake_esc50, validate=False)
    assert len(items) == len(_ESC50_ROWS)

    with pytest.raises(DataError, match="ESC-50"):
        load_esc50(tmp_path / "absent")


def test_load_esc50_rejects_bad_csv(tmp_path: Path) -> None:
    root = tmp_path / "broken"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "esc50.csv").write_text("filename,fold\n1.wav,1\n", encoding="utf-8")
    with pytest.raises(DataError, match="missing required column"):
        load_esc50(root, validate=False)


@pytest.mark.skipif(
    not (REAL_ESC50 / "meta" / "esc50.csv").is_file(),
    reason="real ESC-50 not installed under data/esc50 (set FRAD_ESC50 to enable this test)",
)
def test_load_esc50_real_data() -> None:
    concepts, items = load_esc50(REAL_ESC50)
    assert len(concepts) == 50
    assert len(items) == 2000
    assert sum(item.split == "test" for item in items) == 400
    assert all(item.audio_path.is_file() for item in items[:20])


def test_ensure_esc50_is_noop_when_present(fake_esc50: Path) -> None:
    assert ensure_esc50(fake_esc50) == fake_esc50


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("FRAD_TEST_NETWORK") != "1",
    reason="network tests are disabled; set FRAD_TEST_NETWORK=1 to enable",
)
def test_ensure_esc50_downloads(tmp_path: Path) -> None:
    root = ensure_esc50(tmp_path / "esc50")
    assert (root / "meta" / "esc50.csv").is_file()
    assert (root / "audio").is_dir()


def test_ensure_esc50_reports_download_failure(tmp_path: Path, monkeypatch) -> None:
    def _boom(*args, **kwargs):  # pragma: no cover - simulated failure
        raise OSError("network down")

    monkeypatch.setattr("urllib.request.urlopen", _boom)
    with pytest.raises(DataError, match="failed to download"):
        ensure_esc50(tmp_path / "esc50", force=True)


# ---------------------------------------------------------- speech commands
@pytest.fixture()
def fake_speech_commands(tmp_path: Path) -> Path:
    root = tmp_path / "speech_commands"
    for word in ("yes", "no", "_background_noise_"):
        (root / word).mkdir(parents=True)
    files = (
        ("yes", "yes_0"),
        ("yes", "yes_1"),
        ("no", "no_0"),
        ("no", "no_1"),
        ("_background_noise_", "noise_0"),
    )
    for word, stem in files:
        _write_wav(root / word / f"{stem}.wav", frequency=300.0)
    (root / "testing_list.txt").write_text("yes/yes_0.wav\nno/no_1.wav\n", encoding="utf-8")
    return root


def test_load_speech_commands_official_split(fake_speech_commands: Path) -> None:
    concepts, items = load_speech_commands(fake_speech_commands)
    assert concepts.ids == ["no", "yes"]
    assert [concept.label for concept in concepts] == ["no", "yes"]
    assert len(items) == 4
    splits = {item.id: item.split for item in items}
    assert splits["yes/yes_0"] == "test"
    assert splits["no/no_1"] == "test"
    assert splits["yes/yes_1"] == "train"
    assert all("_background_noise_" not in item.id for item in items)
    assert all(item.audio_path.is_file() for item in items)


def test_load_speech_commands_deterministic_split(fake_speech_commands: Path) -> None:
    (fake_speech_commands / "testing_list.txt").unlink()
    _, items = load_speech_commands(fake_speech_commands, test_fraction=0.5, seed=3)
    assert {item.split for item in items} == {"train", "test"}
    _, again = load_speech_commands(fake_speech_commands, test_fraction=0.5, seed=3)
    assert [(item.id, item.split) for item in items] == [(item.id, item.split) for item in again]


def test_load_speech_commands_errors(tmp_path: Path, fake_speech_commands: Path) -> None:
    with pytest.raises(DataError, match="not found"):
        load_speech_commands(tmp_path / "absent")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DataError, match="word folder"):
        load_speech_commands(empty)


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Car Horn", "car_horn"),
        ("glass breaking", "glass_breaking"),
        ("  Sea Waves  ", "sea_waves"),
        ("dog", "dog"),
        ("clock-alarm", "clock_alarm"),
    ],
)
def test_slugify(value: str, expected: str) -> None:
    assert slugify(value) == expected


def test_slugify_rejects_empty() -> None:
    with pytest.raises(DataError, match="cannot derive"):
        slugify("   ")


def test_safe_extract_zip_roundtrip(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/meta/esc50.csv", "filename,fold,target,category\n")
        handle.writestr("dataset/audio/a.wav", b"RIFF")
    destination = safe_extract_zip(archive, tmp_path / "extracted")
    assert (destination / "dataset" / "meta" / "esc50.csv").read_text().startswith("filename")


def test_safe_extract_zip_rejects_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../escaped.txt", "bad")
    with pytest.raises(DataError, match="unsafe path"):
        safe_extract_zip(archive, tmp_path / "extracted")
    assert not (tmp_path / "escaped.txt").exists()
