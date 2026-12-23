"""Dataset layer: manifests, corpus adapters and the deterministic demo fixture.

The rest of FRAD consumes datasets exclusively through this package:

* :mod:`frad.data.manifest` -- JSONL manifest schema, loading/saving, stratified
  deterministic train/test splits;
* :mod:`frad.data.loaders` -- ESC-50 and Google Speech Commands adapters,
  lazy clip decoding and the explicit ESC-50 downloader;
* :mod:`frad.data.demo` -- the tiny synthetic corpus used by tests and demos.

A dataset is always represented as ``(ConceptSet, list[ManifestItem])``; audio
bytes are only read when :func:`materialize_clips` is called.
"""

from __future__ import annotations

from .demo import (
    DEMO_CLIPS_PER_CONCEPT,
    DEMO_CONCEPTS,
    DEMO_DIR,
    DEMO_SAMPLE_RATE,
    DemoConceptSpec,
    demo_concept_set,
    generate_demo_dataset,
    load_demo_manifest,
)
from .loaders import (
    ESC50_URL,
    ensure_esc50,
    load_esc50,
    load_speech_commands,
    materialize_clips,
    safe_extract_zip,
    slugify,
)
from .manifest import (
    MANIFEST_FIELDS,
    SPLITS,
    ManifestItem,
    group_by_concept,
    load_manifest,
    manifest_stats,
    save_manifest,
    split_train_test,
)

__all__ = [
    # manifest
    "ManifestItem",
    "MANIFEST_FIELDS",
    "SPLITS",
    "load_manifest",
    "save_manifest",
    "split_train_test",
    "group_by_concept",
    "manifest_stats",
    # loaders
    "ESC50_URL",
    "slugify",
    "load_esc50",
    "load_speech_commands",
    "materialize_clips",
    "ensure_esc50",
    "safe_extract_zip",
    # demo
    "DEMO_DIR",
    "DEMO_CONCEPTS",
    "DEMO_SAMPLE_RATE",
    "DEMO_CLIPS_PER_CONCEPT",
    "DemoConceptSpec",
    "demo_concept_set",
    "generate_demo_dataset",
    "load_demo_manifest",
]
