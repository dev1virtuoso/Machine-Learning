"""Feature extraction: frozen hidden states -> probe training matrices.

For every dataset item the renderer builds one prompt::

    <world description>
    Claim: <claim>

and encodes it once.  From that single forward pass we pool

* one vector per constituent (mean over the constituent's tokens) -- used by
  the type and denotation probes;
* one vector per claim (the final token) -- used by the verity probe.

Pooling over a *single* pass keeps extraction linear in the number of items
and makes the cached feature matrix the unit of reproducibility: training is
then a pure NumPy/PyTorch problem that runs in seconds on a laptop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..backends.base import Backend, Encoded
from ..data import DatasetItem, build_prompt, claim_offset
from ..lexicon import Lexicon
from ..types import TYPE_CLASS_TO_INDEX, TYPE_CLASSES


@dataclass
class ExtractConfig:
    """Options for feature extraction."""

    layers: Optional[List[int]] = None  # None -> the backend's last layer
    include_sentences: bool = True
    max_span_rows_per_item: int = 24


def _resolve_layers(backend: Backend, requested: Optional[Sequence[int]]) -> List[int]:
    if not requested:
        return [backend.layers[-1]]
    available = set(backend.layers)
    resolved: List[int] = []
    for layer in requested:
        index = layer if layer >= 0 else len(backend.layers) + layer
        chosen = backend.layers[index] if -len(backend.layers) <= index < len(backend.layers) else None
        if chosen is None or chosen not in available:
            chosen = backend.layers[-1]
        resolved.append(int(chosen))
    return resolved


def pool_span(
    encoded: Encoded,
    char_start: int,
    char_end: int,
    layers: Sequence[int],
) -> Optional[np.ndarray]:
    """Mean-pool the hidden states covering a character span."""
    token_start, token_end = encoded.token_span_for_chars(char_start, char_end)
    if token_end <= token_start:
        return None
    pieces: List[np.ndarray] = []
    for layer in layers:
        matrix = encoded.hidden[layer]
        if matrix.shape[0] == 0:
            return None
        piece = matrix[token_start:token_end].mean(axis=0)
        pieces.append(np.asarray(piece, dtype=np.float32))
    return np.concatenate(pieces)


def pool_sentence(encoded: Encoded, layers: Sequence[int]) -> Optional[np.ndarray]:
    """The final-token hidden state (the claim's right edge)."""
    pieces: List[np.ndarray] = []
    for layer in layers:
        matrix = encoded.hidden[layer]
        if matrix.shape[0] == 0:
            return None
        pieces.append(np.asarray(matrix[-1], dtype=np.float32))
    return np.concatenate(pieces)


@dataclass
class FeatureSet:
    """Cached probe features plus the metadata needed to reproduce them."""

    feat: np.ndarray
    row_kind: np.ndarray
    row_item: np.ndarray
    row_label: np.ndarray
    row_symbol: np.ndarray
    row_world: np.ndarray
    row_start: np.ndarray
    row_end: np.ndarray
    symbols: List[str]
    type_classes: List[str]
    item_ids: List[str]
    item_splits: List[str]
    item_verdicts: List[str]
    item_worlds: List[str]
    layers: List[int]
    feature_dim: int
    backend_info: Dict[str, Any] = field(default_factory=dict)
    lexicon_checksum: str = ""
    stats: Dict[str, Any] = field(default_factory=dict)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "features.npz",
            feat=self.feat,
            row_kind=self.row_kind,
            row_item=self.row_item,
            row_label=self.row_label,
            row_symbol=self.row_symbol,
            row_world=self.row_world,
            row_start=self.row_start,
            row_end=self.row_end,
        )
        meta = {
            "symbols": self.symbols,
            "type_classes": self.type_classes,
            "item_ids": self.item_ids,
            "item_splits": self.item_splits,
            "item_verdicts": self.item_verdicts,
            "item_worlds": self.item_worlds,
            "layers": self.layers,
            "feature_dim": self.feature_dim,
            "backend": self.backend_info,
            "lexicon_checksum": self.lexicon_checksum,
            "stats": self.stats,
        }
        (directory / "features.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "FeatureSet":
        directory = Path(directory)
        arrays = np.load(directory / "features.npz")
        meta = json.loads((directory / "features.json").read_text(encoding="utf-8"))
        return cls(
            feat=arrays["feat"],
            row_kind=arrays["row_kind"],
            row_item=arrays["row_item"],
            row_label=arrays["row_label"],
            row_symbol=arrays["row_symbol"],
            row_world=arrays["row_world"],
            row_start=arrays["row_start"],
            row_end=arrays["row_end"],
            symbols=list(meta["symbols"]),
            type_classes=list(meta["type_classes"]),
            item_ids=list(meta["item_ids"]),
            item_splits=list(meta["item_splits"]),
            item_verdicts=list(meta["item_verdicts"]),
            item_worlds=list(meta["item_worlds"]),
            layers=[int(x) for x in meta["layers"]],
            feature_dim=int(meta["feature_dim"]),
            backend_info=dict(meta.get("backend", {})),
            lexicon_checksum=str(meta.get("lexicon_checksum", "")),
            stats=dict(meta.get("stats", {})),
        )


def extract_features(
    items: Sequence[DatasetItem],
    backend: Backend,
    lexicon: Lexicon,
    config: Optional[ExtractConfig] = None,
    verbose: bool = False,
) -> FeatureSet:
    """Encode every item once and build the probe feature matrices."""
    config = config or ExtractConfig()
    layers = _resolve_layers(backend, config.layers)
    hidden_size = backend.hidden_size
    feature_dim = hidden_size * len(layers)
    symbol_vocab = sorted(lexicon.symbols)
    symbol_index = {s: i for i, s in enumerate(symbol_vocab)}

    feats: List[np.ndarray] = []
    kinds: List[int] = []
    row_items: List[int] = []
    labels: List[int] = []
    row_symbols: List[int] = []
    row_worlds: List[int] = []
    starts: List[int] = []
    ends: List[int] = []
    skipped = 0

    world_index = {w: i for i, w in enumerate(sorted({it.world_id for it in items}))}
    type_classes = list(TYPE_CLASSES)
    other_index = TYPE_CLASS_TO_INDEX["other"]

    for index, item in enumerate(items):
        prompt = build_prompt(item)
        offset = claim_offset(prompt, item.claim)
        encoded = backend.encode([prompt], keep_tail=True)[0]
        if encoded.n_tokens == 0:
            skipped += 1
            continue
        world_id = world_index[item.world_id]

        # ---- constituent rows -------------------------------------------
        n_spans = 0
        for span in item.spans:
            if n_spans >= config.max_span_rows_per_item:
                break
            vector = pool_span(
                encoded, offset + span["start"], offset + span["end"], layers
            )
            if vector is None:
                continue
            class_name = str(span.get("type_class", "other"))
            label = TYPE_CLASS_TO_INDEX.get(class_name, other_index)
            symbol = span.get("symbol")
            symbol_idx = symbol_index.get(str(symbol), -1) if symbol else -1
            feats.append(vector)
            kinds.append(0)
            row_items.append(index)
            labels.append(label)
            row_symbols.append(symbol_idx)
            row_worlds.append(world_id)
            token_start, token_end = encoded.token_span_for_chars(
                offset + span["start"], offset + span["end"]
            )
            starts.append(token_start)
            ends.append(token_end)
            n_spans += 1

        # ---- sentence row ------------------------------------------------
        if config.include_sentences:
            vector = pool_sentence(encoded, layers)
            if vector is not None:
                verdict = item.gold_verdict
                label = {"true": 0, "false": 1, "undefined": 2}.get(verdict, -1)
                feats.append(vector)
                kinds.append(1)
                row_items.append(index)
                labels.append(label)
                row_symbols.append(-1)
                row_worlds.append(world_id)
                starts.append(max(0, encoded.n_tokens - 1))
                ends.append(encoded.n_tokens)

        if verbose and (index + 1) % 25 == 0:
            print(f"  encoded {index + 1}/{len(items)} items", flush=True)

    if not feats:
        raise ValueError("no features extracted; is the dataset empty?")

    feature_set = FeatureSet(
        feat=np.stack(feats).astype(np.float32),
        row_kind=np.array(kinds, dtype=np.int8),
        row_item=np.array(row_items, dtype=np.int32),
        row_label=np.array(labels, dtype=np.int32),
        row_symbol=np.array(row_symbols, dtype=np.int32),
        row_world=np.array(row_worlds, dtype=np.int32),
        row_start=np.array(starts, dtype=np.int16),
        row_end=np.array(ends, dtype=np.int16),
        symbols=symbol_vocab,
        type_classes=type_classes,
        item_ids=[it.item_id for it in items],
        item_splits=[it.split for it in items],
        item_verdicts=[it.gold_verdict for it in items],
        item_worlds=[it.world_id for it in items],
        layers=layers,
        feature_dim=feature_dim,
        backend_info=backend.info(),
        lexicon_checksum=lexicon.checksum(),
        stats={
            "items": len(items),
            "rows": len(feats),
            "span_rows": sum(1 for k in kinds if k == 0),
            "sentence_rows": sum(1 for k in kinds if k == 1),
            "skipped_items": skipped,
        },
    )
    return feature_set
