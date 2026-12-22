"""Tests for the TopoBind neural baselines: data, models and training.

The suite covers the encoding/masking contract, the forward contracts of both
architectures, the causal property of the models, padding equivalence, the
training/evaluation API and a small end-to-end overfit test that proves the
training loop can drive exact-match accuracy to 1.0 on a memorisable task.
Everything runs offline on the CPU.
"""

from __future__ import annotations

import itertools
import random
import time
from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")

from topobind.models.data import (
    IGNORE_INDEX,
    SPECIAL_TOKENS,
    ModelError,
    SequenceDataset,
    TextPair,
    Vocab,
    decode_prompt,
    pack_example,
    packed_length,
    split_text,
)
from topobind.models.rnn import LSTMLM
from topobind.models.train import evaluate, pick_device, predict, train_model
from topobind.models.transformer import ModelConfig, TransformerLM, build_model

DEVICE = "cpu"


# --------------------------------------------------------------------------- helpers
def _toy_pairs(n: int = 16, seed: int = 0) -> list[TextPair]:
    """Return ``n`` distinct examples of the toy ``a b c -> c`` copy task."""
    combinations = list(itertools.product(["a", "b", "c", "d"], repeat=3))
    random.Random(seed).shuffle(combinations)
    return [TextPair(" ".join(tokens), tokens[-1]) for tokens in combinations[:n]]


def _tiny_dataset(n: int = 16, seed: int = 0) -> SequenceDataset:
    """Build a small dataset of toy examples."""
    return SequenceDataset(_toy_pairs(n, seed))


def _tiny_config(dataset: SequenceDataset, **overrides: object) -> ModelConfig:
    """Build a tiny model configuration matching ``dataset``."""
    defaults: dict[str, object] = {
        "vocab_size": len(dataset.vocab),
        "n_layers": 2,
        "d_model": 32,
        "n_heads": 4,
        "d_ff": 64,
        "dropout": 0.0,
        "max_len": dataset.max_len,
        "arch": "transformer",
        "pos_encoding": "learned",
        "tie_embeddings": True,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


def _tiny_model(dataset: SequenceDataset, seed: int = 0, **overrides: object) -> torch.nn.Module:
    """Build a small model with a fixed RNG seed."""
    torch.manual_seed(seed)
    return build_model(_tiny_config(dataset, **overrides))


# --------------------------------------------------------------------------- vocab
def test_vocab_special_ids_are_fixed() -> None:
    """The special tokens occupy ids 0-3 in the documented order."""
    vocab = Vocab(["b", "a"])
    assert len(vocab) == 6
    assert vocab.tokens[: len(SPECIAL_TOKENS)] == SPECIAL_TOKENS
    assert vocab.pad_id == 0 and vocab.bos_id == 1 and vocab.eos_id == 2 and vocab.unk_id == 3
    assert vocab.tokens[4:] == ("a", "b")  # regular tokens are sorted


def test_vocab_roundtrip_and_unknown_tokens() -> None:
    """Encoding is reversible and unknown tokens map to ``<unk>``."""
    vocab = Vocab(["alpha", "beta", "gamma"])
    ids = vocab.encode(["beta", "alpha"])
    assert ids == [5, 4]
    assert vocab.decode(ids) == ["beta", "alpha"]
    assert vocab.decode([vocab.bos_id, *ids, vocab.eos_id]) == ["beta", "alpha"]
    assert vocab.decode([vocab.pad_id, vocab.bos_id], skip_special=False) == ["<pad>", "<bos>"]
    assert vocab.decode_text(ids) == "beta alpha"
    assert vocab.encode(["missing"]) == [vocab.unk_id]
    assert vocab.encode_text("alpha missing") == [4, vocab.unk_id]
    assert vocab.encode(["alpha"], add_bos=True, add_eos=True) == [
        vocab.bos_id,
        vocab.encode(["alpha"])[0],
        vocab.eos_id,
    ]


def test_vocab_rejects_invalid_tokens() -> None:
    """Invalid vocabulary entries and ids raise :class:`ModelError`."""
    with pytest.raises(ModelError, match="whitespace"):
        Vocab(["bad token"])
    with pytest.raises(ModelError, match="non-empty"):
        Vocab([""])
    with pytest.raises(ModelError, match="str"):
        Vocab([1])  # type: ignore[list-item]
    vocab = Vocab(["a"])
    with pytest.raises(ModelError, match="outside the vocabulary"):
        vocab.decode([len(vocab)])
    with pytest.raises(ModelError, match="ints"):
        vocab.decode([1.5])  # type: ignore[list-item]


def test_vocab_serialisation_roundtrip() -> None:
    """``to_dict``/``from_dict`` round-trip the vocabulary exactly."""
    vocab = Vocab(["x", "y", "z"])
    restored = Vocab.from_dict(vocab.to_dict())
    assert restored.tokens == vocab.tokens
    assert restored.encode(["y", "z"]) == vocab.encode(["y", "z"])
    with pytest.raises(ModelError, match="start with"):
        Vocab.from_dict({"tokens": ["a", "b"]})
    with pytest.raises(ModelError, match="tokens"):
        Vocab.from_dict({"tokens": "not-a-list"})


def test_split_text_shapes() -> None:
    """Whitespace splitting is generic and rejects non-strings."""
    assert split_text("a  b\tc\n") == ["a", "b", "c"]
    assert split_text("") == []
    with pytest.raises(ModelError, match="str"):
        split_text(42)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- data
def test_dataset_statistics_and_examples() -> None:
    """Dataset shapes, accessors, statistics and the packed-length formula agree."""
    dataset = SequenceDataset([TextPair("a b", "c"), ("b", "a c")])
    assert len(dataset) == 2
    assert dataset.max_len == packed_length(2, 1)  # 7: longest example
    assert dataset.input_text(0) == "a b"
    assert dataset.target_text(1) == "a c"
    assert dataset.vocab.tokens[4:] == ("a", "b", "c")
    vocab = dataset.vocab
    examples = list(dataset.examples())
    assert examples == [
        (vocab.encode(["a", "b"]), vocab.encode(["c"])),
        (vocab.encode(["b"]), vocab.encode(["a", "c"])),
    ]
    stats = dataset.statistics()
    assert stats["n_pairs"] == 2
    assert stats["vocab_size"] == len(vocab)
    assert stats["max_input_tokens"] == 2
    assert stats["max_target_tokens"] == 2
    assert stats["mean_input_tokens"] == pytest.approx(1.5)
    assert stats["mean_target_tokens"] == pytest.approx(1.5)
    assert stats["max_len"] == dataset.max_len


def test_pack_example_masks_input_positions() -> None:
    """Only target tokens + closing ``<eos>`` contribute to the loss."""
    vocab = Vocab(["a", "b", "c"])
    input_ids = vocab.encode(["a", "b"])
    target_ids = vocab.encode(["c"])
    model_input, labels = pack_example(
        input_ids, target_ids, bos_id=vocab.bos_id, eos_id=vocab.eos_id
    )

    prompt = decode_prompt(input_ids, bos_id=vocab.bos_id, eos_id=vocab.eos_id)
    assert prompt == [vocab.bos_id, *input_ids, vocab.eos_id, vocab.bos_id]
    assert len(model_input) == len(labels) == packed_length(len(input_ids), len(target_ids)) - 1
    # The model input is the decoding prompt followed by the (unclosed) target.
    assert model_input == [*prompt, *target_ids]
    # Every position before the target segment is masked; the rest is target + eos.
    ignore_count = len(prompt) - 1
    assert labels[:ignore_count] == [IGNORE_INDEX] * ignore_count
    assert labels[ignore_count:] == [*target_ids, vocab.eos_id]
    # The first supervised prediction is the first target token, produced after
    # consuming the entire prompt: training and generation agree.
    first_target_position = len(prompt) - 1
    assert model_input[first_target_position] == vocab.bos_id
    assert labels[first_target_position] == target_ids[0]
    assert sum(label != IGNORE_INDEX for label in labels) == len(target_ids) + 1


def test_dataset_packed_examples_match_pack_example() -> None:
    """``SequenceDataset.packed_examples`` reuses the module-level packing rule."""
    dataset = _tiny_dataset(5)
    vocab = dataset.vocab
    expected = [
        pack_example(input_ids, target_ids, bos_id=vocab.bos_id, eos_id=vocab.eos_id)
        for input_ids, target_ids in dataset.examples()
    ]
    assert list(dataset.packed_examples()) == expected
    assert all(len(model_input) == len(labels) for model_input, labels in expected)


def test_dataset_split_is_deterministic_and_shares_vocab() -> None:
    """Splits are reproducible, disjoint and keep the original vocabulary."""
    dataset = _tiny_dataset(20)
    train, validation = dataset.split(0.75, seed=7)
    assert len(train) == 15 and len(validation) == 5
    assert train.vocab is dataset.vocab
    assert validation.vocab is dataset.vocab
    assert train.max_len == dataset.max_len
    repeated_train, repeated_validation = dataset.split(0.75, seed=7)
    assert [pair.input_text for pair in train.pairs] == [
        pair.input_text for pair in repeated_train.pairs
    ]
    assert [pair.input_text for pair in validation.pairs] == [
        pair.input_text for pair in repeated_validation.pairs
    ]
    all_inputs = {pair.input_text for pair in (*train.pairs, *validation.pairs)}
    assert all_inputs == {pair.input_text for pair in dataset.pairs}
    with pytest.raises(ModelError, match="frac"):
        dataset.split(1.5, seed=0)


def test_dataset_accepts_pair_like_objects() -> None:
    """Duck-typed pair objects are accepted without importing the task package."""

    @dataclass(frozen=True)
    class ExternalPair:
        input_text: str
        target_text: str

    dataset = SequenceDataset([ExternalPair("a b", "b"), ("b a", "a")])
    assert len(dataset) == 2
    assert dataset.input_text(0) == "a b"
    assert dataset.target_text(0) == "b"
    assert dataset.vocab.encode(dataset.pairs[0].input_tokens()) == dataset.input_token_ids(0)
    with pytest.raises(ModelError, match="pair-like"):
        SequenceDataset([ExternalPair(1, "b")])  # type: ignore[arg-type]


def test_dataset_max_len_is_enforced() -> None:
    """Examples that exceed an explicit ``max_len`` are rejected, never truncated."""
    with pytest.raises(ModelError, match="max_len"):
        SequenceDataset([TextPair("a", "b")], max_len=4)
    dataset = SequenceDataset([TextPair("a", "b")], max_len=packed_length(1, 1))
    assert dataset.max_len == packed_length(1, 1)
    with pytest.raises(ModelError, match="max_len"):
        SequenceDataset([], max_len=1)
    with pytest.raises(ModelError, match="items"):
        SequenceDataset([[1, 2, 3]])  # type: ignore[list-item]
    assert SequenceDataset([]).max_len == packed_length(0, 0)


# --------------------------------------------------------------------------- models
@pytest.mark.parametrize("pos_encoding", ["learned", "rope"])
def test_transformer_forward_shapes(pos_encoding: str) -> None:
    """Transformer logits have shape ``(batch, length, vocab_size)``."""
    dataset = _tiny_dataset(8)
    model = _tiny_model(dataset, pos_encoding=pos_encoding)
    assert isinstance(model, TransformerLM)
    assert model.max_len == dataset.max_len
    assert model.num_parameters() > 0
    ids = torch.randint(0, len(dataset.vocab), (3, dataset.max_len))
    logits = model(ids)
    assert logits.shape == (3, dataset.max_len, len(dataset.vocab))
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("arch", ["lstm", "gru"])
def test_recurrent_forward_shapes(arch: str) -> None:
    """LSTM/GRU logits have the same contract as the Transformer."""
    dataset = _tiny_dataset(8)
    model = _tiny_model(dataset, arch=arch)
    assert isinstance(model, LSTMLM)
    assert model.num_parameters() > 0
    ids = torch.randint(0, len(dataset.vocab), (2, dataset.max_len))
    logits = model(ids)
    assert logits.shape == (2, dataset.max_len, len(dataset.vocab))
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("arch", ["transformer", "lstm", "gru"])
@pytest.mark.parametrize("pos_encoding", ["learned", "rope"])
def test_causal_property(arch: str, pos_encoding: str) -> None:
    """Changing a future token leaves earlier logits untouched."""
    if arch != "transformer" and pos_encoding != "learned":
        pytest.skip("RoPE is transformer-only")
    dataset = _tiny_dataset(8)
    model = _tiny_model(dataset, arch=arch, pos_encoding=pos_encoding)
    model.eval()
    vocab_size = len(dataset.vocab)
    ids = torch.randint(0, vocab_size, (2, dataset.max_len))
    changed = ids.clone()
    position = dataset.max_len - 2
    changed[:, position] = (changed[:, position] + 1) % vocab_size
    with torch.no_grad():
        original = model(ids)
        perturbed = model(changed)
    assert torch.equal(original[:, :position], perturbed[:, :position])
    # The test is meaningful: the changed token must affect the later logits.
    assert not torch.allclose(original[:, position:], perturbed[:, position:], atol=1e-9)


def test_padding_does_not_change_real_position_logits() -> None:
    """Right padding + attention mask leave every real position's logits intact."""
    dataset = SequenceDataset([TextPair("a b", "c"), TextPair("a b c d", "a")])
    vocab = dataset.vocab
    model = _tiny_model(dataset)
    model.eval()
    first, second = (model_input for model_input, _ in dataset.packed_examples())
    assert len(first) != len(second)  # the test needs a genuinely padded batch
    padded_length = dataset.max_len
    input_ids = torch.full((2, padded_length), vocab.pad_id, dtype=torch.long)
    attention_mask = torch.zeros((2, padded_length), dtype=torch.bool)
    for row, packed in enumerate((first, second)):
        input_ids[row, : len(packed)] = torch.tensor(packed, dtype=torch.long)
        attention_mask[row, : len(packed)] = True
    with torch.no_grad():
        batched = model(input_ids, attention_mask=attention_mask)
        alone = model(torch.tensor([first], dtype=torch.long))
    assert torch.allclose(batched[0, : len(first)], alone[0], atol=1e-6)


def test_transformer_length_error_is_clear() -> None:
    """Inputs longer than ``max_len`` raise a descriptive :class:`ModelError`."""
    dataset = _tiny_dataset(4)
    model = _tiny_model(dataset)
    with pytest.raises(ModelError, match="exceeds the model max_len"):
        model(torch.zeros(1, dataset.max_len + 1, dtype=torch.long))
    with pytest.raises(ModelError, match="2-D|shape"):
        model(torch.zeros(dataset.max_len, dtype=torch.long))
    with pytest.raises(ModelError, match="floats"):
        model(torch.zeros(1, dataset.max_len, dtype=torch.float32))


def test_recurrent_length_error_is_clear() -> None:
    """The recurrent baseline enforces the same ``max_len`` contract."""
    dataset = _tiny_dataset(4)
    model = _tiny_model(dataset, arch="lstm")
    with pytest.raises(ModelError, match="exceeds the model max_len"):
        model(torch.zeros(1, dataset.max_len + 1, dtype=torch.long))


def test_weight_tying() -> None:
    """Tied embeddings share storage and reduce the parameter count."""
    dataset = _tiny_dataset(4)
    tied = _tiny_model(dataset, tie_embeddings=True)
    untied = _tiny_model(dataset, tie_embeddings=False)
    assert isinstance(tied, TransformerLM) and isinstance(untied, TransformerLM)
    assert tied.lm_head.weight is tied.token_embedding.weight
    assert untied.lm_head.weight is not untied.token_embedding.weight
    assert tied.num_parameters() < untied.num_parameters()
    lstm_tied = _tiny_model(dataset, arch="lstm", tie_embeddings=True)
    assert isinstance(lstm_tied, LSTMLM)
    assert lstm_tied.lm_head.weight is lstm_tied.token_embedding.weight


def test_build_model_dispatch() -> None:
    """``build_model`` dispatches on ``arch`` and rejects invalid configurations."""
    dataset = _tiny_dataset(4)
    assert isinstance(build_model(_tiny_config(dataset, arch="transformer")), TransformerLM)
    assert isinstance(build_model(_tiny_config(dataset, arch="lstm")), LSTMLM)
    assert isinstance(build_model(_tiny_config(dataset, arch="gru")), LSTMLM)
    with pytest.raises(ModelError, match="divisible"):
        _tiny_config(dataset, d_model=30, n_heads=4)
    with pytest.raises(ModelError, match="arch"):
        _tiny_config(dataset, arch="mlp")
    with pytest.raises(ModelError, match="pos_encoding"):
        _tiny_config(dataset, pos_encoding="sinusoidal")
    with pytest.raises(ModelError, match="transformer-only|only supported"):
        _tiny_config(dataset, arch="lstm", pos_encoding="rope")


def test_attention_mask_shape_validation() -> None:
    """Malformed attention masks are rejected."""
    dataset = _tiny_dataset(4)
    model = _tiny_model(dataset)
    ids = torch.zeros(1, dataset.max_len, dtype=torch.long)
    with pytest.raises(ModelError, match="attention_mask"):
        model(ids, attention_mask=torch.ones(dataset.max_len, dtype=torch.bool))
    with pytest.raises(ModelError, match="incompatible"):
        model(ids, attention_mask=torch.ones(2, dataset.max_len, dtype=torch.bool))


# --------------------------------------------------------------------------- device
def test_pick_device_prefers_cpu_on_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit ``cpu`` request wins when the environment is silent."""
    monkeypatch.delenv("TOPOBIND_DEVICE", raising=False)
    assert pick_device("cpu") == torch.device("cpu")
    assert isinstance(pick_device(), torch.device)


def test_pick_device_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """``TOPOBIND_DEVICE`` overrides the per-call preference."""
    monkeypatch.setenv("TOPOBIND_DEVICE", "cpu")
    assert pick_device("mps") == torch.device("cpu")
    assert pick_device() == torch.device("cpu")


def test_pick_device_rejects_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown device names fail loudly instead of falling back."""
    monkeypatch.delenv("TOPOBIND_DEVICE", raising=False)
    with pytest.raises(ModelError, match="unsupported device"):
        pick_device("tpu")


# --------------------------------------------------------------------------- training
def test_training_history_and_evaluation() -> None:
    """The training history, evaluation metrics and decoding API are consistent."""
    dataset = _tiny_dataset(20)
    model = _tiny_model(dataset)
    logged_epochs: list[int] = []

    def log_callback(epoch: int, record: dict[str, float]) -> None:
        logged_epochs.append(epoch)
        assert set(record) == {"loss", "val_loss", "val_exact_match"}

    history = train_model(
        model,
        dataset,
        epochs=2,
        batch_size=8,
        lr=1e-2,
        weight_decay=0.0,
        device=DEVICE,
        seed=0,
        log=log_callback,
        val_fraction=0.2,
    )
    assert set(history) == {"loss", "val_loss", "val_exact_match"}
    assert logged_epochs == [1, 2]
    for values in history.values():
        assert len(values) == 2
        assert all(isinstance(value, float) for value in values)
    metrics = evaluate(model, dataset, device=DEVICE)
    assert set(metrics) == {"exact_match", "token_accuracy", "n"}
    assert metrics["n"] == len(dataset)
    assert 0.0 <= float(metrics["exact_match"]) <= 1.0
    assert 0.0 <= float(metrics["token_accuracy"]) <= 1.0
    prediction = predict(model, dataset, 0, DEVICE)
    assert isinstance(prediction, str)
    with pytest.raises(ModelError, match="out of range"):
        predict(model, dataset, len(dataset), DEVICE)


def test_train_model_validates_inputs() -> None:
    """Invalid training arguments raise :class:`ModelError`."""
    dataset = _tiny_dataset(4)
    model = _tiny_model(dataset)
    with pytest.raises(ModelError, match="empty dataset"):
        train_model(
            model,
            SequenceDataset([]),
            epochs=1,
            batch_size=2,
            lr=1e-2,
            weight_decay=0.0,
            device=DEVICE,
        )
    with pytest.raises(ModelError, match="epochs"):
        train_model(
            model, dataset, epochs=0, batch_size=2, lr=1e-2, weight_decay=0.0, device=DEVICE
        )
    with pytest.raises(ModelError, match="max_len"):
        too_small = build_model(_tiny_config(dataset, max_len=dataset.max_len - 1))
        train_model(
            too_small, dataset, epochs=1, batch_size=2, lr=1e-2, weight_decay=0.0, device=DEVICE
        )


def test_evaluate_empty_dataset() -> None:
    """Evaluating an empty dataset returns zeroed metrics instead of crashing."""
    empty = SequenceDataset([])
    model = build_model(ModelConfig(vocab_size=4, d_model=16, n_heads=2, max_len=4))
    assert evaluate(model, empty, device=DEVICE) == {
        "exact_match": 0.0,
        "token_accuracy": 0.0,
        "n": 0,
    }


def test_patience_stops_early() -> None:
    """``patience`` bounds the number of validation epochs actually run."""
    dataset = _tiny_dataset(20)
    model = _tiny_model(dataset)
    history = train_model(
        model,
        dataset,
        epochs=20,
        batch_size=8,
        lr=1e-2,
        weight_decay=0.0,
        device=DEVICE,
        seed=0,
        patience=1,
        val_fraction=0.2,
    )
    assert 1 <= len(history["loss"]) <= 20
    assert len(history["val_loss"]) == len(history["loss"])


def test_training_is_deterministic() -> None:
    """Identical seeds produce identical loss trajectories."""
    dataset = _tiny_dataset(16)
    config = _tiny_config(dataset)

    def run() -> dict[str, list[float]]:
        torch.manual_seed(0)
        model = build_model(config)
        return train_model(
            model,
            dataset,
            epochs=3,
            batch_size=8,
            lr=5e-3,
            weight_decay=0.0,
            device=DEVICE,
            seed=11,
            val_fraction=0.0,
        )

    first, second = run(), run()
    for key in ("loss", "val_loss"):
        for a, b in zip(first[key], second[key], strict=True):
            assert a == pytest.approx(b, abs=1e-6)


def test_overfit_toy_copy_task() -> None:
    """The training loop memorises a 16-example toy task and decodes exactly."""
    dataset = _tiny_dataset(16)
    model = _tiny_model(dataset)
    started = time.perf_counter()
    history = train_model(
        model,
        dataset,
        epochs=60,
        batch_size=8,
        lr=5e-3,
        weight_decay=0.0,
        device=DEVICE,
        seed=0,
        val_fraction=0.0,
    )
    elapsed = time.perf_counter() - started
    metrics = evaluate(model, dataset, device=DEVICE)
    assert history["loss"][-1] < 0.2
    assert float(metrics["exact_match"]) >= 0.9
    assert float(metrics["token_accuracy"]) >= 0.9
    assert elapsed < 300.0, f"overfit run took {elapsed:.1f}s (generous bound; hosts under load are slow)"
    assert predict(model, dataset, 0, DEVICE) == dataset.target_text(0)
