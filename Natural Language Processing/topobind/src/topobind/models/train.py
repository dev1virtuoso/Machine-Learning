"""Training, evaluation and decoding for the TopoBind neural baselines.

The training loop is intentionally small and deterministic: AdamW with gradient
clipping, masked cross-entropy over the packed sequence convention defined in
:mod:`topobind.models.data`, optional early stopping on validation loss and
greedy autoregressive decoding for the reported exact-match metric.

Determinism
-----------
:func:`train_model` seeds the Python, NumPy and torch RNGs from ``seed`` and
uses an explicit ``torch.Generator`` for the batch order, so two runs started
from identical initial weights and the same seed produce identical losses on the
CPU.  ``torch.use_deterministic_algorithms`` is deliberately *not* enabled
globally: it has process-wide side effects and is unnecessary for the CPU
training used in CI.  Accelerator kernels (MPS/CUDA) are not bit-reproducible.

Model contract
--------------
A model is any :class:`torch.nn.Module` exposing

* ``forward(idx, attention_mask=None) -> logits`` with ``logits`` of shape
  ``(batch, length, vocab_size)`` and ``idx`` a ``(batch, length)`` long tensor,
* ``max_len`` (int attribute or property) and ``num_parameters()``.

:class:`~topobind.models.transformer.TransformerLM` and
:class:`~topobind.models.rnn.LSTMLM` satisfy this contract.
"""

from __future__ import annotations

import os
import random
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .data import IGNORE_INDEX, ModelError, SequenceDataset, decode_prompt, pack_example

#: Environment variable that overrides automatic device selection.
DEVICE_ENV_VAR = "TOPOBIND_DEVICE"

#: Gradient-norm clipping threshold used by :func:`train_model`.
GRAD_CLIP_NORM = 1.0


# --------------------------------------------------------------------------- device
def _default_device() -> torch.device:
    """Return ``mps`` if available, else ``cuda``, else ``cpu``."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _resolve_device(requested: str, source: str) -> torch.device:
    """Resolve an explicit device name or raise :class:`ModelError`.

    Parameters
    ----------
    requested:
        Case-insensitive device name: ``cpu``, ``mps``, ``cuda``, ``cuda:<n>``
        or ``auto``.
    source:
        Where the request came from (for error messages).
    """
    name = requested.strip().lower()
    if name in ("", "auto"):
        return _default_device()
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise ModelError(f"{source} requests 'mps' but torch.backends.mps is not available")
    if name == "cuda" or name.startswith("cuda:"):
        if torch.cuda.is_available():
            return torch.device(name)
        raise ModelError(f"{source} requests {requested!r} but torch.cuda is not available")
    raise ModelError(
        f"{source} has unsupported device {requested!r}; expected 'cpu', 'mps', 'cuda', "
        "'cuda:<n>' or 'auto'"
    )


def pick_device(prefer: str | torch.device | None = None) -> torch.device:
    """Select the training device: ``mps`` > ``cuda`` > ``cpu``.

    The ``TOPOBIND_DEVICE`` environment variable overrides ``prefer``; both are
    overridable per call.  An explicitly requested but unavailable accelerator
    raises instead of silently falling back to the CPU.

    Parameters
    ----------
    prefer:
        Optional explicit device.  ``None`` (the default) uses the automatic
        ``mps`` > ``cuda`` > ``cpu`` priority.

    Returns
    -------
    torch.device
        The selected device.

    Raises
    ------
    ModelError
        If the requested device is unavailable or unrecognised.
    """
    env_value = os.environ.get(DEVICE_ENV_VAR, "").strip()
    if env_value:
        return _resolve_device(env_value, DEVICE_ENV_VAR)
    if prefer is not None:
        return _resolve_device(str(prefer), "prefer")
    return _default_device()


# --------------------------------------------------------------------------- seeding
def _seed_everything(seed: int) -> None:
    """Seed the Python, NumPy (when installed) and torch RNGs."""
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:  # torch-only environments are supported; numpy is optional here
        np = None
    if np is not None:
        np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- batching
def _collate(
    packed: Sequence[tuple[list[int], list[int]]],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Right-pad a batch of packed examples into ``(input, labels, mask)`` tensors."""
    if not packed:
        raise ModelError("cannot collate an empty batch")
    length = max(len(model_input) for model_input, _ in packed)
    input_ids = torch.full((len(packed), length), pad_id, dtype=torch.long)
    labels = torch.full((len(packed), length), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((len(packed), length), dtype=torch.bool)
    for row, (model_input, loss_labels) in enumerate(packed):
        size = len(model_input)
        input_ids[row, :size] = torch.tensor(model_input, dtype=torch.long)
        labels[row, :size] = torch.tensor(loss_labels, dtype=torch.long)
        attention_mask[row, :size] = True
    return input_ids.to(device), labels.to(device), attention_mask.to(device)


def _packed_dataset(dataset: SequenceDataset) -> list[tuple[list[int], list[int]]]:
    """Materialise ``(model_input, loss_labels)`` pairs for a whole dataset."""
    vocab = dataset.vocab
    return [
        pack_example(input_ids, target_ids, bos_id=vocab.bos_id, eos_id=vocab.eos_id)
        for input_ids, target_ids in dataset.examples()
    ]


# --------------------------------------------------------------------------- decoding
@torch.no_grad()
def _generate(
    model: nn.Module,
    prompts: Sequence[Sequence[int]],
    *,
    eos_id: int,
    max_new_tokens: int,
    device: torch.device,
) -> list[tuple[list[int], bool]]:
    """Greedily decode one token at a time from equal-length prompts.

    Parameters
    ----------
    model:
        A model in evaluation mode.
    prompts:
        Token-id prefixes, all of the same length (callers group by length so
        that no positional padding is ever needed).
    eos_id:
        Id of ``<eos>``; generation stops for a row when it is emitted.
    max_new_tokens:
        Upper bound on generated tokens per row (the ``<eos>`` counts as one).
    device:
        Device the prompts are moved to.

    Returns
    -------
    list[tuple[list[int], bool]]
        For every prompt: the generated ids (excluding ``<eos>``) and whether
        ``<eos>`` was emitted within the budget.
    """
    if not prompts:
        return []
    prompt_length = len(prompts[0])
    if any(len(prompt) != prompt_length for prompt in prompts):
        raise ModelError("_generate requires prompts of equal length")
    if prompt_length == 0:
        raise ModelError("cannot generate from an empty prompt")
    if max_new_tokens < 1:
        raise ModelError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    current = torch.tensor([list(prompt) for prompt in prompts], dtype=torch.long, device=device)
    generated: list[list[int]] = [[] for _ in prompts]
    finished = [False] * len(prompts)
    for _ in range(max_new_tokens):
        logits = model(current)
        next_ids = logits[:, -1, :].argmax(dim=-1)
        for row in range(len(prompts)):
            if finished[row]:
                continue
            token = int(next_ids[row])
            if token == eos_id:
                finished[row] = True
            else:
                generated[row].append(token)
        if all(finished):
            break
        current = torch.cat([current, next_ids.unsqueeze(1)], dim=1)
    return [(generated[row], finished[row]) for row in range(len(prompts))]


# --------------------------------------------------------------------------- loss
def _teacher_forced_loss(
    model: nn.Module,
    dataset: SequenceDataset,
    device: torch.device,
    batch_size: int,
) -> float:
    """Return the mean masked per-token cross-entropy over ``dataset``."""
    packed = _packed_dataset(dataset)
    vocab_size = len(dataset.vocab)
    total_loss = 0.0
    total_tokens = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(packed), batch_size):
            input_ids, labels, mask = _collate(
                packed[start : start + batch_size], pad_id=dataset.vocab.pad_id, device=device
            )
            logits = model(input_ids, attention_mask=mask)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            n_tokens = int((labels != IGNORE_INDEX).sum())
            total_loss += float(loss)
            total_tokens += n_tokens
    return total_loss / total_tokens if total_tokens else 0.0


# --------------------------------------------------------------------------- training
def train_model(
    model: nn.Module,
    dataset: SequenceDataset,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: str | torch.device | None = None,
    seed: int = 0,
    patience: int | None = None,
    log: Callable[[int, dict[str, float]], None] | None = None,
    val_dataset: SequenceDataset | None = None,
    val_fraction: float = 0.1,
) -> dict[str, list[float]]:
    """Train ``model`` on ``dataset`` with teacher-forced next-token prediction.

    The loss is cross-entropy with ``ignore_index=-100``, applied only to target
    positions (input positions are masked out by
    :func:`topobind.models.data.pack_example`).  Optimiser: AdamW, gradient
    norm clipped at :data:`GRAD_CLIP_NORM`.

    Parameters
    ----------
    model:
        A model implementing the module contract (see the module docstring).
    dataset:
        Training examples.
    epochs:
        Maximum number of epochs.
    batch_size:
        Examples per optimisation step.
    lr:
        AdamW learning rate.
    weight_decay:
        AdamW weight decay.
    device:
        Training device; ``None`` uses :func:`pick_device`.
    seed:
        Seed for parameter-independent randomness (batch order, dropout);
        training is deterministic given the seed and the initial weights.
    patience:
        Optional early-stopping patience in epochs, measured on validation
        loss; ``None`` disables early stopping.
    log:
        Optional callback ``log(epoch, record)`` called once per epoch with a
        1-based epoch index and the same keys as the returned history.
    val_dataset:
        Optional explicit validation set.  When omitted and
        ``val_fraction > 0`` and ``len(dataset) >= 10``, a deterministic split
        of ``dataset`` is held out; otherwise validation is measured on the
        training data itself.
    val_fraction:
        Fraction held out for validation when no explicit set is given.

    Returns
    -------
    dict[str, list[float]]
        History with one entry per completed epoch for ``loss``, ``val_loss``
        and ``val_exact_match``.

    Raises
    ------
    ModelError
        If the dataset is empty, a hyper-parameter is invalid or the model is
        too small for ``dataset.max_len``.
    """
    if not isinstance(model, nn.Module):
        raise ModelError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    if not isinstance(dataset, SequenceDataset):
        raise ModelError(f"dataset must be a SequenceDataset, got {type(dataset).__name__}")
    if val_dataset is not None and not isinstance(val_dataset, SequenceDataset):
        raise ModelError(f"val_dataset must be a SequenceDataset, got {type(val_dataset).__name__}")
    if len(dataset) == 0:
        raise ModelError("cannot train on an empty dataset")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ModelError(f"epochs must be an int >= 1, got {epochs!r}")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ModelError(f"batch_size must be an int >= 1, got {batch_size!r}")
    if not isinstance(lr, (int, float)) or lr <= 0:
        raise ModelError(f"lr must be positive, got {lr!r}")
    if not isinstance(weight_decay, (int, float)) or weight_decay < 0:
        raise ModelError(f"weight_decay must be non-negative, got {weight_decay!r}")
    has_bad_patience = not isinstance(patience, int) or isinstance(patience, bool) or patience < 1
    if patience is not None and has_bad_patience:
        raise ModelError(f"patience must be None or an int >= 1, got {patience!r}")
    if not isinstance(val_fraction, (int, float)) or not 0.0 <= float(val_fraction) < 1.0:
        raise ModelError(f"val_fraction must be in [0, 1), got {val_fraction!r}")

    model_max_len = getattr(model, "max_len", None)
    if isinstance(model_max_len, int) and dataset.max_len > model_max_len:
        raise ModelError(
            f"dataset needs up to {dataset.max_len} packed tokens but the model max_len is "
            f"{model_max_len}; build the model with a larger max_len"
        )

    active_device = pick_device(device)
    model.to(active_device)

    if val_dataset is None and float(val_fraction) > 0 and len(dataset) >= 10:
        train_dataset, held_out = dataset.split(1.0 - float(val_fraction), seed=seed)
    else:
        train_dataset = dataset
        held_out = val_dataset if val_dataset is not None else dataset
    if len(train_dataset) == 0:
        raise ModelError("the training split is empty")

    _seed_everything(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    vocab = train_dataset.vocab
    train_packed = _packed_dataset(train_dataset)
    n_train = len(train_packed)

    history: dict[str, list[float]] = {"loss": [], "val_loss": [], "val_exact_match": []}
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n_train, generator=generator).tolist()
        total_loss = 0.0
        total_tokens = 0
        for start in range(0, n_train, batch_size):
            chunk = [train_packed[index] for index in order[start : start + batch_size]]
            input_ids, labels, mask = _collate(chunk, pad_id=vocab.pad_id, device=active_device)
            logits = model(input_ids, attention_mask=mask)
            loss = F.cross_entropy(
                logits.reshape(-1, len(vocab)),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            n_tokens = int((labels != IGNORE_INDEX).sum())
            total_loss += float(loss.detach()) * n_tokens
            total_tokens += n_tokens

        train_loss = total_loss / total_tokens if total_tokens else 0.0
        val_loss = _teacher_forced_loss(model, held_out, active_device, max(batch_size, 64))
        val_metrics = evaluate(
            model, held_out, device=active_device, batch_size=max(batch_size, 64)
        )
        record = {
            "loss": train_loss,
            "val_loss": val_loss,
            "val_exact_match": float(val_metrics["exact_match"]),
        }
        for key, value in record.items():
            history[key].append(value)
        if log is not None:
            log(epoch, record)

        if val_loss < best_val_loss - 1e-12:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if patience is not None and epochs_without_improvement >= patience:
                break

    model.eval()
    return history


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(    model: nn.Module,
    dataset: SequenceDataset,
    device: str | torch.device | None = None,
    batch_size: int = 64,
) -> dict[str, float | int]:
    """Greedily decode every example and report exact-match / token accuracy.

    Predictions are produced autoregressively from the decoding prompt
    ``<bos> input <eos> <bos>`` and compared with the target tokens followed by
    ``<eos>``.  An example counts as an *exact match* only if all target tokens
    and the closing ``<eos>`` are produced, in order.

    Parameters
    ----------
    model:
        A model implementing the module contract.
    dataset:
        Examples to evaluate.
    device:
        Device to run on; ``None`` uses :func:`pick_device`.
    batch_size:
        Maximum number of examples decoded per forward pass.  Examples are
        grouped by prompt length, so batches never contain positional padding.

    Returns
    -------
    dict[str, float | int]
        ``exact_match`` (fraction of fully correct target sequences),
        ``token_accuracy`` (per-token accuracy over ``target + <eos>``) and
        ``n`` (number of examples).
    """
    if not isinstance(dataset, SequenceDataset):
        raise ModelError(f"dataset must be a SequenceDataset, got {type(dataset).__name__}")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ModelError(f"batch_size must be an int >= 1, got {batch_size!r}")
    if len(dataset) == 0:
        return {"exact_match": 0.0, "token_accuracy": 0.0, "n": 0}
    active_device = pick_device(device)
    model.to(active_device)
    model.eval()
    vocab = dataset.vocab

    # Group examples by prompt length: equal lengths can be decoded together
    # without any positional padding, so generation matches training exactly.
    groups: dict[int, list[tuple[int, list[int]]]] = {}
    for index in range(len(dataset)):
        prompt = _decode_prompt(dataset, index)
        groups.setdefault(len(prompt), []).append((index, prompt))

    predictions: dict[int, tuple[list[int], bool]] = {}
    for items in groups.values():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            max_new_tokens = max(len(dataset.target_token_ids(index)) + 1 for index, _ in chunk)
            decoded = _generate(
                model,
                [prompt for _, prompt in chunk],
                eos_id=vocab.eos_id,
                max_new_tokens=max_new_tokens,
                device=active_device,
            )
            for (index, _), result in zip(chunk, decoded, strict=True):
                predictions[index] = result

    exact_matches = 0
    correct_tokens = 0
    total_tokens = 0
    for index in range(len(dataset)):
        target = dataset.target_token_ids(index)
        reference = [*target, vocab.eos_id]
        generated, finished = predictions[index]
        predicted = [*generated, vocab.eos_id] if finished else list(generated)
        if finished and generated == target:
            exact_matches += 1
        total_tokens += len(reference)
        correct_tokens += sum(
            1
            for position, token in enumerate(reference)
            if position < len(predicted) and predicted[position] == token
        )
    return {
        "exact_match": exact_matches / len(dataset),
        "token_accuracy": (correct_tokens / total_tokens) if total_tokens else 0.0,
        "n": len(dataset),
    }


def _decode_prompt(dataset: SequenceDataset, index: int) -> list[int]:
    """Return the decoding prompt for one dataset example."""
    vocab = dataset.vocab
    return decode_prompt(
        dataset.input_token_ids(index), bos_id=vocab.bos_id, eos_id=vocab.eos_id
    )


@torch.no_grad()
def predict(
    model: nn.Module,
    dataset: SequenceDataset,
    index: int,
    device: str | torch.device | None = None,
) -> str:
    """Greedily decode one example and return the predicted target string.

    The returned string is whitespace-joined and never contains special tokens;
    an immediate ``<eos>`` yields ``""``.

    Parameters
    ----------
    model:
        A model implementing the module contract.
    dataset:
        Dataset containing the example.
    index:
        Index of the example in ``dataset``.
    device:
        Device to run on; ``None`` uses :func:`pick_device`.

    Returns
    -------
    str
        The predicted target token string.

    Raises
    ------
    ModelError
        If ``index`` is out of range.
    """
    if not isinstance(dataset, SequenceDataset):
        raise ModelError(f"dataset must be a SequenceDataset, got {type(dataset).__name__}")
    target = dataset.target_token_ids(index)  # validates the index
    active_device = pick_device(device)
    model.to(active_device)
    model.eval()
    prompt = _decode_prompt(dataset, index)
    decoded = _generate(
        model,
        [prompt],
        eos_id=dataset.vocab.eos_id,
        max_new_tokens=len(target) + 1,
        device=active_device,
    )
    generated, _ = decoded[0]
    return dataset.vocab.decode_text(generated)


# Alias matching the API sketch in ``SPEC.md`` §3.5 (``models/train.py -> train``).
train = train_model
