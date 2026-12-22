"""Neural baselines for TopoBind: data, Transformer/LSTM models and training.

The baselines are task-agnostic: inputs and targets are strings of
whitespace-separated tokens.  They are trained on the same symbolic-reasoning
task family as the exact TopoBind engine so that the architectural advantage can
be measured by ``topobind.bench`` rather than asserted.

Encoding convention
-------------------
One example is packed into the causal sequence::

    <bos> input <eos> <bos> target <eos>

The loss is computed only on the target segment (target tokens + ``<eos>``);
input positions are masked with ``ignore_index=-100``.  See
:mod:`topobind.models.data` for the exact rule and
:func:`topobind.models.data.pack_example` for the implementation.

Quick start
-----------
>>> from topobind.models import ModelConfig, SequenceDataset, TextPair, build_model
>>> from topobind.models import train_model, evaluate
>>> pairs = [TextPair("a b c", "c"), TextPair("c b a", "a")]
>>> dataset = SequenceDataset(pairs)
>>> model = build_model(ModelConfig(vocab_size=len(dataset.vocab), max_len=dataset.max_len))
>>> history = train_model(model, dataset, epochs=5, batch_size=2, lr=1e-2,
...                       weight_decay=0.0, device="cpu")
>>> metrics = evaluate(model, dataset, device="cpu")
"""

from __future__ import annotations

from .data import (
    BOS_ID,
    BOS_TOKEN,
    EOS_ID,
    EOS_TOKEN,
    IGNORE_INDEX,
    PAD_ID,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_ID,
    UNK_TOKEN,
    ModelError,
    SequenceDataset,
    TextPair,
    Vocab,
    decode_prompt,
    encode_input,
    pack_example,
    packed_length,
    split_text,
)
from .rnn import LSTMLM
from .train import DEVICE_ENV_VAR, evaluate, pick_device, predict, train, train_model
from .transformer import ARCHITECTURES, POSITION_ENCODINGS, ModelConfig, TransformerLM, build_model

__all__ = [
    "ARCHITECTURES",
    "BOS_ID",
    "BOS_TOKEN",
    "DEVICE_ENV_VAR",
    "EOS_ID",
    "EOS_TOKEN",
    "IGNORE_INDEX",
    "LSTMLM",
    "ModelConfig",
    "ModelError",
    "PAD_ID",
    "PAD_TOKEN",
    "POSITION_ENCODINGS",
    "SPECIAL_TOKENS",
    "SequenceDataset",
    "TextPair",
    "TransformerLM",
    "UNK_ID",
    "UNK_TOKEN",
    "Vocab",
    "build_model",
    "decode_prompt",
    "encode_input",
    "evaluate",
    "pack_example",
    "packed_length",
    "pick_device",
    "predict",
    "split_text",
    "train",
    "train_model",
]
