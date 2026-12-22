"""Tokenisation and dataset utilities for the TopoBind neural baselines.

The neural baselines are deliberately task-agnostic: an example is a pair of
strings whose whitespace-separated tokens are the input and the target
respectively.  This module owns the single encoding convention shared by every
model and by :mod:`topobind.models.train`, so that the exact loss positions are
defined in exactly one place.

Encoding convention
-------------------
A pair ``(input, target)`` is packed into **one causal sequence**::

    <bos>  input_0 ... input_{L-1}  <eos>  <bos>  target_0 ... target_{T-1}  <eos>

The target segment starts after the *second* ``<bos>``; the model is trained
with teacher forcing, i.e. for every position it predicts the next token of that
sequence.  The loss is computed **only** on the target segment, which is the
``T`` target tokens followed by the closing ``<eos>``; every position before the
second ``<bos>`` carries :data:`IGNORE_INDEX` (``-100``) as its label.  Masking
the input positions is required: the benchmark measures reasoning on the answer,
not the ability to copy the prompt.

Concretely :func:`pack_example` returns ``(model_input, loss_labels)`` where::

    prefix       = [<bos>] + input + [<eos>] + [<bos>]
    model_input  = prefix + target
    loss_labels  = [-100] * (len(prefix) - 1) + target + [<eos>]

``model_input[i]`` is the token fed at step ``i`` and ``loss_labels[i]`` is the
token it must predict.  Because the first supervised prediction is ``target[0]``
and it is produced after consuming the whole prefix, autoregressive decoding
starts from exactly ``prefix`` (see :func:`decode_prompt`).  Training and
generation therefore agree, which is verified by the tests.

The packed length of a pair is therefore ``len(input) + len(target) + 4`` (see
:func:`packed_length`); :attr:`SequenceDataset.max_len` is the maximum packed
length over the dataset and is the value a model must be built with.

This module is intentionally torch-free so that dataset preparation and
statistics are importable without the optional torch dependency.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

from ..errors import TopoBindError

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

#: The four special tokens, in their fixed id order.
SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

#: Label used for positions that must not contribute to the training loss.
IGNORE_INDEX = -100


class ModelError(TopoBindError, ValueError):
    """Raised when a neural baseline is built from invalid data or options.

    This covers malformed tokens, examples that do not fit the declared
    ``max_len``, inconsistent model configurations and unavailable devices.  It
    subclasses :class:`~topobind.errors.TopoBindError` as well as
    :class:`ValueError`, matching the error discipline of the rest of the
    package.
    """


def split_text(text: str) -> list[str]:
    """Split a whitespace-separated token string into a list of tokens.

    Parameters
    ----------
    text:
        A string whose tokens are separated by arbitrary whitespace.

    Returns
    -------
    list[str]
        The tokens; ``""`` and whitespace-only strings yield ``[]``.
    """
    if not isinstance(text, str):
        raise ModelError(f"text must be a str, got {type(text).__name__}")
    return text.split()


class Vocab:
    """A deterministic token-to-id mapping with four fixed special tokens.

    The vocabulary always begins with :data:`SPECIAL_TOKENS` in the fixed order
    ``pad=0, bos=1, eos=2, unk=3``.  Every other token is appended in *sorted*
    order, so the mapping is independent of the order in which tokens are
    supplied and model checkpoints stay comparable across runs.

    Tokens must be non-empty and free of whitespace: that invariant makes
    ``decode(encode(tokens)) == tokens`` and ``decode_text`` a faithful inverse
    of the token stream.

    Parameters
    ----------
    tokens:
        Iterable of regular token strings.  Special tokens may be supplied and
        are ignored; duplicates are collapsed.

    Raises
    ------
    ModelError
        If a token is not a string, is empty, or contains whitespace.
    """

    def __init__(self, tokens: Iterable[str]) -> None:
        regular: set[str] = set()
        for token in tokens:
            if not isinstance(token, str):
                raise ModelError(f"vocabulary tokens must be str, got {type(token).__name__}")
            if token in SPECIAL_TOKENS:
                continue
            if not token:
                raise ModelError("vocabulary tokens must be non-empty")
            if any(char.isspace() for char in token):
                raise ModelError(f"vocabulary token {token!r} contains whitespace")
            regular.add(token)
        self._tokens: tuple[str, ...] = SPECIAL_TOKENS + tuple(sorted(regular))
        self._index: dict[str, int] = {token: i for i, token in enumerate(self._tokens)}

    # ------------------------------------------------------------------ dunder
    def __len__(self) -> int:
        """Return the number of tokens, including the four special tokens."""
        return len(self._tokens)

    def __contains__(self, token: object) -> bool:
        """Return whether ``token`` is a known token string."""
        return token in self._index

    def __iter__(self) -> Iterator[str]:
        """Iterate over all tokens in id order."""
        return iter(self._tokens)

    def __repr__(self) -> str:
        """Return a compact representation with the vocabulary size."""
        return f"Vocab(size={len(self._tokens)})"

    # -------------------------------------------------------------- properties
    @property
    def tokens(self) -> tuple[str, ...]:
        """All tokens in id order (special tokens first)."""
        return self._tokens

    @property
    def token_to_id(self) -> Mapping[str, int]:
        """A read-only mapping from token strings to ids."""
        return MappingProxyType(self._index)

    @property
    def pad_id(self) -> int:
        """Id of the padding token (``0``)."""
        return PAD_ID

    @property
    def bos_id(self) -> int:
        """Id of the beginning-of-sequence token (``1``)."""
        return BOS_ID

    @property
    def eos_id(self) -> int:
        """Id of the end-of-sequence token (``2``)."""
        return EOS_ID

    @property
    def unk_id(self) -> int:
        """Id of the unknown-token placeholder (``3``)."""
        return UNK_ID

    # --------------------------------------------------------------- encoding
    def encode(
        self,
        tokens: Iterable[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Map token strings to ids, using :attr:`unk_id` for unknown tokens.

        Parameters
        ----------
        tokens:
            Token strings to encode.
        add_bos:
            If true, prepend :attr:`bos_id`.
        add_eos:
            If true, append :attr:`eos_id`.

        Returns
        -------
        list[int]
            One id per token, in order.
        """
        ids = [self._index.get(token, UNK_ID) for token in tokens]
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def encode_text(self, text: str) -> list[int]:
        """Split ``text`` on whitespace and encode the resulting tokens."""
        return self.encode(split_text(text))

    def decode(self, ids: Iterable[int], *, skip_special: bool = True) -> list[str]:
        """Map ids back to token strings.

        Parameters
        ----------
        ids:
            Integer ids to decode.
        skip_special:
            If true (the default), the four special tokens are omitted; this
            makes :meth:`decode` the inverse of :meth:`encode` for regular
            token sequences.

        Returns
        -------
        list[str]
            The decoded tokens.

        Raises
        ------
        ModelError
            If an id is not an integer in ``[0, len(self))``.
        """
        tokens: list[str] = []
        for raw in ids:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ModelError(f"token ids must be ints, got {type(raw).__name__}")
            if not 0 <= raw < len(self._tokens):
                raise ModelError(f"token id {raw!r} is outside the vocabulary [0, {len(self)})")
            token = self._tokens[raw]
            if skip_special and token in SPECIAL_TOKENS:
                continue
            tokens.append(token)
        return tokens

    def decode_text(self, ids: Iterable[int]) -> str:
        """Decode ids to a whitespace-joined token string, dropping specials."""
        return " ".join(self.decode(ids))

    # -------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        """Serialise the vocabulary to a JSON-compatible dictionary."""
        return {"version": 1, "tokens": list(self._tokens)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Vocab:
        """Rebuild a vocabulary from :meth:`to_dict` output.

        Raises
        ------
        ModelError
            If ``payload`` is malformed or does not start with the canonical
            special tokens in their fixed order.
        """
        if not isinstance(payload, Mapping):
            raise ModelError(f"vocabulary payload must be a mapping, got {type(payload).__name__}")
        raw_tokens = payload.get("tokens")
        if not isinstance(raw_tokens, (list, tuple)) or not all(
            isinstance(token, str) for token in raw_tokens
        ):
            raise ModelError("vocabulary payload must contain a list of string tokens")
        tokens = list(raw_tokens)
        if tuple(tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ModelError(
                "vocabulary payload must start with "
                f"{list(SPECIAL_TOKENS)}, got {tokens[: len(SPECIAL_TOKENS)]}"
            )
        return cls(tokens[len(SPECIAL_TOKENS) :])


class PairLike(Protocol):
    """Structural type for pair-like inputs to :class:`SequenceDataset`.

    Any object with string ``input_text`` and ``target_text`` attributes is
    accepted and copied into a local :class:`TextPair`; this lets callers use
    their own pair dataclasses (for example ``topobind.tasks.dataset.TextPair``)
    without the model package depending on the task package.
    """

    @property
    def input_text(self) -> str:
        """The whitespace-separated input token string."""
        ...

    @property
    def target_text(self) -> str:
        """The whitespace-separated target token string."""
        ...


@dataclass(frozen=True)
class TextPair:
    """One supervised example: an input token string and a target token string.

    Both strings are whitespace-separated token streams.  No task-specific
    interpretation is attached to them, which keeps the baselines usable for
    any symbolic-reasoning task whose inputs and outputs can be tokenised.
    """

    input_text: str
    target_text: str

    def __post_init__(self) -> None:
        """Validate that both fields are strings."""
        if not isinstance(self.input_text, str):
            raise ModelError(f"input_text must be a str, got {type(self.input_text).__name__}")
        if not isinstance(self.target_text, str):
            raise ModelError(f"target_text must be a str, got {type(self.target_text).__name__}")

    def input_tokens(self) -> list[str]:
        """Return the whitespace-split input tokens."""
        return split_text(self.input_text)

    def target_tokens(self) -> list[str]:
        """Return the whitespace-split target tokens."""
        return split_text(self.target_text)


def packed_length(n_input_tokens: int, n_target_tokens: int) -> int:
    """Return the packed sequence length of a pair (see module docstring).

    The packed length accounts for the two framing ``<bos>``/``<eos>`` pairs and
    is ``n_input_tokens + n_target_tokens + 4``.
    """
    if n_input_tokens < 0 or n_target_tokens < 0:
        raise ModelError("token counts must be non-negative")
    return n_input_tokens + n_target_tokens + 4


def encode_input(input_ids: Sequence[int], *, bos_id: int, eos_id: int) -> list[int]:
    """Frame raw input-token ids as ``[<bos>] + input + [<eos>]``."""
    return [bos_id, *(int(token) for token in input_ids), eos_id]


def decode_prompt(input_ids: Sequence[int], *, bos_id: int, eos_id: int) -> list[int]:
    """Return the autoregressive prefix used to generate a target.

    The returned prompt is ``[<bos>] + input + [<eos>] + [<bos>]``: exactly the
    prefix after which :func:`pack_example` supervises its first target token.
    """
    return [*encode_input(input_ids, bos_id=bos_id, eos_id=eos_id), bos_id]


def pack_example(
    input_ids: Sequence[int],
    target_ids: Sequence[int],
    *,
    bos_id: int,
    eos_id: int,
) -> tuple[list[int], list[int]]:
    """Pack one example into ``(model_input, loss_labels)``.

    The packed sequence is ``<bos> input <eos> <bos> target <eos>``; the
    returned ``model_input`` is that sequence without its last token and
    ``loss_labels`` predicts the next token at every position, with every
    position before the target segment set to :data:`IGNORE_INDEX`.

    Parameters
    ----------
    input_ids:
        Raw input token ids (no framing specials).
    target_ids:
        Raw target token ids (no framing specials).
    bos_id:
        Id of the ``<bos>`` token, normally :attr:`Vocab.bos_id`.
    eos_id:
        Id of the ``<eos>`` token, normally :attr:`Vocab.eos_id`.

    Returns
    -------
    tuple[list[int], list[int]]
        ``(model_input, loss_labels)``, of equal length.  ``loss_labels``
        contains :data:`IGNORE_INDEX` on input positions and the target tokens
        plus the closing ``<eos>`` afterwards.
    """
    prefix = decode_prompt(input_ids, bos_id=bos_id, eos_id=eos_id)
    model_input = [*prefix, *(int(token) for token in target_ids)]
    target_segment = [*(int(token) for token in target_ids), eos_id]
    loss_labels = [IGNORE_INDEX] * (len(prefix) - 1) + target_segment
    if len(model_input) != len(loss_labels):
        raise ModelError("internal packing error: input and label lengths differ")
    return model_input, loss_labels


class SequenceDataset:
    """A collection of :class:`TextPair` examples sharing one :class:`Vocab`.

    The vocabulary is built from all input and target tokens (unless an existing
    vocabulary is supplied, e.g. when splitting a dataset, so the train and
    validation splits share identical ids).

    ``max_len`` is the maximum *packed* sequence length (see
    :func:`packed_length`); it is inferred from the data when omitted.  A model
    must be built with ``ModelConfig(max_len=dataset.max_len)``.  Examples that
    do not fit an explicitly supplied ``max_len`` are rejected at construction
    time rather than silently truncated.

    Parameters
    ----------
    pairs:
        Examples: :class:`TextPair` instances, ``(input_text, target_text)``
        string tuples, or any pair-like object exposing string ``input_text``
        and ``target_text`` attributes.
    vocab:
        Optional pre-built vocabulary.  When omitted, one is built from the
        tokens of ``pairs``.
    max_len:
        Optional maximum packed sequence length.  Defaults to the longest
        packed example; must be at least ``4`` even for an empty dataset.

    Raises
    ------
    ModelError
        If an item is malformed, if ``max_len`` is too small, or if an example
        exceeds ``max_len``.
    """

    def __init__(
        self,
        pairs: Iterable[TextPair | tuple[str, str] | PairLike],
        vocab: Vocab | None = None,
        max_len: int | None = None,
    ) -> None:
        items: list[TextPair] = []
        for item in pairs:
            if isinstance(item, TextPair):
                items.append(item)
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                first, second = item
                if not isinstance(first, str) or not isinstance(second, str):
                    raise ModelError("dataset pairs must be (str, str) tuples of token strings")
                items.append(TextPair(first, second))
            elif hasattr(item, "input_text") and hasattr(item, "target_text"):
                # Structural typing keeps this module independent of ``topobind.tasks``:
                # any pair-like object (e.g. ``topobind.tasks.dataset.TextPair``) is
                # accepted and copied into a local TextPair.
                input_text = item.input_text
                target_text = item.target_text
                if not isinstance(input_text, str) or not isinstance(target_text, str):
                    raise ModelError(
                        "pair-like objects must expose string input_text/target_text "
                        f"attributes, got {type(item).__name__}"
                    )
                items.append(TextPair(input_text, target_text))
            else:
                raise ModelError(
                    "dataset items must be TextPair, pair-like objects with input_text/"
                    "target_text attributes, or (input_text, target_text) tuples, "
                    f"got {type(item).__name__}"
                )
        self._pairs: tuple[TextPair, ...] = tuple(items)

        if vocab is None:
            vocab = Vocab(
                token
                for pair in self._pairs
                for token in (*pair.input_tokens(), *pair.target_tokens())
            )
        if not isinstance(vocab, Vocab):
            raise ModelError(f"vocab must be a Vocab, got {type(vocab).__name__}")
        self._vocab = vocab

        self._input_ids: tuple[tuple[int, ...], ...] = tuple(
            tuple(vocab.encode(pair.input_tokens())) for pair in self._pairs
        )
        self._target_ids: tuple[tuple[int, ...], ...] = tuple(
            tuple(vocab.encode(pair.target_tokens())) for pair in self._pairs
        )

        required = max(
            (
                packed_length(len(input_ids), len(target_ids))
                for input_ids, target_ids in zip(self._input_ids, self._target_ids)
            ),
            default=packed_length(0, 0),
        )
        if max_len is None:
            self._max_len = required
        else:
            min_max_len = packed_length(0, 0)
            if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < min_max_len:
                raise ModelError(f"max_len must be an int >= {min_max_len}, got {max_len!r}")
            if required > max_len:
                raise ModelError(
                    f"longest example needs {required} packed tokens but max_len is {max_len}; "
                    "increase max_len or shorten the examples"
                )
            self._max_len = max_len

    # ---------------------------------------------------------------- dunder
    def __len__(self) -> int:
        """Return the number of examples."""
        return len(self._pairs)

    def __repr__(self) -> str:
        """Return a compact summary of the dataset."""
        return (
            f"SequenceDataset(n={len(self)}, vocab_size={len(self._vocab)}, "
            f"max_len={self._max_len})"
        )

    # ------------------------------------------------------------- properties
    @property
    def pairs(self) -> tuple[TextPair, ...]:
        """The examples as immutable :class:`TextPair` instances."""
        return self._pairs

    @property
    def vocab(self) -> Vocab:
        """The shared vocabulary."""
        return self._vocab

    @property
    def max_len(self) -> int:
        """Maximum packed sequence length over the dataset (at least ``4``)."""
        return self._max_len

    # --------------------------------------------------------------- accessors
    def _check_index(self, index: int) -> int:
        """Validate ``index`` and return it as an ``int``."""
        if not isinstance(index, int) or isinstance(index, bool):
            raise ModelError(f"index must be an int, got {type(index).__name__}")
        if not 0 <= index < len(self._pairs):
            raise ModelError(f"index {index} out of range for dataset of size {len(self._pairs)}")
        return index

    def input_token_ids(self, index: int) -> list[int]:
        """Return the raw input token ids (without framing specials) of an example."""
        return list(self._input_ids[self._check_index(index)])

    def target_token_ids(self, index: int) -> list[int]:
        """Return the raw target token ids (without framing specials) of an example."""
        return list(self._target_ids[self._check_index(index)])

    def input_text(self, index: int) -> str:
        """Return the input text of an example."""
        return self._pairs[self._check_index(index)].input_text

    def target_text(self, index: int) -> str:
        """Return the target text of an example."""
        return self._pairs[self._check_index(index)].target_text

    # ---------------------------------------------------------------- iteration
    def examples(self) -> Iterator[tuple[list[int], list[int]]]:
        """Yield ``(input_ids, target_ids)``: raw ids, no framing specials.

        The framing and loss masking are applied by :func:`pack_example`;
        :meth:`packed_examples` combines both steps.
        """
        for input_ids, target_ids in zip(self._input_ids, self._target_ids):
            yield list(input_ids), list(target_ids)

    def packed_examples(self) -> Iterator[tuple[list[int], list[int]]]:
        """Yield ``(model_input, loss_labels)`` for every example.

        ``model_input`` is the causal input sequence and ``loss_labels`` has
        :data:`IGNORE_INDEX` on all input positions; see :func:`pack_example`.
        """
        for input_ids, target_ids in self.examples():
            yield pack_example(
                input_ids,
                target_ids,
                bos_id=self._vocab.bos_id,
                eos_id=self._vocab.eos_id,
            )

    # ---------------------------------------------------------------- splitting
    def split(self, frac: float = 0.8, seed: int = 0) -> tuple[SequenceDataset, SequenceDataset]:
        """Shuffle and split into ``(train, validation)`` datasets.

        Parameters
        ----------
        frac:
            Fraction of examples in the first (training) split, in ``(0, 1)``.
        seed:
            Seed of the local :class:`random.Random`; the same seed always gives
            the same split.

        Returns
        -------
        tuple[SequenceDataset, SequenceDataset]
            Two datasets sharing this dataset's vocabulary and ``max_len``.

        Raises
        ------
        ModelError
            If there are fewer than two examples or ``frac`` is not in
            ``(0, 1)``.
        """
        if (
            not isinstance(frac, (int, float))
            or isinstance(frac, bool)
            or not 0.0 < float(frac) < 1.0
        ):
            raise ModelError(f"frac must be in (0, 1), got {frac!r}")
        if len(self._pairs) < 2:
            raise ModelError("cannot split a dataset with fewer than 2 examples")
        order = list(range(len(self._pairs)))
        random.Random(seed).shuffle(order)
        n_train = int(round(frac * len(order)))
        n_train = min(max(n_train, 1), len(order) - 1)
        train_indices, val_indices = order[:n_train], order[n_train:]
        train = SequenceDataset(
            [self._pairs[i] for i in train_indices], vocab=self._vocab, max_len=self._max_len
        )
        val = SequenceDataset(
            [self._pairs[i] for i in val_indices], vocab=self._vocab, max_len=self._max_len
        )
        return train, val

    # -------------------------------------------------------------- statistics
    def statistics(self) -> dict[str, int | float]:
        """Return descriptive statistics about the dataset.

        Returns
        -------
        dict[str, int | float]
            ``n_pairs``, ``vocab_size``, ``max_len``, ``max_input_tokens``,
            ``max_target_tokens``, ``mean_input_tokens`` and
            ``mean_target_tokens``.
        """
        n = len(self._pairs)
        input_lengths = [len(ids) for ids in self._input_ids]
        target_lengths = [len(ids) for ids in self._target_ids]
        return {
            "n_pairs": n,
            "vocab_size": len(self._vocab),
            "max_len": self._max_len,
            "max_input_tokens": max(input_lengths, default=0),
            "max_target_tokens": max(target_lengths, default=0),
            "mean_input_tokens": (sum(input_lengths) / n) if n else 0.0,
            "mean_target_tokens": (sum(target_lengths) / n) if n else 0.0,
        }
