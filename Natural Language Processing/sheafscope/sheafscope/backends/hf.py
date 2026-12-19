"""Local Hugging Face causal-LM backend (Qwen2.5/Qwen3, Phi-3, Llama, Gemma, ...).

This backend is the only place in SheafScope that touches a local model
runtime.  Everything it returns is framework-free:

* :meth:`HFBackend.hidden_states` returns per-layer ``float32`` numpy arrays
  aligned to *character offsets* of the source text, so the linear layer can
  pool states over arbitrary spans without re-tokenising;
* :meth:`HFBackend.next_token_distribution` returns a
  :class:`~sheafscope.geometry.fisher.SparseDistribution` over vocabulary ids,
  so the statistical layer never sees a torch tensor.

Layer indexing convention (important for the linear/statistical layers)
-----------------------------------------------------------------------
``hidden_states`` forwards with ``output_hidden_states=True``.  In every
transformers version the resulting tuple has ``n_layers + 1`` entries:

* index ``0``  -> token embeddings (the output of the embedding lookup),
* index ``i``  -> the output of transformer block ``i`` for ``i = 1..n_layers``.

So ``hidden_states[-1]`` is the output of the last transformer block (the
pre-final-norm residual stream -- ``last_hidden_state`` from ``model(...)`` *is*
the final-norm version, but the tuple's last entry is the block output).  Both
conventions are reported in :attr:`~sheafscope.core.types.HiddenStateBatch.layers`
under the same integer index, and :meth:`Backend.default_layers` probes
55% / 70% / 85% of depth.

Version tolerance
-----------------
The module imports ``torch``/``transformers`` lazily so that the pure-numpy
layers of SheafScope remain importable without the ``hf`` extra.  The
``dtype=`` / ``torch_dtype=`` keyword of ``from_pretrained`` changed in
transformers 5.x; the loader tries the modern spelling, verifies that the
requested dtype actually took effect, and falls back to the legacy spelling.
"""

from __future__ import annotations

import gc
import logging
import os
import time
from typing import Any, Sequence

import numpy as np

from sheafscope.backends.base import Backend, BackendInfo
from sheafscope.core.errors import BackendError
from sheafscope.core.types import Generation, HiddenStateBatch
from sheafscope.geometry.fisher import SparseDistribution

_log = logging.getLogger(__name__)

#: Aliases accepted in ``dtype=``.
_DTYPE_ALIASES = {
    "float16": "float16",
    "fp16": "float16",
    "half": "float16",
    "float32": "float32",
    "fp32": "float32",
    "float": "float32",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
}

#: Conversation roles used by ``apply_chat_template``.
_ROLE_SYSTEM = "system"
_ROLE_USER = "user"

#: Characters of a remote error body echoed into messages.
_MAX_ERR_BODY = 400


class HFBackend(Backend):
    """A local ``transformers`` causal language model.

    Parameters
    ----------
    model:
        Hugging Face Hub id or local directory, e.g.
        ``"Qwen/Qwen2.5-0.5B-Instruct"``.
    device:
        ``"auto"`` (cuda > mps > cpu) or an explicit torch device string.
    dtype:
        ``"auto"`` -> ``float16`` on cuda/mps and ``float32`` on cpu.
    layers:
        Default transformer-block indices probed by :meth:`hidden_states`
        (``0`` is the embedding layer).  ``None`` uses
        :meth:`Backend.default_layers` (55/70/85% of depth).
    revision:
        Optional Hub revision/branch/commit.
    trust_remote_code:
        Forwarded to ``from_pretrained`` (custom modelling code).
    local_files_only:
        Never hit the network; fail instead.
    load_in_4bit:
        Quantise with bitsandbytes (CUDA only).
    max_context:
        Override the context length derived from the model config.
    use_chat_template:
        Wrap prompts in the tokenizer's chat template for generation and
        next-token distributions.  Hidden states always use the raw text so
        character offsets stay aligned with the user's string.
    seed:
        Default sampling seed used when ``generate(seed=None)``.
    attn_implementation:
        Optional attention kernel (``"eager"``, ``"sdpa"``, ``"flash_attention_2"``).
    hf_home:
        Optional ``HF_HOME`` cache directory; set before importing transformers.
    """

    #: Batch size used by :meth:`embed` (bounds peak memory on consumer GPUs).
    embed_batch_size = 8

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        *,
        device: str = "auto",
        dtype: str = "auto",
        layers: Sequence[int] | None = None,
        revision: str | None = None,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        load_in_4bit: bool = False,
        max_context: int | None = None,
        use_chat_template: bool = True,
        seed: int = 0,
        attn_implementation: str | None = None,
        hf_home: str | None = None,
    ) -> None:
        if hf_home is not None:
            # huggingface_hub reads HF_HOME at import time; do this first.
            os.environ["HF_HOME"] = os.path.abspath(os.path.expanduser(str(hf_home)))
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - exercised only without extras
            raise BackendError(
                "the 'hf' backend requires torch and transformers; "
                "install them with `pip install sheafscope[hf]`"
            ) from exc
        self._torch = torch
        self.model_id = str(model)
        self.use_chat_template = bool(use_chat_template)
        self.seed = int(seed)
        self.revision = revision
        self.trust_remote_code = bool(trust_remote_code)
        self.local_files_only = bool(local_files_only)
        self.load_in_4bit = bool(load_in_4bit)
        self.attn_implementation = attn_implementation
        self._default_layers: list[int] | None = (
            [int(x) for x in layers] if layers is not None else None
        )

        # ---------------------------------------------------------- device
        self._device = self._resolve_device(torch, device)
        self._dtype_name = self._resolve_dtype_name(dtype, str(self._device))
        self._torch_dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[self._dtype_name]

        # --------------------------------------------------------- tokenizer
        tok_kwargs: dict[str, Any] = {
            "revision": revision,
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, **tok_kwargs)
        except Exception as exc:
            raise BackendError(
                f"could not load tokenizer for {self.model_id!r}: {_err_text(exc)}"
            ) from exc
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        # Left padding keeps the generation prompt at the end of a batch.
        tokenizer.padding_side = "left"

        # ------------------------------------------------------------- model
        model_obj = self._load_model(torch)
        if not self.load_in_4bit:
            model_obj.to(self._device)
        model_obj.eval()
        model_obj.requires_grad_(False)
        self.tokenizer = tokenizer
        self.model = model_obj

        # -------------------------------------------------------------- info
        cfg = model_obj.config
        hidden_dim = _first_int(
            getattr(cfg, "hidden_size", None),
            getattr(cfg, "n_embd", None),
            getattr(cfg, "d_model", None),
        )
        n_layers = _first_int(
            getattr(cfg, "num_hidden_layers", None),
            getattr(cfg, "n_layer", None),
            getattr(cfg, "num_layers", None),
        )
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else None
        self.n_layers = int(n_layers) if n_layers is not None else None
        self.vocab_size = _first_int(
            getattr(cfg, "vocab_size", None), len(tokenizer)
        )
        config_ctx = _first_int(
            getattr(cfg, "max_position_embeddings", None),
            getattr(cfg, "n_positions", None),
            getattr(cfg, "seq_length", None),
        )
        self.max_context = int(max_context or config_ctx or 2048)
        if self._default_layers is not None:
            self._validate_layers(self._default_layers)

        self.info = BackendInfo(
            name="hf",
            model=self.model_id,
            device=str(self._device),
            dtype=self._dtype_name,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
            vocab_size=self.vocab_size,
            max_context=self.max_context,
            capabilities=frozenset(
                {"generate", "hidden_states", "distribution", "embed", "tokenize"}
            ),
            extra={"revision": revision, "load_in_4bit": bool(load_in_4bit)},
        )
        _log.info(
            "loaded hf backend: %s (%s, %s, %d layers, hidden=%d, ctx=%d)",
            self.model_id,
            self._device,
            self._dtype_name,
            self.n_layers or 0,
            self.hidden_dim or 0,
            self.max_context,
        )

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _resolve_device(torch: Any, device: str) -> Any:
        name = str(device or "auto").strip().lower()
        if name == "auto":
            if torch.cuda.is_available():
                name = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                name = "mps"
            else:
                name = "cpu"
        dev = torch.device(name)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise BackendError("device='cuda' requested but CUDA is not available")
        if dev.type == "mps" and not torch.backends.mps.is_available():
            raise BackendError("device='mps' requested but the MPS backend is not available")
        if dev.type not in {"cpu", "cuda", "mps"}:
            raise BackendError(f"unsupported device {device!r}; expected auto/cpu/cuda/mps")
        return dev

    @staticmethod
    def _resolve_dtype_name(dtype: str, device_type: str) -> str:
        name = str(dtype or "auto").strip().lower().replace("torch.", "")
        if name == "auto":
            # float16 is unsupported for some ops on cpu; bfloat16 is not
            # supported on MPS, so the safe split is fp16 on accelerators.
            return "float32" if device_type == "cpu" else "float16"
        if name not in _DTYPE_ALIASES:
            raise BackendError(
                f"unsupported dtype {dtype!r}; expected auto/{sorted(_DTYPE_ALIASES)}"
            )
        resolved = _DTYPE_ALIASES[name]
        if device_type == "mps" and resolved == "bfloat16":
            raise BackendError("bfloat16 is not supported on MPS; use float16 or float32")
        return resolved

    def _load_model(self, torch: Any) -> Any:
        from transformers import AutoModelForCausalLM

        kwargs: dict[str, Any] = {
            "revision": self.revision,
            "trust_remote_code": self.trust_remote_code,
            "local_files_only": self.local_files_only,
        }
        if self.attn_implementation is not None:
            kwargs["attn_implementation"] = self.attn_implementation
        if self.load_in_4bit:
            if self._device.type != "cuda":
                raise BackendError("load_in_4bit=True requires a CUDA device")
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise BackendError(
                    "load_in_4bit=True requires `bitsandbytes` and a recent transformers"
                ) from exc
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self._torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto"

        dtype = self._torch_dtype
        try:
            model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype, **kwargs)
        except TypeError as exc:
            # transformers < 4.56 spells the keyword ``torch_dtype``.
            if "dtype" not in str(exc).lower():
                raise
            _log.debug("dtype= rejected (%s); retrying with torch_dtype=", exc)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=dtype, **kwargs
            )
        except Exception as exc:
            raise BackendError(
                f"could not load model {self.model_id!r}: {_err_text(exc)}"
            ) from exc

        # Verify the requested dtype was honoured (older transformers silently
        # ignore an unknown ``dtype=`` kwarg and fall back to the config dtype).
        if not self.load_in_4bit and _param_dtype(model) != dtype:
            actual = _param_dtype(model)
            _log.warning(
                "dtype= was not honoured (got %s, wanted %s); retrying with torch_dtype=",
                actual,
                dtype,
            )
            try:
                retry = AutoModelForCausalLM.from_pretrained(
                    self.model_id, torch_dtype=dtype, **kwargs
                )
            except TypeError as exc:  # pragma: no cover - very old transformers
                _log.warning("legacy dtype fallback failed: %s", exc)
            else:
                if _param_dtype(retry) == dtype:
                    model = retry
                else:  # pragma: no cover - defensive
                    raise BackendError(
                        f"could not load {self.model_id!r} in {self._dtype_name}; "
                        f"model reports dtype {_param_dtype(retry)}"
                    )
        return model

    # ---------------------------------------------------------------- guards
    def _require_loaded(self) -> None:
        if getattr(self, "model", None) is None:
            raise BackendError("this HFBackend has been closed and cannot be reused")

    def _has_chat_template(self) -> bool:
        tok = getattr(self, "tokenizer", None)
        return bool(getattr(tok, "chat_template", None))

    def _validate_layers(self, layers: Sequence[int]) -> list[int]:
        n = self.n_layers
        out = [int(layer) for layer in layers]
        for layer in out:
            if layer < 0 or (n is not None and layer > n):
                raise BackendError(
                    f"hidden layer {layer} out of range; model has layers 0..{n} "
                    f"(0 = embeddings)"
                )
        return sorted(set(out))

    # ----------------------------------------------------------- input build
    def _chat_inputs(self, prompt: str, system: str | None) -> dict[str, Any]:
        """Chat-template the prompt and return ``input_ids``/``attention_mask``."""
        torch = self._torch
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": _ROLE_SYSTEM, "content": str(system)})
        messages.append({"role": _ROLE_USER, "content": prompt})
        tokenizer = self.tokenizer
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
            )
        except Exception as exc:
            raise BackendError(f"chat template application failed: {_err_text(exc)}") from exc
        inputs = _as_input_dict(encoded, torch)
        return self._move_to_device(inputs)

    def _raw_inputs(self, text: str) -> dict[str, Any]:
        tokenizer = self.tokenizer
        encoding = tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=True,
        )
        inputs = {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
        }
        return self._move_to_device(inputs)

    def _prompt_inputs(self, prompt: str, system: str | None) -> dict[str, Any]:
        if self.use_chat_template and self._has_chat_template():
            return self._chat_inputs(prompt, system)
        if system:
            # No chat template available: fold the system prompt into the text
            # rather than silently dropping it.
            return self._raw_inputs(f"{system}\n\n{prompt}")
        return self._raw_inputs(prompt)

    def _move_to_device(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {k: v.to(self._device) for k, v in inputs.items()}

    def _validate_context(self, inputs: dict[str, Any], max_new_tokens: int) -> dict[str, Any]:
        """Left-truncate a generation prompt to ``max_context - max_new_tokens``.

        Generation needs room for the completion, so a long prompt is shortened
        from the *front* (the most recent context is what conditions the next
        token).  Raises when the model cannot fit even one new token.
        """
        if max_new_tokens >= self.max_context:
            raise BackendError(
                f"max_new_tokens={max_new_tokens} leaves no context for the prompt "
                f"(max_context={self.max_context})"
            )
        budget = self.max_context - int(max_new_tokens)
        input_ids = inputs["input_ids"]
        length = int(input_ids.shape[-1])
        if length <= budget:
            return inputs
        _log.debug("truncating prompt from %d to %d tokens", length, budget)
        truncated: dict[str, Any] = {}
        for key, value in inputs.items():
            if hasattr(value, "shape") and value.ndim >= 2 and value.shape[-1] == length:
                truncated[key] = value[..., length - budget :]
            else:  # pragma: no cover - no such keys for text models
                truncated[key] = value
        return truncated

    # -------------------------------------------------------------- generate
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        n: int = 1,
        stop: Sequence[str] | None = None,
        seed: int | None = None,
        system: str | None = None,
    ) -> list[Generation]:
        """Return ``n`` completions for ``prompt``.

        ``temperature == 0`` is greedy decoding (deterministic; ``n`` copies of
        the one greedy answer).  ``temperature > 0`` draws ``n`` samples in a
        single ``generate`` call (``num_return_sequences=n``).  Sampling uses
        ``top_p=0.95`` with top-k/repetition-penalty filters neutralised so the
        contract is exactly ``(temperature, top_p)``.

        ``Generation.text`` is decoded only from the newly generated ids (the
        prompt is never included) and is cut at the earliest stop string.
        ``Generation.token_ids`` always lists the raw generated ids, so it can
        extend a little beyond a stop-truncated ``text``.
        """
        self._require_loaded()
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if n < 1:
            raise ValueError("n must be >= 1")
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if max_new_tokens >= self.max_context:
            raise BackendError(
                f"max_new_tokens={max_new_tokens} >= max_context={self.max_context}"
            )

        torch = self._torch
        t0 = time.perf_counter()
        sampling = float(temperature) > 0.0
        inputs = self._prompt_inputs(prompt, system)
        inputs = self._validate_context(inputs, max_new_tokens)
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }
        if sampling:
            kwargs.update(
                do_sample=True,
                temperature=float(temperature),
                top_p=0.95,
                top_k=0,
                repetition_penalty=1.0,
                num_return_sequences=int(n),
            )
        else:
            kwargs.update(do_sample=False, num_return_sequences=1)

        effective_seed = int(seed) if seed is not None else self.seed
        generator = self._make_generator(effective_seed) if sampling else None
        with torch.inference_mode():
            sequences = self._generate_sequences(inputs, kwargs, generator, effective_seed)
        if not sampling and n > 1:
            # Greedy decoding cannot return n sequences; replicate.
            sequences = sequences.repeat_interleave(n, dim=0)

        generated = sequences[:, prompt_tokens:]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        out: list[Generation] = []
        for row in generated:
            new_ids = [int(t) for t in row.tolist()]
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            text, cut_by_stop = _strip_stop_strings(text, stop)
            finish_reason = (
                "length"
                if (not cut_by_stop and len(new_ids) >= max_new_tokens)
                else "stop"
            )
            out.append(
                Generation(
                    text=text,
                    token_ids=new_ids,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    meta={
                        "latency_ms": latency_ms,
                        "temperature": float(temperature),
                        "seed": effective_seed,
                    },
                )
            )
        return out

    def _generate_sequences(
        self, inputs: dict[str, Any], kwargs: dict[str, Any], generator: Any, seed: int
    ) -> Any:
        torch = self._torch
        if generator is not None:
            try:
                return self.model.generate(**inputs, generator=generator, **kwargs)
            except (TypeError, ValueError, RuntimeError) as exc:
                # transformers 5.x dropped the ``generator=`` generation kwarg
                # (it is forwarded to the model and rejected); some older MPS
                # builds also reject it.  Fall back to the global RNG seed.
                _log.debug("generator= rejected by generate (%s); using manual_seed", exc)
        torch.manual_seed(seed)
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "manual_seed"):
            try:
                mps.manual_seed(seed)
            except Exception:  # pragma: no cover - older torch builds
                pass
        return self.model.generate(**inputs, **kwargs)

    def _make_generator(self, seed: int) -> Any:
        """Fresh per-call ``torch.Generator`` on the model device (best effort)."""
        torch = self._torch
        try:
            generator = torch.Generator(device=self._device)
            generator.manual_seed(int(seed))
            return generator
        except Exception:  # pragma: no cover - device without generator support
            return None

    # --------------------------------------------------------- hidden states
    def hidden_states(
        self,
        text: str,
        *,
        layers: Sequence[int] | None = None,
        system: str | None = None,
    ) -> HiddenStateBatch:
        """Token-aligned hidden states for ``text``.

        The text is tokenised *raw* (no chat template) so that character offsets
        line up with the caller's string.  ``system`` is accepted for API
        symmetry but is ignored here: prepending a system prompt would shift the
        offsets and defeat span pooling.  Use :meth:`next_token_distribution`
        or :meth:`generate` when a system prompt is needed.
        """
        self._require_loaded()
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if system:
            _log.debug("hidden_states ignores system= to preserve character offsets")
        if not getattr(self.tokenizer, "is_fast", False):
            raise BackendError(
                "hidden_states requires a fast tokenizer (character offsets); "
                "install `tokenizers` or load a fast tokenizer"
            )
        torch = self._torch
        encoding = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_context,
            return_offsets_mapping=True,
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        offsets = np.asarray(encoding["offset_mapping"][0].cpu().numpy(), dtype=np.int64)
        tokens = list(self.tokenizer.convert_ids_to_tokens(input_ids[0].tolist()))
        selected = self._select_layers(layers)
        if input_ids.shape[-1] == 0:
            # Empty text (or a tokenizer that emits nothing): a valid
            # zero-token batch is more useful to callers than an exception.
            empty = np.zeros((0, int(self.hidden_dim or 0)), dtype=np.float32)
            return HiddenStateBatch(
                text=text,
                tokens=[],
                offsets=np.zeros((0, 2), dtype=np.int64),
                layers={layer: empty.copy() for layer in selected},
                model=self.info.model,
            )
        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids.to(self._device),
                attention_mask=attention_mask.to(self._device),
                output_hidden_states=True,
                use_cache=False,
            )
        hidden = outputs.hidden_states
        n_available = len(hidden) - 1
        layer_map: dict[int, np.ndarray] = {}
        for layer in selected:
            if layer > n_available:
                raise BackendError(
                    f"layer {layer} unavailable; model returned {n_available} blocks"
                )
            states = hidden[layer][0].float().cpu().numpy().astype(np.float32, copy=False)
            layer_map[layer] = states
        return HiddenStateBatch(
            text=text,
            tokens=tokens,
            offsets=offsets,
            layers=layer_map,
            model=self.info.model,
        )

    def _select_layers(self, layers: Sequence[int] | None) -> list[int]:
        if layers is not None:
            return self._validate_layers(layers)
        if self._default_layers is not None:
            return self._validate_layers(self._default_layers)
        return self._validate_layers(self.default_layers())

    # ------------------------------------------------------------ distribution
    def next_token_distribution(
        self, prompt: str, *, top_k: int = 64, system: str | None = None
    ) -> SparseDistribution:
        """Top-``top_k`` next-token distribution over vocabulary ids.

        The ids are tokenizer vocabulary indices, identical across calls for the
        same model, so two distributions are directly comparable (union
        support, Fisher--Rao distance) without a token-string round trip.
        """
        self._require_loaded()
        top_k = int(top_k)
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        torch = self._torch
        inputs = self._prompt_inputs(prompt, system)
        # A single forward pass only needs one token of headroom.
        budget = max(1, self.max_context)
        length = int(inputs["input_ids"].shape[-1])
        if length > budget:
            inputs = {k: v[..., length - budget :] for k, v in inputs.items()}
        if int(inputs["input_ids"].shape[-1]) == 0:
            raise BackendError("prompt produced zero tokens; cannot build a distribution")
        with torch.inference_mode():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            )
        logits = outputs.logits[0, -1].float().cpu().numpy()
        probs = _softmax(logits.astype(np.float64, copy=False))
        return SparseDistribution.from_dense(probs, top_k=min(top_k, probs.size))

    # ----------------------------------------------------------------- embed
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Mean-pool the last hidden layer over non-special tokens, L2-normalised.

        Returns ``float32`` of shape ``(len(texts), hidden_dim)``.  Padding and
        special tokens are excluded before pooling; empty texts map to zero
        vectors (which the sheaf layer treats as absent evidence).
        """
        self._require_loaded()
        items = [str(t) for t in texts]
        hidden_dim = int(self.hidden_dim or 0)
        if not items:
            return np.zeros((0, hidden_dim), dtype=np.float32)
        torch = self._torch
        special_ids = set(getattr(self.tokenizer, "all_special_ids", []) or [])
        rows: list[np.ndarray] = []
        for start in range(0, len(items), self.embed_batch_size):
            batch = items[start : start + self.embed_batch_size]
            encoding = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_context,
            )
            input_ids = encoding["input_ids"].to(self._device)
            attention_mask = encoding["attention_mask"].to(self._device)
            if input_ids.shape[-1] == 0:
                # Every text in this batch was empty.
                rows.append(
                    np.zeros((len(batch), int(self.hidden_dim or 0)), dtype=np.float32)
                )
                continue
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
            last = outputs.hidden_states[-1].float().cpu().numpy()
            mask = attention_mask.cpu().numpy().astype(np.float32)
            ids_np = input_ids.cpu().numpy()
            keep = mask.copy()
            if special_ids:
                keep = keep * (~np.isin(ids_np, np.fromiter(special_ids, dtype=np.int64))).astype(
                    np.float32
                )
            # Fall back to all non-pad tokens when every token is "special"
            # (e.g. an empty string either surrounded by template tokens).
            counts = keep.sum(axis=1)
            empty_rows = np.flatnonzero(counts <= 0)
            if empty_rows.size:
                keep[empty_rows] = mask[empty_rows]
                counts = keep.sum(axis=1)
            denom = np.maximum(counts, 1.0).astype(np.float32)
            pooled = (last * keep[:, :, None]).sum(axis=1) / denom[:, None]
            rows.append(pooled.astype(np.float32, copy=False))
        emb = np.concatenate(rows, axis=0) if rows else np.zeros((0, hidden_dim))
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return (emb / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)

    # -------------------------------------------------------------- tokenize
    def tokenize(self, text: str, *, with_offsets: bool = False):
        """Token ids for ``text``; optionally ``(ids, (T, 2) int64 offsets)``.

        Tokenisation is the raw tokenizer encoding (``add_special_tokens=True``)
        and is *not* truncated, so :meth:`count_tokens` reports the true length
        of the input.
        """
        self._require_loaded()
        if not with_offsets:
            return list(self.tokenizer(str(text), add_special_tokens=True)["input_ids"])
        if not getattr(self.tokenizer, "is_fast", False):
            raise BackendError(
                "tokenize(with_offsets=True) requires a fast tokenizer with "
                "character-offset support"
            )
        encoding = self.tokenizer(
            str(text), add_special_tokens=True, return_offsets_mapping=True
        )
        ids = [int(t) for t in encoding["input_ids"]]
        offsets = np.asarray(encoding["offset_mapping"], dtype=np.int64).reshape(-1, 2)
        return ids, offsets

    # ----------------------------------------------------------------- close
    def close(self) -> None:
        """Drop the model/tokenizer and empty the accelerator cache (idempotent)."""
        model = getattr(self, "model", None)
        tokenizer = getattr(self, "tokenizer", None)
        if model is None:
            return
        self.model = None
        self.tokenizer = None
        del model
        del tokenizer
        gc.collect()
        torch = getattr(self, "_torch", None)
        if torch is not None:
            cuda = getattr(torch, "cuda", None)
            if cuda is not None:
                try:
                    cuda.empty_cache()
                except Exception:  # pragma: no cover - no CUDA build
                    pass
            mps = getattr(torch, "mps", None)
            if mps is not None and hasattr(mps, "empty_cache"):
                try:
                    mps.empty_cache()
                except Exception:  # pragma: no cover - older torch builds
                    pass


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------
def _as_input_dict(encoded: Any, torch: Any) -> dict[str, Any]:
    """Normalise ``apply_chat_template`` output (tensor or BatchEncoding)."""
    # transformers' BatchEncoding is a Mapping (in 5.x a UserDict), never a
    # bare tensor -- but test for the mapping interface rather than ``dict``
    # because older versions subclass ``UserDict`` directly.
    if hasattr(encoded, "input_ids") or (
        hasattr(encoded, "keys") and hasattr(encoded, "get")
    ):
        input_ids = encoded["input_ids"]
        mask = encoded.get("attention_mask")
        if mask is None:
            mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": mask}
    tensor = encoded
    return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    total = exp.sum()
    if not np.isfinite(total) or total <= 0:  # pragma: no cover - degenerate logits
        raise BackendError("model produced non-finite logits")
    return exp / total


def _strip_stop_strings(text: str, stop: Sequence[str] | None) -> tuple[str, bool]:
    """Cut ``text`` at the earliest occurrence of any stop string."""
    if not stop:
        return text, False
    earliest = len(text)
    hit = False
    for marker in stop:
        if not marker:
            continue
        index = text.find(marker)
        if index != -1:
            hit = True
            if index < earliest:
                earliest = index
    return text[:earliest], hit


def _param_dtype(model: Any) -> Any:
    """Best-effort dtype of a loaded model across transformers versions."""
    dtype = getattr(model, "dtype", None)
    if dtype is not None and hasattr(dtype, "is_floating_point"):
        return dtype
    parameter = next(model.parameters(), None)
    return parameter.dtype if parameter is not None else None


def _first_int(*values: Any) -> int | None:
    for value in values:
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _err_text(exc: BaseException) -> str:
    text = str(exc).strip()
    if len(text) > _MAX_ERR_BODY:
        text = text[: _MAX_ERR_BODY - 3] + "..."
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__
