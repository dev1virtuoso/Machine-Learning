"""Qwen hidden-state backend (frozen causal LM, no fine-tuning).

The base model is never trained.  We only read its hidden states, which keeps
the probe budget tiny (< 1M parameters) and makes the semantics layer portable:
the same probing code works for Qwen2.5-0.5B on a laptop and for a 3B model on
a single GPU.

Requirements::

    pip install "transformers>=4.51" torch

The model is loaded once and cached in-process.  Encoding is sequential on
purpose: offset bookkeeping stays exact, memory stays bounded, and for the
sentence lengths this system targets (a few hundred tokens) the difference to
padded batching is small.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import Backend, BackendUnavailable, Encoded

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _resolve_device(requested: str) -> str:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - dependency error
        raise BackendUnavailable("torch is required for the Qwen backend") from exc
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_dtype(name: str, device: str):
    import torch

    table = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in table:
        raise BackendUnavailable(f"unknown dtype {name!r}")
    dtype = table[name]
    # MPS is most reliable in float32 for probing; keep the caller's choice if
    # it is explicit, otherwise prefer accuracy over memory here.
    if device == "mps" and name == "auto":
        return torch.float32
    return dtype


@dataclass
class _CacheEntry:
    tokens: List[str]
    offsets: List[Tuple[int, int]]
    hidden: Dict[int, np.ndarray]


class QwenBackend(Backend):
    """Hidden states from a frozen Qwen (or any compatible) causal LM."""

    supports_generation = True

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "auto",
        dtype: str = "float32",
        layers: Optional[Sequence[int]] = None,
        max_length: int = 512,
        cache_dir: Optional[str] = None,
        cache_size: int = 512,
        local_files_only: bool = False,
        revision: Optional[str] = None,
    ) -> None:
        # The cache location must be set before transformers is imported:
        # huggingface_hub resolves HF_HOME at import time.
        if cache_dir:
            os.environ.setdefault("HF_HOME", str(cache_dir))
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_dir) + "/hub")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise BackendUnavailable(
                "install the 'hf' extra: pip install transformers torch"
            ) from exc

        self.model_id = model_id
        self.device = _resolve_device(device)
        self.dtype_name = dtype
        self.max_length = max_length
        self._cache: Dict[Tuple[str, bool], _CacheEntry] = {}
        self._cache_size = cache_size

        cache_dir = str(cache_dir) if cache_dir else None
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                dtype=_resolve_dtype(dtype, self.device),
                low_cpu_mem_usage=True,
                local_files_only=local_files_only,
                revision=revision,
            )
        except Exception as exc:  # pragma: no cover - environment dependent
            raise BackendUnavailable(f"could not load {model_id!r}: {exc}") from exc

        self.model.eval()
        self.model.to(self.device)
        self.hidden_size = int(self.model.config.hidden_size)
        self.n_layers = int(self.model.config.num_hidden_layers)
        available = self.n_layers + 1  # embeddings + one entry per layer
        if layers:
            self.layers = tuple(int(x) % available for x in layers)
        else:
            self.layers = (self.n_layers // 2, self.n_layers)
        self.name = f"qwen:{model_id.split('/')[-1]}"
        self._n_parameters = sum(p.numel() for p in self.model.parameters())

    # -- encoding ----------------------------------------------------------
    def _tokenize(self, text: str) -> Tuple[List[str], List[Tuple[int, int]], List[int]]:
        encoded = self.tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=False,
        )
        ids: List[int] = list(encoded["input_ids"])
        offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
        tokens = self.tokenizer.convert_ids_to_tokens(ids)
        return tokens, offsets, ids

    def encode(self, texts: Sequence[str], keep_tail: bool = False) -> List[Encoded]:
        import torch

        results: List[Encoded] = []
        for text in texts:
            cache_key = (text, keep_tail)
            cached = self._cache.get(cache_key)
            if cached is not None:
                results.append(
                    Encoded(
                        text=text,
                        tokens=cached.tokens,
                        offsets=cached.offsets,
                        hidden={k: v.copy() for k, v in cached.hidden.items()},
                    )
                )
                continue

            tokens, offsets, ids = self._tokenize(text)
            if not ids:
                results.append(
                    Encoded(
                        text=text,
                        tokens=[],
                        offsets=[],
                        hidden={layer: np.zeros((0, self.hidden_size), dtype=np.float32) for layer in self.layers},
                    )
                )
                continue
            if len(ids) > self.max_length:
                if keep_tail:
                    cut = len(ids) - self.max_length
                    tokens = tokens[cut:]
                    offsets = offsets[cut:]
                    ids = ids[cut:]
                else:
                    tokens = tokens[: self.max_length]
                    offsets = offsets[: self.max_length]
                    ids = ids[: self.max_length]

            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            attention = torch.ones_like(input_ids)
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention,
                    output_hidden_states=True,
                    use_cache=False,
                )
            hidden: Dict[int, np.ndarray] = {}
            states = outputs.hidden_states
            for layer in self.layers:
                index = layer if layer < len(states) else len(states) - 1
                array = states[index][0].detach().to("cpu", dtype=torch.float32).numpy()
                hidden[layer] = array
            entry = _CacheEntry(tokens=tokens, offsets=offsets, hidden=hidden)
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[cache_key] = entry
            results.append(
                Encoded(
                    text=text,
                    tokens=tokens,
                    offsets=offsets,
                    hidden={k: v.copy() for k, v in hidden.items()},
                )
            )
        return results

    # -- generation --------------------------------------------------------
    def chat_prompt(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:  # pragma: no cover - template differences
                pass
        return prompt

    def generate(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        seed: Optional[int] = None,
    ) -> List[str]:
        import torch

        if seed is not None:
            torch.manual_seed(seed)
        outputs: List[str] = []
        for prompt in prompts:
            text = self.chat_prompt(prompt)
            encoded = self.tokenizer(
                text, return_tensors="pt", add_special_tokens=False
            ).to(self.device)
            with torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-5),
                    top_p=top_p,
                    pad_token_id=self.tokenizer.pad_token_id
                    or self.tokenizer.eos_token_id,
                )
            new_tokens = generated[0][encoded["input_ids"].shape[1] :]
            outputs.append(
                self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            )
        return outputs

    # -- info --------------------------------------------------------------
    def info(self) -> Dict[str, Any]:
        info = super().info()
        info.update(
            {
                "model_id": self.model_id,
                "dtype": self.dtype_name,
                "parameters": self._n_parameters,
                "max_length": self.max_length,
            }
        )
        return info
