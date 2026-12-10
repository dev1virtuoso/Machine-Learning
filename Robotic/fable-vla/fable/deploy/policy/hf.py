"""HFVLAPolicy: a generic HuggingFace VLM backbone behind the ``VLAPolicy`` contract.

What the adapter claims
-----------------------
We adapt exactly one linear layer -- the final linear readout of the action head --
as a dense additive update::

    W_eff = W_base + D,    base: (m, d),    D: (m, d),    m = chunk_size * action_dim

There are two supported head layouts:

1. **natural head** -- the backbone already exposes an action readout that is an
   ``nn.Linear`` with ``in_features == hidden_size`` and
   ``out_features == chunk_size * action_dim`` (for example
   ``action_out_proj``, ``action_head.proj``, ``action_head.fc``).  We wrap that
   module in :class:`~fable.deploy.policy.base.DenseDeltaLinear` and swap it in, so
   the model's own forward path starts using ``W_base + D``.  At ``D = 0`` this is
   bit-identical to the checkpoint.
2. **no natural head** -- we attach a fresh
   ``DenseDeltaLinear(nn.Linear(hidden, chunk_size*action_dim))`` and feed it the
   pooled hidden state.  This is the "frozen VLM + linear action head" proxy the
   theory is exact for; the head is untrained, so treat its outputs as random until
   an adapter update (or a checkpoint load) has been installed.

Any backbone head with a different output width (e.g. an ``lm_head`` over the full
vocabulary) is **not** wrapped: a dense delta over vocab x hidden would be
hundreds of MB and is not the layer the certificate targets.  OpenVLA's discrete
256-bin head is handled explicitly in :mod:`fable.deploy.policy.openvla`.

Tensor layout
-------------
* input: ``Observation.images[key]`` -> ``(H, W, 3)`` uint8.  With a processor, the
  image and instruction string are passed to ``processor(images=..., text=...)``
  exactly as HuggingFace expects (PIL/numpy image, ``return_tensors="pt"``).  Without
  a processor (injected/fake backbone) the fallback path sends
  ``pixel_values = (1, 3, H, W)`` float32 ``[0, 1]`` and a deterministic
  ``input_ids`` encoding of the instruction (documented as a fallback only).
* head input ``h``: ``(1, hidden)`` float32 -- the pooled last-token hidden state
  (``pool="last"``, the VLA convention: the action token is the last token) or the
  mean over tokens (``pool="mean"``).  ``capture_features`` returns exactly the
  ``(hidden,)`` tensor the head consumes.
* action output: ``(chunk_size, action_dim)`` float32.  A *fresh* head is passed
  through ``tanh`` so its untrained output already lies in ``[-1, 1]``; a wrapped
  natural head is returned raw (a trained L1/regression head already outputs the
  normalised action space; applying ``tanh`` would distort it).
* adapter deltas: ``(m, hidden)`` float32 under the layer name ``"head_out"``.

What is *not* claimed
---------------------
* No real 3B checkpoint was run when writing this module and **no real-model
  numbers are claimed**.  A real HuggingFace / OpenVLA checkpoint needs the steps in
  ``docs/DEPLOYMENT.md`` (download the weights, pick the device/dtype, verify the
  processor, verify the head layout); tests only exercise an injected tiny fake
  backbone.
* The backbone is assumed to be a single-tower / single-forward-pass model; there is
  no generation loop, no KV cache and no action detokenisation here (see
  :mod:`fable.deploy.policy.openvla`).
* Pooling ``last`` ignores the attention mask; for a real batched / padded setup the
  caller must pass an unpadded single sample (which the deployment control loop
  does -- one observation at a time).

``transformers`` is imported lazily inside :meth:`HFVLAPolicy._load_pretrained`, so
the module imports and is testable with no optional dependencies installed.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..api import ActionChunk, Observation
from ..config import PolicyConfig
from .base import (
    DEFAULT_ACTION_HEAD_PATTERNS,
    AdapterContainer,
    DenseDeltaLinear,
    _PolicyAdapterMixin,
    _default_clock,
    find_action_head,
    make_action_space,
    module_path_of,
    replace_module,
)

__all__ = ["HFVLAPolicy", "hidden_size_of", "resolve_dtype", "resolve_device"]


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def resolve_dtype(name: str) -> torch.dtype:
    """``PolicyConfig.dtype`` string -> ``torch.dtype`` (unknown -> float32)."""
    table = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    return table.get(str(name).lower(), torch.float32)


def resolve_device(name: str | torch.device | None) -> torch.device:
    """``PolicyConfig.device`` string -> ``torch.device`` (``auto`` picks CUDA if present)."""
    if isinstance(name, torch.device):
        return name
    text = str(name or "auto").lower()
    if text in {"auto", ""}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if text == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(text)


def hidden_size_of(backbone: nn.Module) -> int:
    """Best-effort ``hidden_size`` of a HF-style backbone config."""
    config = getattr(backbone, "config", None)
    candidates = (
        ("hidden_size",),
        ("text_config", "hidden_size"),
        ("llm_config", "hidden_size"),
        ("language_config", "hidden_size"),
        ("decoder", "hidden_size"),
    )
    for path in candidates:
        node: Any = config
        ok = True
        for part in path:
            node = getattr(node, part, None)
            if node is None:
                ok = False
                break
        if ok and isinstance(node, int) and node > 0:
            return int(node)
    raise ValueError(
        "cannot infer hidden_size from the backbone config; set PolicyConfig.feature_dim "
        "explicitly or pass a backbone whose config exposes hidden_size"
    )


class HFVLAPolicy(_PolicyAdapterMixin):
    """Frozen HF VLM backbone + dense-delta linear action head.

    ``backbone`` and ``processor`` are injectable so the deployment stack can be
    tested against a tiny fake ``nn.Module`` (``config.hidden_size`` plus a forward
    returning an object with ``.last_hidden_state``).  When ``backbone`` is ``None``,
    :meth:`_load_pretrained` lazily imports ``transformers`` and loads
    ``PolicyConfig.model_id``.
    """

    def __init__(
        self,
        cfg: PolicyConfig | None = None,
        *,
        backbone: nn.Module | None = None,
        processor: Any = None,
        device: str | torch.device | None = None,
        pool: str = "last",
        clock: Callable[[], int] | None = None,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg if cfg is not None else PolicyConfig(kind="hf")
        torch.manual_seed(int(seed))  # deterministic fresh head across constructions
        self.name = self.cfg.model_id or "hf"
        self._clock = clock or _default_clock
        self._version = 0
        self._certificate_id = ""
        self._default_task_index = 0
        self._closed = False
        self._warmed = False
        self._pool = str(pool)
        if self._pool not in {"last", "mean"}:
            raise ValueError(f"pool must be 'last' or 'mean', got {pool!r}")
        self.device = resolve_device(device if device is not None else self.cfg.device)
        self.dtype = resolve_dtype(self.cfg.dtype)
        self.action_dim = int(self.cfg.action_dim)
        self.chunk_size = int(self.cfg.chunk_size)
        if self.action_dim < 1 or self.chunk_size < 1:
            raise ValueError("action_dim and chunk_size must be positive")

        if backbone is None:
            backbone, processor = self._load_pretrained()
        self.backbone = backbone
        self.processor = processor
        self.backbone.eval().to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.feature_dim = (
            int(self.cfg.feature_dim) if int(self.cfg.feature_dim) > 0 else hidden_size_of(backbone)
        )
        self._vocab_size = int(getattr(getattr(backbone, "config", None), "vocab_size", 32000) or 32000)
        self._head, self._head_path, self._fresh_head = self._resolve_head()

        self._adapters = AdapterContainer({"head_out": self._head}, name="head_out")
        self._action_space = make_action_space(
            self.cfg.action_space,
            self.action_dim,
            self.cfg.action_scale,
            self.cfg.max_action_step,
            clock=self._clock,
        )

    # -- model loading (lazy optional dependency) ----------------------------------------
    def _load_pretrained(self) -> tuple[nn.Module, Any]:
        """Load ``model_id`` with ``transformers``; see ``docs/DEPLOYMENT.md``.

        Import is lazy so that this module and its tests work with no optional
        dependencies installed.
        """
        try:  # pragma: no cover - requires transformers, absent in this repo's env
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except Exception as exc:  # pragma: no cover - the expected path today
            raise ImportError(
                "HFVLAPolicy needs `transformers` to load a real checkpoint (not installed here). "
                "Either inject a backbone=nn.Module for tests/probes, or install transformers and "
                "follow docs/DEPLOYMENT.md. No real-model numbers are claimed by this module."
            ) from exc
        model_id = self.cfg.model_id or self.cfg.checkpoint
        if not model_id:
            raise ValueError("PolicyConfig.model_id (or checkpoint) must name a HuggingFace model")
        kwargs: dict[str, Any] = {"trust_remote_code": bool(self.cfg.trust_remote_code)}
        if self.cfg.attn_implementation:
            kwargs["attn_implementation"] = str(self.cfg.attn_implementation)
        if self.dtype != torch.float32:
            kwargs["torch_dtype"] = self.dtype
        model = AutoModelForVision2Seq.from_pretrained(model_id, **kwargs)
        model.eval()
        model.to(self.device)
        processor = AutoProcessor.from_pretrained(
            self.cfg.processor_id or model_id, trust_remote_code=bool(self.cfg.trust_remote_code)
        )
        return model, processor

    # -- head resolution -----------------------------------------------------------------
    def _resolve_head(self) -> tuple[DenseDeltaLinear, str, bool]:
        patterns: Sequence[str] = tuple(self.cfg.adapter_layers) or DEFAULT_ACTION_HEAD_PATTERNS
        wanted_out = self.chunk_size * self.action_dim
        try:
            path, module = find_action_head(self.backbone, patterns, prefer_last=True)
        except KeyError:
            path, module = "", None
        if (
            isinstance(module, nn.Linear)
            and int(module.in_features) == int(self.feature_dim)
            and int(module.out_features) == wanted_out
        ):
            wrapper = DenseDeltaLinear(module, name="head_out", rank_cap=int(self.cfg.lora_rank))
            replace_module(self.backbone, path, wrapper)
            return wrapper, path, False
        # No compatible natural head: attach our own frozen-hidden readout.
        head = DenseDeltaLinear(
            nn.Linear(self.feature_dim, wanted_out), name="head_out", rank_cap=int(self.cfg.lora_rank)
        )
        head.to(self.device)
        return head, "head_out", True

    # -- observation -> model inputs -----------------------------------------------------
    def _fallback_tokenise(self, text: str) -> torch.Tensor:
        """Deterministic instruction -> token ids, only for the no-processor fallback path."""
        text = str(text or self.cfg.task_instruction or "")
        span = max(2, self._vocab_size - 2)
        ids = [1 + (ord(ch) % span) for ch in text[:16]]
        if not ids:
            ids = [0]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def _prepare_inputs(self, observation: Observation) -> dict[str, torch.Tensor]:
        key = self.cfg.image_key or "wrist"
        image = observation.images.get(key)
        if image is None:
            image = observation.primary_image()
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected (H, W, 3) image, got {arr.shape}")
        instruction = observation.instruction or self.cfg.task_instruction
        if self.processor is not None:
            batch = self.processor(images=arr, text=instruction, return_tensors="pt")
            inputs: dict[str, torch.Tensor] = {}
            for name, value in dict(batch).items():
                tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
                if tensor.is_floating_point():
                    tensor = tensor.to(device=self.device, dtype=self.dtype)
                else:
                    tensor = tensor.to(self.device)
                inputs[name] = tensor
            return inputs
        pixel = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device).float()
        if arr.dtype == np.uint8:
            pixel = pixel / 255.0
        pixel = pixel.permute(2, 0, 1).unsqueeze(0).to(self.dtype)
        return {"pixel_values": pixel, "input_ids": self._fallback_tokenise(instruction)}

    # -- forward internals ---------------------------------------------------------------
    def _head_input(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        output = self.backbone(**dict(inputs))
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            if isinstance(output, (tuple, list)):
                hidden = output[0]
            else:  # pragma: no cover - defensive
                hidden = output
        if not torch.is_tensor(hidden) or hidden.ndim != 3:
            raise TypeError(
                "backbone forward must return an object with last_hidden_state (B, T, hidden) "
                f"or a tensor, got {type(output).__name__}"
            )
        if self._pool == "last":
            return hidden[:, -1]
        return hidden.mean(dim=1)

    def _head_logits(self, h: torch.Tensor) -> torch.Tensor:
        out = self._head(h)
        return torch.tanh(out) if self._fresh_head else out

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"{self.name} policy is closed")

    # -- properties ----------------------------------------------------------------------
    @property
    def action_space(self):
        return self._action_space

    @property
    def head_path(self) -> str:
        path = self._head_path or module_path_of(self.backbone, self._head) or "head_out"
        return path

    @property
    def fresh_head(self) -> bool:
        """True when the policy attached its own untrained linear head."""
        return bool(self._fresh_head)

    @property
    def warmed_up(self) -> bool:
        return self._warmed

    # -- VLAPolicy -----------------------------------------------------------------------
    def warmup(self, observation: Observation) -> None:
        self.act(observation)
        self._warmed = True

    def act(self, observation: Observation, *, task_index: int = -1) -> ActionChunk:
        self._check_open()
        start = time.perf_counter()
        with torch.no_grad():
            inputs = self._prepare_inputs(observation)
            h = self._head_input(inputs)
            actions = self._head_logits(h).view(1, self.chunk_size, self.action_dim)
        latency_ms = (time.perf_counter() - start) * 1000.0
        arr = actions[0].detach().float().cpu().numpy().astype(np.float32)
        return ActionChunk(
            actions=np.ascontiguousarray(arr),
            task_index=int(task_index),
            adapter_version=int(self._version),
            created_ns=int(self._clock()),
            policy_latency_ms=float(latency_ms),
            certificate_id=self._certificate_id,
            meta={"policy": self.name, "head_path": self._head_path, "fresh_head": self._fresh_head},
        )

    def capture_features(self, observation: Observation) -> np.ndarray:
        """``(hidden,)`` tensor that was fed to the action head (exactly)."""
        self._check_open()
        with torch.no_grad():
            h = self._head_input(self._prepare_inputs(observation))
        return h[0].detach().float().cpu().numpy().astype(np.float32)

    def close(self) -> None:
        self._closed = True
