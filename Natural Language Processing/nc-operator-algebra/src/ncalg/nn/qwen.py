"""Qwen integration: a pretrained LLM supplies the lexicon, the algebra composes.

Two deployable architectures are provided.

:class:`QwenOperatorClassifier`
    A Qwen backbone encodes the token sequence.  At every position its hidden
    state is projected to an element of the semantic algebra, and the phrase
    operator is the *ordered product* of those elements.  A GNS-style readout
    turns the phrase operator into features which a small head classifies.
    The backbone may be frozen (fast, memory-light, works on 0.5B models on a
    laptop) or fine-tuned with LoRA when ``peft`` is installed.

:class:`QwenOperatorPrefixLM`
    The same encoder computes a phrase operator from the prompt; the readout is
    projected to ``k`` soft prompt vectors prepended to the prompt embeddings of
    a frozen causal Qwen.  Semantics thus enters generation through an algebra
    element rather than through extra tokens.

Both classes are tokenizer-agnostic and work with any Qwen2/Qwen2.5 checkpoint
supported by ``transformers``.  They degrade gracefully: if ``transformers`` is
missing, importing :mod:`ncalg.nn.qwen` raises a helpful error only when a
Qwen class is instantiated.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ncalg.algebras.base import Algebra
from ncalg.algebras.registry import build_algebra
from ncalg.nn.compose import OrderedComposer
from ncalg.nn.operators import ProjectedOperatorMap
from ncalg.nn.readout import AlgebraReadout


def _require_transformers():
    try:
        import transformers  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "Qwen support requires the optional dependencies: "
            "pip install 'ncalg[qwen]'"
        ) from exc
    return transformers


@dataclass
class QwenOperatorConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    algebra: str = "matrix:3"
    operator_mode: str = "unitary"
    readout: str = "state"
    num_classes: int = 2
    hidden: int = 128
    dropout: float = 0.1
    freeze_backbone: bool = True
    detach_backbone: bool = True
    lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    dtype: str = "float32"
    trust_remote_code: bool = False
    max_length: int = 256
    prefix_len: int = 8
    projection_init_std: float = 0.02
    normalize_hidden: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> QwenOperatorConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown qwen config keys: {sorted(unknown)}")
        return cls(**dict(d))

    def to_dict(self) -> dict:
        return asdict(self)


def _torch_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(name, torch.float32)


def _from_pretrained_any(factory, model_name: str, cfg: QwenOperatorConfig):
    """Load with whichever dtype keyword the installed transformers version wants."""
    kwargs: dict[str, Any] = {"trust_remote_code": cfg.trust_remote_code}
    dtype = _torch_dtype(cfg.dtype)
    try:
        return factory.from_pretrained(model_name, dtype=dtype, **kwargs)
    except TypeError:
        return factory.from_pretrained(model_name, torch_dtype=dtype, **kwargs)


def load_qwen_backbone(cfg: QwenOperatorConfig, *, causal: bool = False):
    transformers = _require_transformers()
    factory = (
        transformers.AutoModelForCausalLM if causal else transformers.AutoModel
    )
    model = _from_pretrained_any(factory, cfg.model_name, cfg)
    if cfg.freeze_backbone:
        for param in model.parameters():
            param.requires_grad_(False)
    return model


def _maybe_lora(model: nn.Module, cfg: QwenOperatorConfig) -> nn.Module:
    if not cfg.lora:
        return model
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("cfg.lora=True requires peft: pip install 'ncalg[qwen]'") from exc
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.dropout,
        bias="none",
        task_type="FEATURE_EXTRACTION",
        target_modules=target_modules,
    )
    return get_peft_model(model, lora_cfg)


class QwenOperatorEncoder(nn.Module):
    """Qwen hidden states -> token operators -> ordered phrase operator -> readout."""

    def __init__(self, cfg: QwenOperatorConfig):
        super().__init__()
        self.cfg = cfg
        self.algebra: Algebra = build_algebra(cfg.algebra)
        self.backbone = load_qwen_backbone(cfg, causal=False)
        self.backbone = _maybe_lora(self.backbone, cfg)
        self.hidden_size = int(getattr(self.backbone.config, "hidden_size", 0))
        if not self.hidden_size:
            raise ValueError("could not infer hidden_size from the Qwen config")
        self.input_norm = (
            nn.LayerNorm(self.hidden_size) if cfg.normalize_hidden else nn.Identity()
        )
        self.operator_map = ProjectedOperatorMap(
            self.hidden_size, self.algebra, mode=cfg.operator_mode,
            init_std=cfg.projection_init_std,
        )
        self.composer = OrderedComposer(self.algebra)
        self.readout = AlgebraReadout(self.algebra, cfg.readout)

    def forward_from_hidden(
        self, hidden: Tensor, attention_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The algebra head applied to precomputed hidden states (cached-feature mode)."""
        if self.cfg.detach_backbone:
            hidden = hidden.detach()
        ops = self.operator_map(self.input_norm(hidden))
        element = self.composer(ops, attention_mask)
        features = self.readout(element)
        return features, element, ops

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.forward_from_hidden(outputs.last_hidden_state, attention_mask)

    @property
    def feature_dim(self) -> int:
        return self.readout.out_dim


class QwenOperatorClassifier(nn.Module):
    """Qwen + non-commutative operator composition for sequence classification."""

    def __init__(self, cfg: QwenOperatorConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = QwenOperatorEncoder(cfg)
        self.head = nn.Sequential(
            nn.LayerNorm(self.encoder.feature_dim),
            nn.Linear(self.encoder.feature_dim, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.num_classes),
        )

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, **_ignored
    ) -> Tensor:
        features, _, _ = self.encoder(input_ids, attention_mask)
        return self.head(features)

    def forward_from_hidden(
        self, hidden: Tensor, attention_mask: Tensor | None = None, **_
    ) -> Tensor:
        features, _, _ = self.encoder.forward_from_hidden(hidden, attention_mask)
        return self.head(features)

    @torch.no_grad()
    def algebra_element(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        _, element, _ = self.encoder(input_ids, attention_mask)
        return element

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @property
    def num_parameters(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total + 0 * trainable

    def parameter_report(self) -> dict:
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def save_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "qwen_config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2))
        state = {
            k: v
            for k, v in self.state_dict().items()
            if not k.startswith("encoder.backbone.")
        }
        torch.save(state, path / "head.pt")

    @classmethod
    def from_pretrained(
        cls, path: str | Path, *, map_location: str | torch.device = "cpu"
    ) -> QwenOperatorClassifier:
        path = Path(path)
        cfg = QwenOperatorConfig.from_dict(json.loads((path / "qwen_config.json").read_text()))
        model = cls(cfg)
        state = torch.load(path / "head.pt", map_location=map_location, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [m for m in missing if not m.startswith("encoder.backbone.")]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        model.to(map_location)
        return model


class QwenOperatorPrefixLM(nn.Module):
    """Semantics as a soft prefix: phrase operator -> k continuous prompt vectors.

    The causal Qwen backbone is frozen.  A prompt is encoded by the same
    operator encoder (a copy of a non-causal Qwen *or* the causal backbone with
    a linear head); its readout is projected to ``prefix_len`` embeddings that
    are prepended to the token embeddings.  Training the small projection on a
    language-modelling objective teaches the prefix to carry the algebraic
    summary of the prompt.
    """

    def __init__(self, cfg: QwenOperatorConfig):
        super().__init__()
        self.cfg = cfg
        self.algebra: Algebra = build_algebra(cfg.algebra)
        self.backbone = load_qwen_backbone(cfg, causal=True)
        self.hidden_size = int(self.backbone.config.hidden_size)
        self.input_norm = (
            nn.LayerNorm(self.hidden_size) if cfg.normalize_hidden else nn.Identity()
        )
        self.operator_map = ProjectedOperatorMap(
            self.hidden_size, self.algebra, mode=cfg.operator_mode,
            init_std=cfg.projection_init_std,
        )
        self.composer = OrderedComposer(self.algebra)
        self.readout = AlgebraReadout(self.algebra, cfg.readout)
        self.prefix = nn.Sequential(
            nn.LayerNorm(self.readout.out_dim),
            nn.Linear(self.readout.out_dim, cfg.hidden),
            nn.GELU(),
            nn.Linear(cfg.hidden, cfg.prefix_len * self.hidden_size),
        )

    def _prompt_features(self, input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
        outputs = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
        )
        hidden = outputs.hidden_states[-1]
        if self.cfg.detach_backbone:
            hidden = hidden.detach()
        ops = self.operator_map(self.input_norm(hidden))
        element = self.composer(ops, attention_mask)
        return self.readout(element)

    def _prefix_embeds(self, input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
        features = self._prompt_features(input_ids, attention_mask)
        prefix = self.prefix(features).reshape(
            input_ids.shape[0], self.cfg.prefix_len, self.hidden_size
        )
        return prefix

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
    ) -> dict:
        embed = self.backbone.get_input_embeddings()
        text_embeds = embed(input_ids)
        prefix = self._prefix_embeds(input_ids, attention_mask).to(text_embeds.dtype)
        inputs_embeds = torch.cat([prefix, text_embeds], dim=1)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        full_mask = torch.cat(
            [torch.ones_like(attention_mask[:, : self.cfg.prefix_len]), attention_mask], dim=1
        )
        out = self.backbone(inputs_embeds=inputs_embeds, attention_mask=full_mask)
        logits = out.logits
        loss = None
        if labels is not None:
            pad = torch.full(
                (labels.shape[0], self.cfg.prefix_len), -100, dtype=labels.dtype, device=labels.device
            )
            shifted_labels = torch.cat([pad, labels], dim=1)
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                shifted_labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return {"logits": logits, "loss": loss}

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        max_new_tokens: int = 32,
        **gen_kwargs: Any,
    ) -> Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        prefix = self._prefix_embeds(input_ids, attention_mask)
        text_embeds = self.backbone.get_input_embeddings()(input_ids)
        inputs_embeds = torch.cat([prefix.to(text_embeds.dtype), text_embeds], dim=1)
        full_mask = torch.cat(
            [torch.ones_like(attention_mask[:, : self.cfg.prefix_len]), attention_mask], dim=1
        )
        return self.backbone.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            max_new_tokens=max_new_tokens,
            **gen_kwargs,
        )


def build_qwen_classifier(cfg: QwenOperatorConfig) -> QwenOperatorClassifier:
    return QwenOperatorClassifier(cfg)
