"""Typed configuration for FABLE.

Every experiment is a single :class:`ExperimentConfig`.  Configs can be built from
YAML, from code, or from dotted CLI overrides (``--set train.lr=0.003``), which
makes every reported number reproducible from a command line.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


# --------------------------------------------------------------------------------------
# Section configs
# --------------------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """MiniVLA architecture and LoRA placement."""

    image_size: int = 96
    vision_width: int = 32
    feat_dim: int = 128
    head_hidden: int = 128
    action_dim: int = 3   # dx, dy, gripper
    chunk_size: int = 8
    n_tasks: int = 5
    lora_rank: int = 16          # maximum rank the scheduler may use
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_scope: str = "last"     # "last" (theory-exact) | "head" (two LoRA layers)
    pretrained: Optional[str] = None


@dataclass
class DataConfig:
    """Procedural manipulation stream."""

    n_tasks: int = 5
    train_per_task: int = 512
    val_per_task: int = 192
    test_episodes: int = 24
    batch_size: int = 32
    image_size: int = 96
    episode_len: int = 8
    data_seed: int = 1234


@dataclass
class TrainConfig:
    """Optimiser / run-time knobs."""

    epochs: int = 6
    lr: float = 0.02
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    grad_clip: float = 1.0
    device: str = "auto"
    dtype: str = "float32"
    log_every: int = 40
    num_threads: int = 0
    deterministic: bool = True
    # Forgetting baselines that need a regulariser rather than a gate.
    regularizer: str = "none"      # "none" | "ewc"
    ewc_lambda: float = 50.0
    ewc_batches: int = 8
    pretrain_epochs: int = 8
    pretrain_lr: float = 0.004
    pretrain_samples: int = 256    # per pretraining slot
    pretrain_dagger_rounds: int = 3
    pretrain_dagger_episodes: int = 48
    # On-policy relabelling *inside* each task: the expert is available while the task is
    # being learned, so this is legitimate task data, not replay of previous tasks.
    dagger_rounds: int = 1
    dagger_epochs: int = 3
    dagger_episodes: int = 16


@dataclass
class AnchorConfig:
    """Cheap subspace anchoring (uses stored sketch projections, never raw data)."""

    enabled: bool = True
    trigger: float = 0.55       # activate when risk utilisation exceeds this
    lam: float = 1.0            # anchor loss weight applied to the gradient
    steps: int = 4              # how many steps to keep the anchor active
    cooldown: int = 8           # minimum steps between two activations
    release: float = 0.30       # deactivate below this utilisation


@dataclass
class RankControllerConfig:
    """Task-level dual ascent over the global LoRA rank cap."""

    enabled: bool = True
    lo: float = 0.30            # utilisation below which we may grow the rank
    hi: float = 0.80            # utilisation above which we must shrink it
    window: int = 30            # steps in the averaging window
    step: int = 1
    min_rank: int = 1
    max_rank: int = 16
    cooldown: int = 20
    memory_trigger: float = 0.90  # peak-memory fraction that forces a shrink


@dataclass
class SchedulerConfig:
    """The FABLE forgetting-aware gate."""

    enabled: bool = True
    budget_frac: float = 2.0      # eps_t = budget_frac * ref_loss_t
    budget_floor: float = 1e-5
    sketch_rank: int = 0          # 0 -> exact full covariance; k -> top-k sketch
    check_every: int = 1
    rank_ladder: List[int] = field(default_factory=lambda: [16, 8, 4, 2, 1])
    allow_rank_reduction: bool = True
    gate_frequency: bool = True
    # Safe-direction projection: before asking "may I?", project the update onto the
    # orthogonal complement of the old tasks' principal subspaces, where forgetting is
    # cheap by Theorem 2.
    safe_projection: bool = True
    safe_dims: int = 8          # principal directions retained per previous task
    anchor: AnchorConfig = field(default_factory=AnchorConfig)
    rank_controller: RankControllerConfig = field(default_factory=RankControllerConfig)
    memory_guard: bool = True
    memory_budget_mb: float = 0.0   # 0 -> auto from device total * memory_frac
    memory_frac: float = 0.85
    record_trace: bool = True
    budget_adapt: bool = False      # ablation only: relax budgets on rejection (voids certificate)


@dataclass
class EvalConfig:
    episodes: int = 24
    max_steps: int = 24
    success_tol: float = 0.08
    compute_loss: bool = True


@dataclass
class ExperimentConfig:
    """Top-level experiment description."""

    name: str = "fable"
    seed: int = 0
    device: str = "auto"
    output_dir: str = "results"
    baseline: str = "fable"      # fable | naive | fixed_lora | ewc | ...
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # -- serialisation -----------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")

    def clone(self) -> "ExperimentConfig":
        return copy.deepcopy(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ExperimentConfig":
        raw = copy.deepcopy(raw or {})
        return _build(cls, raw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        """Load either a YAML config or a run's ``config.json``."""
        path = Path(path)
        if path.suffix in {".json"}:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        return cls.from_yaml(path)

    # -- overrides ---------------------------------------------------------------------
    def apply_overrides(self, overrides: List[str]) -> "ExperimentConfig":
        """Apply ``a.b.c=value`` overrides in place (values parsed as YAML)."""
        for item in overrides or []:
            if "=" not in item:
                raise ValueError(f"override must be key=value, got {item!r}")
            dotted, raw = item.split("=", 1)
            value = yaml.safe_load(raw)
            node: Any = self
            parts = dotted.split(".")
            for part in parts[:-1]:
                node = getattr(node, part)
            if not hasattr(node, parts[-1]):
                raise AttributeError(f"unknown config key: {dotted}")
            current = getattr(node, parts[-1])
            if isinstance(current, bool) and not isinstance(value, bool):
                value = str(value).lower() in {"1", "true", "yes"}
            setattr(node, parts[-1], value)
        return self

    def validate(self) -> "ExperimentConfig":
        if self.model.n_tasks != self.data.n_tasks:
            self.model.n_tasks = self.data.n_tasks
        if self.model.image_size != self.data.image_size:
            self.data.image_size = self.model.image_size
        if self.scheduler.rank_ladder is None or len(self.scheduler.rank_ladder) == 0:
            self.scheduler.rank_ladder = [self.model.lora_rank]
        self.scheduler.rank_ladder = sorted({int(r) for r in self.scheduler.rank_ladder}, reverse=True)
        self.scheduler.rank_ladder = [r for r in self.scheduler.rank_ladder if 1 <= r <= self.model.lora_rank]
        if not self.scheduler.rank_ladder:
            self.scheduler.rank_ladder = [self.model.lora_rank]
        self.scheduler.rank_controller.max_rank = min(
            self.scheduler.rank_controller.max_rank, self.model.lora_rank
        )
        if self.model.lora_scope not in {"last", "head"}:
            raise ValueError(f"lora_scope must be 'last' or 'head', got {self.model.lora_scope!r}")
        return self


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _build(cls: Any, raw: Dict[str, Any]) -> Any:
    """Recursively construct nested dataclasses from plain dicts."""
    kwargs: Dict[str, Any] = {}
    type_hints = {f.name: f.type for f in fields(cls)}
    for f in fields(cls):
        if f.name not in raw:
            continue
        value = raw[f.name]
        sub = _resolve_type(type_hints[f.name])
        if is_dataclass(sub) and isinstance(value, dict):
            kwargs[f.name] = _build(sub, value)
        else:
            kwargs[f.name] = value
    _reject_unknown(cls, raw)
    return cls(**kwargs)


def _reject_unknown(cls: Any, raw: Dict[str, Any]) -> None:
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise KeyError(f"{cls.__name__} got unknown keys: {sorted(unknown)}")


def _resolve_type(tp: Any) -> Any:
    """Resolve a dataclass field type, including string annotations and ``Optional``."""
    if is_dataclass(tp):
        return tp
    if not isinstance(tp, str):
        return tp
    text = tp.strip().strip("'\"")
    for prefix in ("Optional[", "typing.Optional[", "Union["):
        if text.startswith(prefix) and text.endswith("]"):
            text = text[len(prefix) : -1].strip().strip("'\"")
            break
    if text in _REGISTRY:
        return _REGISTRY[text]
    # ``ExperimentConfig | None`` style annotations
    for part in text.split("|"):
        part = part.strip().strip("'\"")
        if part in _REGISTRY:
            return _REGISTRY[part]
    return tp


_REGISTRY: Dict[str, Any] = {
    "ModelConfig": ModelConfig,
    "DataConfig": DataConfig,
    "TrainConfig": TrainConfig,
    "SchedulerConfig": SchedulerConfig,
    "AnchorConfig": AnchorConfig,
    "RankControllerConfig": RankControllerConfig,
    "EvalConfig": EvalConfig,
}
