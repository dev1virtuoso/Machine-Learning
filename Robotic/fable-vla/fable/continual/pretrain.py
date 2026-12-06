"""Backbone pretraining: build the frozen VLA the stream adapts.

The pretraining distribution is *not* the downstream stream: it is a generic
pick-and-place mixture over all colours, shapes, sizes and bin positions.  A backbone
trained on it has useful visual servoing skills but no task-specific policy, which is
exactly the setting the research plan asks for ("pretrained VLA, adapted on-device").
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..data.render import render_state
from ..data.sim import TabletopSim
from ..data.spec import TaskSpec, pretrain_tasks
from ..data.tasks import TaskDataset, build_task_dataset
from ..models.minivla import MiniVLA, build_model
from ..utils import RunningMeter, Timer, get_logger, save_json

__all__ = ["pretrain", "load_or_pretrain", "save_checkpoint", "load_checkpoint"]


def _tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)


def collect_dagger(
    model: MiniVLA,
    spec: TaskSpec,
    n_episodes: int,
    device: torch.device,
    image_size: int = 96,
    horizon: int = 8,
    seed: int = 0,
) -> TaskDataset:
    """Roll out the current policy and relabel every visited state with the expert.

    Behaviour cloning alone suffers from compounding covariate shift: once the
    policy drifts a few pixels off the expert's trajectory it never recovers.  A few
    DAgger rounds turn the pretrained backbone into a *closed-loop* competent policy,
    which is the "already deployed VLA" the continual stream starts from.
    """
    sim = TabletopSim(spec)
    state = sim.reset(n_episodes, np.random.default_rng(seed))
    images, actions = [], []
    model.eval()
    for _ in range(sim.max_steps):
        images.append(render_state(state, spec, size=image_size))
        actions.append(sim.expert_chunk(state, horizon).transpose(1, 0, 2))
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(images[-1])).to(device)
            slots = torch.full((x.shape[0],), spec.slot, dtype=torch.long, device=device)
            pred, _ = model(x, slots)
        state = sim.step(state, pred[:, 0].float().cpu().numpy())
    imgs = np.concatenate(images, 0)
    acts = np.concatenate(actions, 0).astype(np.float32)
    slots = np.full(len(imgs), spec.slot, dtype=np.int64)
    return TaskDataset(spec, imgs, slots, acts)


def pretrain(
    cfg: ExperimentConfig,
    device: torch.device,
    logger=None,
    specs: Optional[List[TaskSpec]] = None,
) -> MiniVLA:
    """Train the full MiniVLA on the generic pretraining mixture, then freeze it.

    Two phases: (1) behaviour cloning on the scripted demonstrations, (2) DAgger --
    roll the current policy out, relabel visited states with the expert, retrain.
    """
    logger = logger or get_logger("fable.pretrain")
    specs = specs or pretrain_tasks(cfg.data.n_tasks)
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model, vocab_size=cfg.data.n_tasks + 4, seed=cfg.seed).to(device)

    datasets = [
        build_task_dataset(
            spec,
            cfg.train.pretrain_samples,
            image_size=cfg.data.image_size,
            horizon=cfg.model.chunk_size,
            seed=cfg.seed + 17 * i,
        )
        for i, spec in enumerate(specs)
    ]

    for p in model.parameters():
        p.requires_grad_(True)
    model.adapters["head_out"].delta.requires_grad_(False)
    model.adapters["head_out"].delta.data.zero_()

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.Adam(params, lr=cfg.train.pretrain_lr)
    rng = np.random.default_rng(cfg.seed)
    bs = int(cfg.data.batch_size)
    with Timer() as timer:
        for epoch in range(int(cfg.train.pretrain_epochs)):
            meter = RunningMeter()
            for dataset in datasets:
                for images, actions, slots in dataset.batches(bs, shuffle=True, rng=rng):
                    x = _tensor(images, device)
                    y = _tensor(actions, device)
                    s = _tensor(slots, device)
                    pred, _ = model(x, s)
                    loss = F.mse_loss(pred, y)
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optim.step()
                    meter.update(float(loss.detach()), n=len(images))
            logger.info("pretrain epoch %d/%d  loss=%.5f", epoch + 1, cfg.train.pretrain_epochs, meter.mean)

    # -- phase 2: DAgger -----------------------------------------------------------------
    augment: Dict[str, TaskDataset] = {}
    for rnd in range(int(cfg.train.pretrain_dagger_rounds)):
        for spec in specs:
            dumped = collect_dagger(
                model,
                spec,
                cfg.train.pretrain_dagger_episodes,
                device,
                image_size=cfg.data.image_size,
                horizon=cfg.model.chunk_size,
                seed=cfg.seed + 7919 * rnd + spec.slot,
            )
            augment[spec.name] = dumped
        combined = {
            spec.name: TaskDataset(
                spec,
                np.concatenate([datasets[i].images, augment[spec.name].images], 0),
                np.concatenate([datasets[i].slots, augment[spec.name].slots], 0),
                np.concatenate([datasets[i].actions, augment[spec.name].actions], 0),
            )
            for i, spec in enumerate(specs)
        }
        for epoch in range(max(2, int(cfg.train.pretrain_epochs) // 3)):
            meter = RunningMeter()
            for dataset in combined.values():
                for images, actions, slots in dataset.batches(bs, shuffle=True, rng=rng):
                    x = _tensor(images, device)
                    y = _tensor(actions, device)
                    s_ = _tensor(slots, device)
                    pred, _ = model(x, s_)
                    loss = F.mse_loss(pred, y)
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optim.step()
                    meter.update(float(loss.detach()), n=len(images))
        logger.info("dagger round %d/%d  loss=%.5f", rnd + 1, cfg.train.pretrain_dagger_rounds, meter.mean)

    # Freeze everything; the stream may only move the adapter, which starts at zero.
    for p in model.parameters():
        p.requires_grad_(False)
    model.adapters["head_out"].delta.data.zero_()
    model.eval()
    logger.info("pretraining done in %.1fs", timer.elapsed)
    return model


def save_checkpoint(model: MiniVLA, cfg: ExperimentConfig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_cfg": cfg.model.__dict__,
            "vocab_size": cfg.data.n_tasks + 4,
        },
        path,
    )
    return path


def load_checkpoint(path: str | Path, cfg: ExperimentConfig, device: torch.device) -> MiniVLA:
    from ..config import ModelConfig

    blob = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg = cfg.model if not blob.get("model_cfg") else ModelConfig(**blob["model_cfg"])
    model = build_model(model_cfg, vocab_size=int(blob.get("vocab_size", cfg.data.n_tasks + 4)), seed=cfg.seed)
    model.load_state_dict(blob["state_dict"], strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.adapters.parameters():
        p.requires_grad_(True)
    model.to(device)
    return model


def load_or_pretrain(
    cfg: ExperimentConfig,
    device: torch.device,
    checkpoint: Optional[str] = None,
    logger=None,
) -> MiniVLA:
    logger = logger or get_logger("fable.pretrain")
    path = Path(checkpoint) if checkpoint else Path(cfg.output_dir) / "checkpoints" / "pretrained.pt"
    if path.exists():
        logger.info("loading pretrained backbone from %s", path)
        return load_checkpoint(path, cfg, device)
    logger.info("no checkpoint at %s -- pretraining a MiniVLA backbone", path)
    model = pretrain(cfg, device, logger=logger)
    save_checkpoint(model, cfg, path)
    save_json(
        {"path": str(path), "model_cfg": cfg.model.__dict__, "pretrain_epochs": cfg.train.pretrain_epochs},
        path.with_suffix(".json"),
    )
    return model
