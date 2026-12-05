"""Training with the Dimensional Equivariance Loss (report Algorithm 1).

A single trainer covers every variant used in the experiments:

===============  ==========================================================
variant          what it is
===============  ==========================================================
``task_only``    encoder + onset head, ``beta = 0``: the frozen baseline, i.e.
                 a model trained to detect contact (which is what the probed
                 VLA/world models of [1] can do) but not to represent force
                 magnitude.
``pdl_full``     encoder + onset head + ``beta * L_DEL``.
``pdl_posthoc``  encoder frozen, only ``{u_i}`` trained with ``L_DEL``
                 (post-hoc alignment of a frozen representation).
``oracle``       onset + direct regression on ``ln F``: the information
                 ceiling, and the only variant that needs absolute force
                 labels (PDL needs ratios only).
``force_inject`` force appended to the input (modality injection, report
                 Section 6.3): needs a force sensor at inference time.
===============  ==========================================================
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pdl_openarm.config import ModelConfig, RunConfig
from pdl_openarm.data.dataset import PairDataset, ProbeDataset, encode_dataset, frames_to_tensor
from pdl_openarm.models.encoders import ForceInjectedEncoder, ImageEncoder, build_encoder, count_parameters
from pdl_openarm.models.heads import ForceHead, OnsetHead
from pdl_openarm.pdl.directions import DimensionalDecomposition
from pdl_openarm.pdl.loss import del_loss, orthonormality_loss, pdl_objective

VARIANTS = ("task_only", "pdl_full", "pdl_posthoc", "oracle", "force_inject")


@dataclass
class Split:
    train: list[int]
    val: list[int]
    test: list[int]

    def to_dict(self) -> dict:
        return {"train": self.train, "val": self.val, "test": self.test}


def template_split(n_templates: int, n_train: int = 18, n_val: int = 3) -> Split:
    """Disjoint template splits: a template is seen by *one* split only."""
    if n_train + n_val >= n_templates:
        raise ValueError(
            f"need n_train + n_val < n_templates (got {n_train} + {n_val} >= {n_templates})"
        )
    idx = list(range(n_templates))
    return Split(train=idx[:n_train], val=idx[n_train:n_train + n_val], test=idx[n_train + n_val:])


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _model_cfg_for(variant: str, cfg: RunConfig) -> ModelConfig:
    force_input = variant == "force_inject"
    if force_input == cfg.model.force_input:
        return cfg.model
    return ModelConfig(**{**cfg.model.__dict__, "force_input": force_input})


def _encode(encoder, images, forces=None):
    if isinstance(encoder, ForceInjectedEncoder):
        return encoder(images, forces)
    return encoder(images)


@torch.no_grad()
def probe_r2(encoder, dataset: ProbeDataset, device: torch.device, direction=None) -> float:
    """Validation decodability of ``ln F``.

    Without ``direction`` this is a ridge probe on the whole latent (the metric
    of a task-only encoder).  With ``direction`` it is the R^2 of the scalar
    projection ``u^T z`` -- the quantity PDL actually optimises, and the only
    one that can change when the encoder is frozen (post-hoc alignment).
    """
    from pdl_openarm.eval.probe import RidgeProbe, group_kfold_splits, r2_score, select_alpha

    data = encode_dataset(encoder, dataset, device, batch_size=64)
    mask = data["force"] > 1.0
    if mask.sum() < 8:
        return float("nan")
    s = np.log(data["force"][mask])
    z = data["z"][mask]
    groups = data["episode"][mask]
    if direction is not None:
        z = (z @ np.asarray(direction)).reshape(-1, 1)
    alpha = select_alpha(z, s, groups, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0), n_folds=3)
    scores = []
    for train, test in group_kfold_splits(groups, n_folds=3):
        probe = RidgeProbe(alpha=alpha).fit(z[train], s[train])
        scores.append(r2_score(s[test], probe.predict(z[test])))
    return float(np.mean(scores))


def _init_directions(u: DimensionalDecomposition, encoder, cfg: RunConfig, root: str,
                     split: Split, device) -> str:
    kind = cfg.pdl.init_kind
    if kind == "random" or cfg.pdl.n_dimensions != 1:
        return "random"
    ds = ProbeDataset(root, split.train, n_frames=cfg.model.n_frames, phase="hold")
    data = encode_dataset(encoder, ds, device, batch_size=64)
    mask = data["force"] > 1.0
    s = np.log(data["force"][mask])
    z = data["z"][mask]
    if kind == "probe":
        from pdl_openarm.eval.probe import ridge_fit
        w = ridge_fit(z, s, alpha=1.0)
        u.initialize_from_probe(w)
        return "probe"
    # PCA over within-episode differences: approximate Tier-1 pairs
    deltas = []
    ep = data["episode"]
    for e in np.unique(ep):
        rows = z[ep == e]
        if len(rows) > 1:
            deltas.append(rows[-1] - rows[0])
    if deltas:
        u.initialize_from_differences(np.stack(deltas))
        return "pca"
    return "random"


def _live_state(encoder, head, u, model_cfg, variant: str, epoch: int, entry: dict) -> dict:
    """CPU clones of everything a live consumer needs (see ``on_epoch``)."""
    with torch.no_grad():
        return {
            "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
            "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            "directions": u.u.detach().cpu().clone(),
            "model_cfg": dict(model_cfg.__dict__),
            "variant": variant,
            "epoch": int(epoch),
            "entry": dict(entry or {}),
        }


def train_variant(
    cfg: RunConfig,
    root: str,
    variant: str,
    out_dir: str | Path = "artifacts/runs",
    device: str = "auto",
    init_from: str | None = None,
    tag: str | None = None,
    verbose: bool = True,
    on_epoch: Callable[[dict, dict], None] | None = None,
    max_steps_per_epoch: int | None = None,
) -> dict:
    """Train one variant and return its metrics + checkpoint path.

    ``on_epoch`` (used by ``pdl-openarm demo``) is called with
    ``(entry, live)`` after every epoch, plus once *before* training with
    ``entry["epoch"] == -1``, so a live consumer can show the untrained
    baseline and then watch it improve.  ``live`` holds CPU clones of the
    weights plus the raw direction tensor -- plain data, safe to cross threads.
    ``max_steps_per_epoch`` caps the batches per epoch (a demo-sized training
    run that uses the identical objective, just fewer steps).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    dev = resolve_device(device)
    model_cfg = _model_cfg_for(variant, cfg)
    frozen = variant == "pdl_posthoc"
    beta = cfg.pdl.beta if variant in ("pdl_full", "pdl_posthoc") else 0.0
    aux_regression = variant == "oracle"
    kind = "rank" if cfg.pdl.loss_kind == "rank" else "exact"

    from pdl_openarm.data.schema import EpisodeStore

    store = EpisodeStore.open(root)
    split = template_split(len(store), cfg.eval.n_train_templates, cfg.eval.n_val_templates)
    ds_train = PairDataset(
        root, split.train, n_frames=model_cfg.n_frames,
        null_pair_fraction=cfg.pdl.null_pair_fraction, seed=cfg.train.seed,
    )
    ds_val = ProbeDataset(root, split.val, n_frames=model_cfg.n_frames)
    loader = DataLoader(ds_train, batch_size=cfg.train.batch_size, shuffle=True,
                        num_workers=0, drop_last=True)

    encoder = build_encoder(model_cfg).to(dev)
    init_metrics: dict = {}
    if init_from is not None:
        ckpt = torch.load(init_from, map_location="cpu")
        encoder.load_state_dict(ckpt["encoder"])
        init_metrics = ckpt.get("metrics", {})
    head = OnsetHead(model_cfg.latent_dim).to(dev)
    force_head = ForceHead(model_cfg.latent_dim).to(dev) if aux_regression else None
    u = DimensionalDecomposition(model_cfg.latent_dim, cfg.pdl.n_dimensions).to(dev)

    if frozen:
        for p in encoder.parameters():
            p.requires_grad_(False)
        encoder.eval()
    init_kind = _init_directions(u, encoder, cfg, root, split, dev) if beta > 0 else "random"
    if on_epoch is not None:
        on_epoch(
            {"epoch": -1, "steps": 0, "loss": float("nan"), "task": float("nan"),
             "del": float("nan"), "reg": float("nan"), "aux": float("nan"),
             "null": float("nan"), "val_r2": float("nan"), "elapsed_s": 0.0},
            _live_state(encoder, head, u, model_cfg, variant, -1, {}),
        )

    params = []
    if not frozen:
        params.append({"params": [p for p in encoder.parameters() if p.requires_grad],
                       "lr": cfg.train.lr_encoder})
        params.append({"params": list(head.parameters()), "lr": cfg.train.lr_encoder})
        if force_head is not None:
            params.append({"params": list(force_head.parameters()), "lr": cfg.train.lr_encoder})
    if beta > 0:
        params.append({"params": [u.u], "lr": cfg.train.lr_direction})
    if not params:
        raise RuntimeError("nothing to train for this variant")
    opt = torch.optim.AdamW(params, weight_decay=cfg.train.weight_decay)

    run_name = tag or variant
    run_dir = Path(out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(cfg.to_json(), encoding="utf-8")
    log_path = run_dir / "train_log.jsonl"
    log_fh = open(log_path, "w", encoding="utf-8")

    history: list[dict] = []
    best = {"val_r2": -np.inf, "epoch": -1, "state": None}
    steps = 0
    t0 = time.time()
    for epoch in range(cfg.train.epochs):
        encoder.train(not frozen)
        head.train(not frozen)
        meters = {"loss": 0.0, "task": 0.0, "del": 0.0, "reg": 0.0, "aux": 0.0, "n": 0}
        epoch_steps = 0
        for batch in loader:
            if max_steps_per_epoch is not None and epoch_steps >= max_steps_per_epoch:
                break
            epoch_steps += 1
            images_a = frames_to_tensor(batch["image_a"].numpy()).to(dev)
            images_b = frames_to_tensor(batch["image_b"].numpy()).to(dev)
            forces_a = batch["force_a"].to(dev)
            forces_b = batch["force_b"].to(dev)
            log_alpha = batch["log_alpha"].to(dev)

            z_a = _encode(encoder, images_a, forces_a)
            z_b = _encode(encoder, images_b, forces_b)

            task = torch.zeros((), device=dev)
            if not frozen:
                images_n = frames_to_tensor(batch["image_n"].numpy()).to(dev)
                z_n = _encode(encoder, images_n, forces_a * 0.0)
                logits = torch.cat([head(z_a), head(z_b), head(z_n)])
                labels = torch.cat([batch["onset_a"], batch["onset_b"], batch["onset_n"]]).to(dev)
                task = F.binary_cross_entropy_with_logits(logits, labels)

            del_term = None
            del_null = None
            if beta > 0:
                unit = u.unit_vector(0)
                is_null = batch["is_null"].to(dev)
                real = ~is_null
                if real.any():
                    del_term = del_loss(
                        (z_b - z_a)[real], unit, log_alpha[real], lam=cfg.pdl.lam, kind=kind,
                        margin=cfg.pdl.rank_margin,
                    )
                if is_null.any():
                    # equal-force pairs: only the projection has to vanish, the
                    # orthogonal (semantic) content is free to differ
                    del_null = ((z_b - z_a)[is_null] @ unit).pow(2).mean()
            reg = orthonormality_loss(u.u) if beta > 0 else None
            aux = torch.zeros((), device=dev)
            if aux_regression:
                mask = torch.cat([forces_a, forces_b]) > 1.0
                pred = torch.cat([force_head(z_a), force_head(z_b)])
                target = torch.log(torch.cat([forces_a, forces_b]).clamp_min(1.0))
                if mask.any():
                    aux = F.mse_loss(pred[mask], target[mask])
            loss = pdl_objective(task, del_term, reg, beta=beta, gamma=cfg.pdl.gamma)
            if del_null is not None:
                loss = loss + beta * cfg.pdl.beta_null * del_null
            if aux_regression:
                loss = loss + 0.5 * aux

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in params[0]["params"]] if params else [], cfg.train.grad_clip
            )
            opt.step()
            steps += 1
            if beta > 0 and cfg.pdl.reorthonormalize_every and steps % cfg.pdl.reorthonormalize_every == 0:
                u.reorthonormalize()

            meters["loss"] += float(loss.detach())
            meters["task"] += float(task.detach())
            meters["del"] += float(del_term.detach()) if del_term is not None else 0.0
            meters["reg"] += float(reg.detach()) if reg is not None else 0.0
            meters["aux"] += float(aux.detach())
            meters["null"] = meters.get("null", 0.0) + (
                float(del_null.detach()) if del_null is not None else 0.0
            )
            meters["n"] += 1
        n = max(meters["n"], 1)
        entry = {
            "epoch": epoch,
            "steps": steps,
            "loss": meters["loss"] / n,
            "task": meters["task"] / n,
            "del": meters["del"] / n,
            "reg": meters["reg"] / n,
            "aux": meters["aux"] / n,
            "null": meters.get("null", 0.0) / n,
            "elapsed_s": time.time() - t0,
        }
        direction = u.numpy_directions()[0] if beta > 0 else None
        val_r2 = probe_r2(encoder, ds_val, dev, direction=direction)
        entry["val_r2"] = val_r2
        history.append(entry)
        log_fh.write(json.dumps(entry) + "\n")
        log_fh.flush()
        if verbose:
            print(
                f"[{run_name}] epoch {epoch:02d} loss {entry['loss']:.4f} "
                f"task {entry['task']:.4f} del {entry['del']:.4f} valR2 {val_r2:.3f}",
                flush=True,
            )
        if on_epoch is not None:
            on_epoch(entry, _live_state(encoder, head, u, model_cfg, variant, epoch, entry))
        score = val_r2 if np.isfinite(val_r2) else -np.inf
        if score > best["val_r2"]:
            best = {
                "val_r2": score,
                "epoch": epoch,
                "state": {
                    "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                    "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                    "directions": u.u.detach().cpu().clone(),
                },
            }
    log_fh.close()

    checkpoint = {
        "encoder": best["state"]["encoder"] if best["state"] else encoder.state_dict(),
        "head": best["state"]["head"] if best["state"] else head.state_dict(),
        "directions": (best["state"]["directions"] if best["state"] else u.u.detach().cpu()),
        "variant": variant,
        "model_cfg": model_cfg.__dict__,
        "pdl_cfg": cfg.pdl.__dict__,
        "train_cfg": cfg.train.__dict__,
        "split": split.to_dict(),
        "epoch": best["epoch"],
        "metrics": {
            "best_val_r2": best["val_r2"],
            "history": history,
            "n_parameters": count_parameters(encoder),
            "init_kind": init_kind,
            "train_seconds": time.time() - t0,
        },
    }
    ckpt_path = run_dir / "checkpoint.pt"
    torch.save(checkpoint, ckpt_path)
    metrics = dict(checkpoint["metrics"])
    metrics.update({"variant": variant, "checkpoint": str(ckpt_path), "run_dir": str(run_dir)})
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if verbose:
        print(f"[{run_name}] best val R2 {best['val_r2']:.3f} at epoch {best['epoch']}; "
              f"saved {ckpt_path}", flush=True)
    return metrics


def load_checkpoint(path: str | Path, device: torch.device = torch.device("cpu")):
    """Rebuild the encoder, head and directions of a saved variant."""
    ckpt = torch.load(Path(path), map_location="cpu")
    model_cfg = ModelConfig(**ckpt["model_cfg"])
    encoder = build_encoder(model_cfg)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.to(device).eval()
    head = OnsetHead(model_cfg.latent_dim)
    head.load_state_dict(ckpt["head"])
    head.to(device).eval()
    u = DimensionalDecomposition(model_cfg.latent_dim, len(ckpt["directions"]))
    u.u.data.copy_(ckpt["directions"])
    u.to(device)
    return encoder, head, u, ckpt
