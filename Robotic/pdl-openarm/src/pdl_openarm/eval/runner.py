"""Evaluate a trained variant end to end.

Combines the Dimensional Probing Benchmark (Algorithm 2), the zero-shot
extrapolation protocol (Algorithm 3), a contact-onset comparison, a
*proprioceptive information ceiling* (how much force the robot's own joint state
contains) and the deployment drift monitor of report Section 7.4.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pdl_openarm.config import RunConfig
from pdl_openarm.data.dataset import FrameDataset, ProbeDataset, encode_dataset, frames_to_tensor
from pdl_openarm.data.schema import EpisodeStore
from pdl_openarm.sim.env import PHASE_ID
from pdl_openarm.eval.benchmark import context_calibrated_probe, dimensional_probing_benchmark
from pdl_openarm.eval.extrapolate import zero_shot_extrapolation
from pdl_openarm.eval.probe import RidgeProbe, group_kfold_splits, r2_score
from pdl_openarm.models.encoders import ForceInjectedEncoder
from pdl_openarm.pdl.train import load_checkpoint, resolve_device, template_split


@torch.no_grad()
def encode_with_force(encoder, dataset, device, batch_size: int = 64, force_value: float | None = None):
    """Encode a dataset, feeding the force channel when the encoder expects it."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    zs, meta = [], []
    encoder.eval()
    for batch in loader:
        images = frames_to_tensor(batch["image"].numpy()).to(device)
        if isinstance(encoder, ForceInjectedEncoder):
            force = batch["force"].to(device) if force_value is None else torch.full(
                (len(batch["force"]),), float(force_value), device=device
            )
            z = encoder(images, force)
        else:
            z = encoder(images)
        zs.append(z.cpu().numpy().astype(np.float32))
        meta.append({k: batch[k].numpy() for k in ("force", "phase", "episode", "template")})
    out = {"z": np.concatenate(zs)}
    for key in meta[0]:
        out[key] = np.concatenate([m[key] for m in meta])
    return out


def onset_accuracy(encoder, head, dataset, device) -> dict:
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    correct, total = 0, 0
    tp = fp = fn = 0
    encoder.eval()
    head.eval()
    with torch.no_grad():
        for batch in loader:
            images = frames_to_tensor(batch["image"].numpy()).to(device)
            force = batch["force"].to(device)
            z = encoder(images, force) if isinstance(encoder, ForceInjectedEncoder) else encoder(images)
            pred = (torch.sigmoid(head(z)) > 0.5).cpu().numpy()
            truth = (batch["force"].numpy() > 0.5).astype(float)
            correct += int((pred == truth).sum())
            total += len(truth)
            tp += int(((pred == 1) & (truth == 1)).sum())
            fp += int(((pred == 1) & (truth == 0)).sum())
            fn += int(((pred == 0) & (truth == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "accuracy": correct / max(total, 1),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "n": total,
    }


def proprioceptive_ceiling(root: str, templates: list[int], in_range_max: float) -> dict:
    """R^2 of a linear probe on the arm's own joint state (information reference)."""
    store = EpisodeStore.open(root)
    feats, forces, groups = [], [], []
    gid = 0
    for t in templates:
        arrays = store.template(t)
        idx = arrays["frame_log_idx"]
        q = arrays["qpos"][np.arange(idx.shape[0])[:, None], idx]          # (K, F, 7)
        qv = arrays["qvel"][np.arange(idx.shape[0])[:, None], idx]
        force = arrays["force_n"][np.arange(idx.shape[0])[:, None], idx]
        phase = arrays["frame_phase"]
        keep = (phase == PHASE_ID["hold"]) & (force > 1.0) & (force <= in_range_max)
        for k, f in zip(*np.where(keep)):
            feats.append(np.concatenate([q[k, f], qv[k, f]]))
            forces.append(force[k, f])
            groups.append(gid)
        gid += 1
    feats = np.asarray(feats, dtype=np.float64)
    s = np.log(np.asarray(forces, dtype=np.float64))
    groups = np.asarray(groups)
    scores = []
    for train, test in group_kfold_splits(groups):
        probe = RidgeProbe(alpha=1.0).fit(feats[train], s[train])
        scores.append(r2_score(s[test], probe.predict(feats[test])))
    return {"r2": float(np.mean(scores)), "n": int(len(s))}


def evaluate_checkpoint(
    checkpoint: str | Path,
    root: str,
    cfg: RunConfig,
    device: str = "auto",
    split: str = "test",
) -> dict:
    dev = resolve_device(device)
    encoder, head, u, ckpt = load_checkpoint(checkpoint, device=dev)
    store = EpisodeStore.open(root)
    templates = template_split(len(store), cfg.eval.n_train_templates, cfg.eval.n_val_templates)
    test_templates = getattr(templates, split)

    probe_ds = ProbeDataset(root, test_templates, n_frames=ckpt["model_cfg"]["n_frames"], phase="hold")
    data = encode_with_force(encoder, probe_ds, dev)
    s = np.log(np.maximum(data["force"], 1e-3))
    # group id must identify an *episode*: template and episode index together
    groups = data["template"].astype(np.int64) * 1000 + data["episode"].astype(np.int64)
    direction = u.numpy_directions()[0]

    benchmark = dimensional_probing_benchmark(
        data["z"], s, groups, u=direction,
        n_permutations=cfg.eval.n_permutations,
        n_bootstrap=cfg.eval.n_bootstrap,
        alphas=cfg.eval.ridge_alphas,
        seed=cfg.eval.seed,
    )
    calibrated = context_calibrated_probe(
        data["z"], s, groups, u=direction, contexts=data["template"],
        alphas=cfg.eval.ridge_alphas,
    )
    extrapolation = zero_shot_extrapolation(
        data["z"], s, groups, u=direction,
        in_range_max=cfg.eval.in_range_max, alphas=cfg.eval.ridge_alphas,
    )

    all_ds = FrameDataset(root, test_templates, n_frames=ckpt["model_cfg"]["n_frames"])
    onset = onset_accuracy(encoder, head, all_ds, dev)

    # deployment monitor (report Section 7.4): the projection is the estimate
    contact = data["force"] > 1.0
    proj = data["z"] @ direction
    corr = float(np.corrcoef(proj[contact], s[contact])[0, 1]) if contact.sum() > 2 else float("nan")
    in_range = data["force"] <= cfg.eval.in_range_max
    calibration = proj[contact & in_range]
    monitor = {
        "corr_projection_logforce": corr,
        "calibration_lo": float(np.quantile(calibration, 0.01)) if len(calibration) else float("nan"),
        "calibration_hi": float(np.quantile(calibration, 0.99)) if len(calibration) else float("nan"),
    }
    if len(calibration):
        outside = proj[contact & ~in_range]
        monitor["fraction_out_of_calibration"] = float(
            np.mean((outside < monitor["calibration_lo"]) | (outside > monitor["calibration_hi"]))
        ) if len(outside) else float("nan")

    ceiling = proprioceptive_ceiling(root, test_templates, cfg.eval.in_range_max)

    # scatter of the dimension coordinate against log force (report figure)
    keep = contact & (data["force"] <= cfg.eval.in_range_max * 1.6)
    sample = np.linspace(0, max(keep.sum() - 1, 0), min(600, int(keep.sum()))).round().astype(int)
    scatter = {
        "projection": np.round(proj[keep][sample], 4).tolist(),
        "log_force": np.round(s[keep][sample], 4).tolist(),
    }

    return {
        "variant": ckpt["variant"],
        "checkpoint": str(checkpoint),
        "epoch": ckpt["epoch"],
        "n_parameters": ckpt["metrics"].get("n_parameters", 0),
        "train_seconds": ckpt["metrics"].get("train_seconds", 0.0),
        "best_val_r2": ckpt["metrics"].get("best_val_r2", float("nan")),
        "probe": benchmark,
        "probe_calibrated": calibrated,
        "extrapolation": extrapolation,
        "onset": onset,
        "monitor": monitor,
        "scatter": scatter,
        "proprio_ceiling": ceiling,
        "split": {"test_templates": test_templates},
    }


def evaluate_many(checkpoints: list[str], root: str, cfg: RunConfig, out_dir: str,
                  device: str = "auto") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for ckpt in checkpoints:
        name = Path(ckpt).parent.name
        print(f"[eval] {name}", flush=True)
        try:
            res = evaluate_checkpoint(ckpt, root, cfg, device=device)
        except Exception as exc:  # keep the sweep going if one variant fails
            print(f"[eval] {name} FAILED: {exc}", flush=True)
            results[name] = {"error": str(exc)}
            continue
        results[name] = res
        (out / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
