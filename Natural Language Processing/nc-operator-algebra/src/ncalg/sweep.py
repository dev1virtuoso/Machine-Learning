"""Experiment sweeps and aggregation.

A sweep spec (YAML) looks like::

    suite: perm_s3
    task: {kind: permutation, train_lengths: [2,3,4,5], ood_lengths: [8,12,16], ...}
    train_sizes_per_class: [8, 16, 32, 64, 256]
    seeds: [0, 1, 2]
    train: {epochs: 60, batch_size: 64, lr: 0.003}
    variants:
      - {name: bag, model: {kind: bag, hidden: 64}}
      - {name: sum, model: {kind: operator, algebra: "matrix:4", compose: sum}}
      - {name: nc,  model: {kind: operator, algebra: "matrix:4", compose: ordered}}

The sweep writes one directory per run plus ``summary.json`` / ``summary.md``.
Mean and standard deviation over seeds are reported for every variant x size.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from ncalg.data.order import OrderTaskConfig, build_order_task
from ncalg.train import train_and_evaluate


def _mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def aggregate(results: list[dict]) -> list[dict]:
    """Group per-seed metrics into mean/std rows."""
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in results:
        groups.setdefault((r["variant"], int(r["n_train_per_class"])), []).append(r)
    rows = []
    for (variant, size), runs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        iid_mean, iid_std = _mean_std([r["iid_accuracy"] for r in runs])
        ood_mean, ood_std = _mean_std([r["ood_accuracy"] for r in runs])
        rows.append(
            {
                "variant": variant,
                "n_train_per_class": size,
                "n_train": runs[0]["n_train"],
                "params": runs[0]["params"],
                "algebra": runs[0]["algebra"],
                "iid_accuracy_mean": iid_mean,
                "iid_accuracy_std": iid_std,
                "ood_accuracy_mean": ood_mean,
                "ood_accuracy_std": ood_std,
                "seeds": [r["seed"] for r in runs],
            }
        )
    return rows


def write_summary(
    suite: str,
    results: list[dict],
    out_root: Path,
    ceiling: dict,
    extra: dict | None = None,
) -> dict:
    rows = aggregate(results)
    summary = {
        "suite": suite,
        "commutative_ceiling": {str(k): v for k, v in ceiling.items()},
        "rows": rows,
        "raw": results,
        "extra": extra or {},
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))

    # markdown table
    lines = [
        f"# Sweep: {suite}",
        "",
        "Commutative ceiling (best accuracy of any multiset-only predictor):",
        "",
        "| length | ceiling |",
        "| ---: | ---: |",
    ]
    for length, value in sorted(ceiling.items(), key=lambda kv: float(kv[0])):
        lines.append(f"| {length} | {float(value) * 100:.1f}% |")
    lines += [
        "",
        "| variant | train/class | params | IID acc | OOD acc |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['n_train_per_class']} | {row['params']:,} | "
            f"{row['iid_accuracy_mean'] * 100:.1f} ± {row['iid_accuracy_std'] * 100:.1f} | "
            f"{row['ood_accuracy_mean'] * 100:.1f} ± {row['ood_accuracy_std'] * 100:.1f} |"
        )
    (out_root / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def run_sweep(spec: dict, out_root: str | Path, *, verbose: bool = False) -> dict:
    out_root = Path(out_root)
    suite = spec.get("suite", "sweep")
    task_base = dict(spec["task"])
    task_base.setdefault("seed", 0)
    sizes = list(spec["train_sizes_per_class"])
    seeds = list(spec.get("seeds", [0]))
    variants = list(spec["variants"])
    train_cfg = dict(spec.get("train", {}))

    # compute the exact commutative ceiling once (it is independent of seed/size)
    probe_task = dict(task_base)
    probe_task.update({"n_train_per_class": 2, "n_iid": 1, "n_ood": 1, "include_ceiling": True, "seed": 0})
    ceiling = build_order_task(OrderTaskConfig.from_dict(probe_task)).get("ceiling", {})

    results: list[dict] = []
    for variant in variants:
        name = variant["name"]
        for size in sizes:
            for seed in seeds:
                exp = {
                    "suite": suite,
                    "variant": name,
                    "task": {
                        **task_base,
                        "n_train_per_class": int(size),
                        "seed": int(seed),
                        "include_ceiling": False,
                    },
                    "model": dict(variant["model"]),
                    "train": train_cfg,
                    "seed": int(seed),
                }
                run_dir = out_root / f"{name}__n{size}__s{seed}"
                metrics = train_and_evaluate(exp, run_dir, verbose=verbose)
                metrics["commutative_ceiling"] = ceiling
                results.append(metrics)
                out_root.mkdir(parents=True, exist_ok=True)
                (out_root / "results.jsonl").open("a").write(json.dumps(metrics) + "\n")
                print(
                    f"[{suite}] {name:12s} n/class={size:5d} seed={seed} "
                    f"iid={metrics['iid_accuracy']:.3f} ood={metrics['ood_accuracy']:.3f} "
                    f"params={metrics['params']} ({metrics['train_time_s']:.1f}s)"
                )
    return write_summary(suite, results, out_root, ceiling)
