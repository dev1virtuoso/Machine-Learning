"""Benchmark runner: exact topological engine vs trained neural baselines.

The benchmark answers three empirical questions:

1. **Length extrapolation** — how does answer accuracy depend on the number of
   irrelevant statements (distractors) around a fixed, short binding chain?
   The exact engine should be flat; a trained sequence model should decay.
2. **Noise robustness** — how does accuracy decay when surface tokens are
   misread with probability ``p``?  The exact engine's curve is governed by the
   finite-algebra readout, not by depth-dependent error amplification.
3. **Cost** — wall-clock latency per example on the same machine.

Everything is deterministic given the configuration seed and is written to
``benchmarks/results/`` as JSON + CSV + Markdown.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..groups import get_group
from ..tasks.binding import BindingGenerator, BindingInstance, reference_solve_statements
from ..tasks.dataset import TextPair
from ..tasks.noise import apply_token_noise
from ..vm import compile_binding, execute, read_binding_answer
from .metrics import summarize

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "benchmarks" / "results"


@dataclass
class BenchConfig:
    """Configuration of a benchmark run."""

    task: str = "binding"
    group: str = "S3"
    n_vars: int = 8
    chain_depth: int = 3
    distractors: tuple[int, ...] = (0, 8, 64, 512, 4096, 32768, 262144)
    noise_levels: tuple[float, ...] = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35)
    noise_kind: str = "token"
    noise_distractors: int = 16
    n_eval: int = 200
    eval_seed: int = 0

    systems: tuple[str, ...] = ("topobind", "bounded_window", "transformer", "lstm")
    train_distractors: int = 8
    train_size: int = 1200
    val_size: int = 200
    epochs: int = 12
    batch_size: int = 32
    lr: float = 3e-3
    d_model: int = 96
    n_layers: int = 2
    n_heads: int = 4
    max_len: int = 1024
    neural_max_statements: int = 256
    bounded_window: int = 16
    statement_budget: int = 150_000
    min_eval: int = 3
    seeds: tuple[int, ...] = (0,)
    patience: int | None = 3

    @classmethod
    def quick(cls) -> BenchConfig:
        """Small, CI-friendly configuration."""
        return cls(
            distractors=(0, 8, 64, 512, 4096, 32768, 262144),
            noise_levels=(0.0, 0.05, 0.1, 0.2),
            n_eval=40,
            train_size=300,
            val_size=40,
            epochs=4,
            d_model=64,
            n_layers=2,
            seeds=(0,),
            systems=("topobind", "bounded_window", "transformer", "lstm"),
            neural_max_statements=128,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable copy."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


@dataclass
class Observation:
    """One measured (system, axis, value) cell."""

    system: str
    task: str
    axis: str
    value: float
    n: int
    accuracy: float
    ci_low: float
    ci_high: float
    latency_ms_per_example: float
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        """JSON-ready dictionary."""
        return asdict(self)


@dataclass
class BenchReport:
    """A complete benchmark result set."""

    config: dict[str, Any]
    observations: list[Observation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------ views
    def axis_rows(self, axis: str) -> dict[str, dict[float, Observation]]:
        """Group observations by system and axis value."""
        rows: dict[str, dict[float, Observation]] = {}
        for obs in self.observations:
            if obs.axis != axis:
                continue
            rows.setdefault(obs.system, {})[obs.value] = obs
        return rows

    def to_json(self) -> dict[str, Any]:
        """JSON-compatible report."""
        return {
            "config": self.config,
            "metadata": self.metadata,
            "failures": self.failures,
            "observations": [o.to_json() for o in self.observations],
        }

    def to_markdown(self) -> str:
        """Markdown tables for the README / docs."""
        lines: list[str] = []
        for axis, title in (
            ("distractors", "Accuracy vs. number of irrelevant statements"),
            ("noise", "Accuracy vs. token misread probability"),
        ):
            rows = self.axis_rows(axis)
            if not rows:
                continue
            values = sorted({v for per_system in rows.values() for v in per_system})
            systems = sorted(rows)
            lines.append(f"### {title}\n")
            header = "| system | " + " | ".join(str(int(v)) if axis == "distractors" else f"{v:.2f}" for v in values) + " |"
            lines.append(header)
            lines.append("|" + "---|" * (len(values) + 1))
            for system in systems:
                cells = []
                for value in values:
                    obs = rows[system].get(value)
                    if obs is None:
                        cells.append("—")
                    else:
                        cells.append(f"{obs.accuracy * 100:.1f}")
                lines.append(f"| {system} | " + " | ".join(cells) + " |")
            lines.append("")
        return "\n".join(lines)

    def to_csv(self, path: str | Path) -> Path:
        """Write observations as CSV."""
        import csv

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(Observation.__dataclass_fields__))
            writer.writeheader()
            for obs in self.observations:
                writer.writerow(obs.to_json())
        return target

    def save(self, directory: str | Path | None = None, stem: str = "bench") -> dict[str, Path]:
        """Persist report as JSON + CSV + Markdown; return the written paths."""
        target = Path(directory) if directory else RESULTS_DIR
        target.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        json_path = target / f"{stem}.json"
        json_path.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")
        paths["json"] = json_path
        paths["csv"] = self.to_csv(target / f"{stem}.csv")
        md_path = target / f"{stem}.md"
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        paths["markdown"] = md_path
        return paths


# --------------------------------------------------------------------------- exact systems
def evaluate_topobind(instances: Sequence[BindingInstance], group_name: str = "S3") -> list[bool]:
    """Exact engine on clean instances."""
    group = get_group(group_name)
    out: list[bool] = []
    for inst in instances:
        result = execute(compile_binding(inst, group))
        out.append(bool(result.ok) and read_binding_answer(result, inst, group) == inst.answer)
    return out


def evaluate_bounded_window(
    instances: Sequence[BindingInstance], window: int = 16
) -> list[bool]:
    """Ablation: read out the binding environment using only the last ``window`` statements.

    This models a bounded-context symbolic reader: exact algebra, but no global
    view.  It fails when distractors push the relevant chain out of the window,
    which isolates *exactness* from *context length*.
    """
    out: list[bool] = []
    for inst in instances:
        kept = inst.statements[-window:] if window > 0 else ()
        answer = reference_solve_statements(kept, inst.query)
        out.append(answer == inst.answer)
    return out


def evaluate_topobind_noisy(
    instances: Sequence[BindingInstance],
    p: float,
    seed: int,
    kind: str = "token",
) -> list[bool]:
    """Exact engine on semantically corrupted input; compared to the *clean* answer."""
    import random

    group = get_group(instances[0].group_name) if instances else get_group("S3")
    out: list[bool] = []
    for i, inst in enumerate(instances):
        rng = random.Random(seed * 100_003 + i)
        if kind == "token":
            noisy = apply_token_noise(inst, p, rng)
        else:
            from ..tasks.noise import apply_statement_noise

            noisy = apply_statement_noise(inst, p, rng)
        result = execute(compile_binding(noisy, group))
        out.append(
            bool(result.ok) and read_binding_answer(result, noisy, group) == inst.answer
        )
    return out


# --------------------------------------------------------------------------- neural systems
def _pairs(instances: Sequence[BindingInstance]) -> list[TextPair]:
    return [TextPair(" ".join(inst.render_tokens()), inst.answer) for inst in instances]


def _train_neural(
    cfg: BenchConfig,
    architecture: str,
    instances: Sequence[BindingInstance],
    seed: int,
) -> Any:
    from ..models import ModelConfig, SequenceDataset, build_model, train_model

    dataset = SequenceDataset(_pairs(instances), max_len=cfg.max_len)
    model = build_model(
        ModelConfig(
            vocab_size=len(dataset.vocab),
            n_layers=cfg.n_layers,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            max_len=cfg.max_len,
            arch=architecture,
        )
    )
    train_model(
        model,
        dataset,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        weight_decay=0.01,
        seed=seed,
        patience=cfg.patience,
    )
    return model, dataset.vocab


def _eval_neural(
    model: Any,
    vocab: Any,
    instances: Sequence[BindingInstance],
    max_len: int,
    device: str | None = None,
) -> list[bool] | None:
    from ..models import SequenceDataset, evaluate

    if not instances:
        return []
    pairs = _pairs(instances)
    longest = max(len(p.input_text.split()) + len(p.target_text.split()) + 4 for p in pairs)
    if longest > max_len:
        return None
    dataset = SequenceDataset(pairs, vocab=vocab, max_len=max_len)
    metrics = evaluate(model, dataset, device=device)
    n = int(metrics["n"])
    hits = int(round(float(metrics["exact_match"]) * n))
    return [True] * hits + [False] * (n - hits)


# --------------------------------------------------------------------------- main entry
def run_benchmark(cfg: BenchConfig | None = None, log: Any = None) -> BenchReport:
    """Run the configured benchmark and return a report."""
    cfg = cfg or BenchConfig()
    report = BenchReport(
        config=cfg.to_dict(),
        metadata={
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )

    def say(msg: str) -> None:
        if log is not None:
            log(msg)

    systems = set(cfg.systems)
    # Materialising an instance costs O(statements); scale the sample count down
    # for very long contexts so the total generation budget stays bounded.
    def _n_eval_for(d: int) -> int:
        return max(cfg.min_eval, min(cfg.n_eval, cfg.statement_budget // max(1, d)))

    eval_instances: dict[int, list[BindingInstance]] = {
        d: BindingGenerator(
            cfg.group,
            n_vars=cfg.n_vars,
            chain_depth=cfg.chain_depth,
            n_distractors=d,
            seed=cfg.eval_seed + d,
        ).sample_many(_n_eval_for(d))
        for d in cfg.distractors
    }

    # ---- exact engine: length axis
    if "topobind" in systems:
        say("exact engine: length axis")
        for d in cfg.distractors:
            insts = eval_instances[d]
            start = time.perf_counter()
            correct = evaluate_topobind(insts, cfg.group)
            elapsed = (time.perf_counter() - start) * 1000.0
            stats = summarize(correct, seed=cfg.eval_seed)
            report.observations.append(
                Observation(
                    system="topobind",
                    task=cfg.task,
                    axis="distractors",
                    value=float(d),
                    n=int(stats["n"]),
                    accuracy=stats["accuracy"],
                    ci_low=stats["ci_low"],
                    ci_high=stats["ci_high"],
                    latency_ms_per_example=elapsed / max(1, len(insts)),
                )
            )

    # ---- bounded-window ablation
    if "bounded_window" in systems:
        say("bounded-window ablation: length axis")
        for d in cfg.distractors:
            insts = eval_instances[d]
            correct = evaluate_bounded_window(insts, cfg.bounded_window)
            stats = summarize(correct, seed=cfg.eval_seed)
            report.observations.append(
                Observation(
                    system="bounded_window",
                    task=cfg.task,
                    axis="distractors",
                    value=float(d),
                    n=int(stats["n"]),
                    accuracy=stats["accuracy"],
                    ci_low=stats["ci_low"],
                    ci_high=stats["ci_high"],
                    latency_ms_per_example=0.0,
                    note=f"window={cfg.bounded_window}",
                )
            )

    # ---- exact engine: noise axis
    if "topobind" in systems:
        say("exact engine: noise axis")
        noise_insts = eval_instances.get(
            cfg.noise_distractors,
            BindingGenerator(
                cfg.group,
                n_vars=cfg.n_vars,
                chain_depth=cfg.chain_depth,
                n_distractors=cfg.noise_distractors,
                seed=cfg.eval_seed,
            ).sample_many(cfg.n_eval),
        )
        for p in cfg.noise_levels:
            correct = evaluate_topobind_noisy(noise_insts, p, cfg.eval_seed, cfg.noise_kind)
            stats = summarize(correct, seed=cfg.eval_seed)
            report.observations.append(
                Observation(
                    system="topobind",
                    task=cfg.task,
                    axis="noise",
                    value=float(p),
                    n=int(stats["n"]),
                    accuracy=stats["accuracy"],
                    ci_low=stats["ci_low"],
                    ci_high=stats["ci_high"],
                    latency_ms_per_example=0.0,
                )
            )

    # ---- neural systems
    neural = [s for s in ("transformer", "lstm") if s in systems]
    if neural:
        say(f"training neural baselines {neural} on {cfg.train_size} examples")
        train_insts = BindingGenerator(
            cfg.group,
            n_vars=cfg.n_vars,
            chain_depth=cfg.chain_depth,
            n_distractors=cfg.train_distractors,
            seed=cfg.eval_seed + 999,
        ).sample_many(cfg.train_size)
        noise_insts = eval_instances.get(cfg.noise_distractors) or []
        noisy_insts: dict[float, list[BindingInstance]] = {}
        import random

        for p in cfg.noise_levels:
            noisy_insts[p] = [
                apply_token_noise(inst, p, random.Random(cfg.eval_seed * 7 + i))
                for i, inst in enumerate(noise_insts)
            ]
        for arch in neural:
            say(f"training {arch}")
            try:
                model, vocab = _train_neural(cfg, arch, train_insts, seed=cfg.eval_seed)
            except Exception as exc:  # pragma: no cover - depends on torch availability
                report.failures[arch] = f"training failed: {exc}"
                continue
            # length axis
            for d in cfg.distractors:
                insts = eval_instances[d]
                start = time.perf_counter()
                correct = _eval_neural(model, vocab, insts, cfg.max_len)
                elapsed = (time.perf_counter() - start) * 1000.0
                if correct is None:
                    report.failures[f"{arch}:distractors={d}"] = "sequence exceeds max_len"
                    continue
                stats = summarize(correct, seed=cfg.eval_seed)
                report.observations.append(
                    Observation(
                        system=arch,
                        task=cfg.task,
                        axis="distractors",
                        value=float(d),
                        n=int(stats["n"]),
                        accuracy=stats["accuracy"],
                        ci_low=stats["ci_low"],
                        ci_high=stats["ci_high"],
                        latency_ms_per_example=elapsed / max(1, len(insts)),
                    )
                )
            # noise axis
            for p in cfg.noise_levels:
                insts = noisy_insts.get(p, [])
                start = time.perf_counter()
                correct = _eval_neural(model, vocab, insts, cfg.max_len)
                elapsed = (time.perf_counter() - start) * 1000.0
                if correct is None:
                    continue
                stats = summarize(correct, seed=cfg.eval_seed)
                report.observations.append(
                    Observation(
                        system=arch,
                        task=cfg.task,
                        axis="noise",
                        value=float(p),
                        n=int(stats["n"]),
                        accuracy=stats["accuracy"],
                        ci_low=stats["ci_low"],
                        ci_high=stats["ci_high"],
                        latency_ms_per_example=elapsed / max(1, len(insts)),
                    )
                )
    return report
