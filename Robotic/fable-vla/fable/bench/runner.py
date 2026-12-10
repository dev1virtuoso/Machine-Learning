"""Benchmark runner: methods x semantic-conflict suite x statistical protocol.

The runner is deliberately thin around the *existing* training/evaluation stack:
each method is a stock :class:`~fable.config.ExperimentConfig` produced by
:func:`fable.baselines.registry.build_baseline_config` and executed through the
stock :func:`fable.continual.stream.run_stream` on the suite's
:class:`~fable.bench.families.SemanticTaskSpec` stream.  Nothing here re-implements
training, the gate or the simulator.

What the runner adds is the *methodology*:

* the backbone is pretrained **once per seed** and every method starts from the
  identical frozen backbone;
* every rollout is recorded per episode (via the benchmark context manager), so
  success, forgetting and plasticity carry Wilson/bootstrap CIs;
* methods are compared **paired** (same tasks, same episode seeds) with
  Holm-corrected bootstrap tests, and differences the protocol cannot resolve are
  reported as ``inconclusive`` instead of ranked;
* a ``gate_necessity`` verdict answers "does the gate pay for itself?" against
  sequential LoRA under explicit, pre-registered criteria;
* the report prints the episode budget a claimed effect would require;
* external methods that cannot be run are written down as ``not_run`` with their
  manifest reason -- never as a score.

Usage
-----
::

    python3 -m fable.bench.runner --quick \\
        --methods fixed_lora_16,fable \\
        --out results/bench --episodes 6 --seeds 0

    from fable.bench import BenchmarkRunner, EvalProtocol, build_suite
    result = BenchmarkRunner().run(["fixed_lora_16", "fable"], build_suite(),
                                   EvalProtocol.rigorous_preset())
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..baselines.registry import BASELINES, build_baseline_config
from ..config import ExperimentConfig
from ..continual.evaluator import Evaluator
from ..continual.pretrain import load_checkpoint, load_or_pretrain
from ..continual.stream import StreamResult, run_stream
from ..utils import Timer, ensure_dir, get_logger, resolve_device, save_json
from .external import BUILTIN_MANIFESTS, ExternalManifest
from .families import (
    BenchmarkSuite,
    build_suite,
    calibrate_suite,
    load_suite,
    semantic_benchmark_mode,
)
from .protocol import (
    ComparisonRow,
    EvalProtocol,
    FamilySummary,
    MethodSummary,
    accuracy_ci,
    compare,
    forgetting_ci,
    min_detectable_effect,
    plasticity_ci,
    required_episodes,
    wilson_interval,
)

def _backbone_fingerprint(base_cfg: ExperimentConfig, suite: BenchmarkSuite, seed: int) -> str:
    """Identify the exact frozen backbone a benchmark run expects to reuse.

    Reusing a checkpoint trained for a *different* suite/config would silently
    benchmark a different model. The fingerprint is written next to the checkpoint
    and a mismatch forces a fresh pretrain.
    """
    payload = {
        "suite": suite.name,
        "slots": int(suite.slot_count),
        "seed": int(seed),
        "model": {
            k: getattr(base_cfg.model, k)
            for k in ("image_size", "vision_width", "feat_dim", "head_hidden", "lora_rank", "chunk_size")
        },
        "pretrain": {
            k: getattr(base_cfg.train, k)
            for k in ("pretrain_epochs", "pretrain_lr", "pretrain_samples",
                      "pretrain_dagger_rounds", "pretrain_dagger_episodes")
        },
        "data_seed": base_cfg.data.data_seed,
        "batch_size": base_cfg.data.batch_size,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


@contextlib.contextmanager
def _cpu_thread_limit(enabled: bool):
    """One CPU thread is faster for the tiny quick-mode tensors than N threads thrashing."""
    if not enabled:
        yield
        return
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


__all__ = [
    "BenchmarkResult",
    "BenchmarkRunner",
    "quick_experiment_overrides",
    "default_experiment_overrides",
    "reconstruct_stage_episodes",
    "build_method_summary",
    "gate_necessity_verdict",
    "main",
]

#: Methods compared in the default head-to-head (gate vs plain sequential LoRA).
GATE_TREATMENTS: Tuple[str, ...] = ("fable", "fable_no_rank", "fable_no_anchor")
SEQUENTIAL_LORA: Tuple[str, ...] = ("fixed_lora_16", "fixed_lora_8", "fixed_lora_4", "fixed_lora_2", "seq_lora")


# ======================================================================================
# Experiment presets
# ======================================================================================
def quick_experiment_overrides() -> List[str]:
    """Tiny but *real* configuration: a full pipeline in well under three CPU minutes.

    This validates the harness (training, gate, closed-loop eval, CIs, artifacts).
    It is NOT a scientific configuration: at these episode counts and training
    lengths the protocol cannot resolve method differences, and the report says so.
    """
    return [
        "model.image_size=64",
        "model.vision_width=16",
        "model.feat_dim=32",
        "model.head_hidden=32",
        "model.lora_rank=16",
        "model.chunk_size=8",
        "data.image_size=64",
        "data.train_per_task=64",
        "data.val_per_task=24",
        "data.batch_size=16",
        "data.data_seed=1234",
        "train.epochs=2",
        "train.pretrain_epochs=2",
        "train.pretrain_samples=48",
        "train.pretrain_dagger_rounds=0",
        "train.pretrain_dagger_episodes=8",
        "train.dagger_rounds=0",
        "train.dagger_epochs=1",
        "scheduler.rank_ladder=[16, 8, 4, 2, 1]",
        "scheduler.rank_controller.window=4",
        "scheduler.rank_controller.cooldown=4",
        "scheduler.rank_controller.max_rank=16",
    ]


def default_experiment_overrides() -> List[str]:
    """The full protocol configuration (documented; not run in CI).

    Matches the v0.1 quickstart's model/data scale but with the suite's task count
    and the protocol's episode budget.
    """
    return [
        "model.image_size=96",
        "data.image_size=96",
        "data.train_per_task=512",
        "data.val_per_task=128",
        "data.batch_size=32",
        "train.epochs=6",
        "train.pretrain_epochs=8",
        "train.pretrain_samples=256",
        "train.pretrain_dagger_rounds=3",
        "train.pretrain_dagger_episodes=48",
        "scheduler.rank_ladder=[16, 8, 4, 2, 1]",
        "scheduler.rank_controller.max_rank=16",
    ]


# ======================================================================================
# Data structures
# ======================================================================================
@dataclass
class BenchmarkResult:
    """The full outcome of one benchmark invocation."""

    suite: Dict[str, object]
    protocol: EvalProtocol
    methods: List[str]
    summaries: Dict[str, MethodSummary]
    comparisons: List[ComparisonRow]
    gate_necessity: Dict[str, object]
    per_task: List[Dict[str, object]]
    calibration: Dict[str, Dict[str, float]]
    artifacts: Dict[str, str]
    elapsed_s: float
    quick: bool = False
    seeds: Tuple[int, ...] = (0,)
    external_not_run: Dict[str, ExternalManifest] = field(default_factory=dict)

    @property
    def table_rows(self) -> List[str]:
        return [self.summaries[m].to_markdown() for m in self.methods]

    def to_dict(self) -> Dict[str, object]:
        return {
            "suite": self.suite,
            "protocol": self.protocol.to_dict(),
            "methods": list(self.methods),
            "summaries": {name: s.to_dict() for name, s in self.summaries.items()},
            "comparisons": [row.to_dict() for row in self.comparisons],
            "gate_necessity": self.gate_necessity,
            "per_task": self.per_task,
            "calibration": self.calibration,
            "artifacts": dict(self.artifacts),
            "elapsed_s": round(float(self.elapsed_s), 2),
            "quick": bool(self.quick),
            "seeds": list(self.seeds),
            "external_not_run": {k: v.to_dict() for k, v in self.external_not_run.items()},
        }


# ======================================================================================
# Summary construction
# ======================================================================================
def reconstruct_stage_episodes(
    records: Sequence[Mapping[str, Any]],
    specs: Sequence[Any],
) -> Dict[str, np.ndarray]:
    """Turn the recorder's flat rollout list into ``task -> (stages_seen, episodes)``.

    ``run_stream`` evaluates task ``s`` after each stage ``t`` in the deterministic
    order ``(t=0, s=0), (t=1, s=0,1), ...``; the recorder stores one entry per
    rollout.  Reconstructing the accuracy matrix from *episodes* (instead of the
    aggregate success floats) is what makes the CIs and paired tests possible.
    """
    tasks = len(specs)
    expected = tasks * (tasks + 1) // 2
    if len(records) != expected:
        raise RuntimeError(
            f"benchmark integration error: expected {expected} evaluation rollouts for "
            f"{tasks} tasks, recorded {len(records)}. Did run_stream change its evaluation order?"
        )
    per_task: Dict[str, List[np.ndarray]] = {spec.name: [] for spec in specs}
    k = 0
    for t in range(tasks):
        for s in range(t + 1):
            record = records[k]
            k += 1
            if record["task"] != specs[s].name:
                raise RuntimeError(
                    f"benchmark integration error: rollout {k - 1} was for {record['task']!r}, "
                    f"expected {specs[s].name!r} (stage {t + 1})"
                )
            per_task[specs[s].name].append(np.asarray(record["episodes"], dtype=np.float64))
    return {name: np.stack(rows, axis=0) for name, rows in per_task.items()}


def _family_task_names(suite: BenchmarkSuite, family: str) -> List[str]:
    return [t.name for t in suite.tasks if getattr(t, "family", "") == family]


def _family_summary(
    family: str,
    task_names: Sequence[str],
    stage_episodes: Mapping[str, np.ndarray],
    protocol: EvalProtocol,
) -> FamilySummary:
    arrays = [stage_episodes[name] for name in task_names]
    acc, acc_lo, acc_hi = accuracy_ci(arrays, n_boot=protocol.bootstrap, alpha=protocol.alpha)
    fog, fog_lo, fog_hi = forgetting_ci(arrays, n_boot=protocol.bootstrap, alpha=protocol.alpha)
    pla, pla_lo, pla_hi = plasticity_ci(arrays, n_boot=protocol.bootstrap, alpha=protocol.alpha)
    n_episodes = int(sum(int(a.shape[1]) for a in arrays))
    return FamilySummary(
        family=family,
        n_tasks=len(task_names),
        n_episodes=n_episodes,
        accuracy=acc,
        accuracy_ci=(acc_lo, acc_hi),
        forgetting=fog,
        forgetting_ci=(fog_lo, fog_hi),
        plasticity=pla,
        plasticity_ci=(pla_lo, pla_hi),
        composite=acc * (1.0 - fog),
    )


def _per_task_rows(
    suite: BenchmarkSuite,
    stage_episodes: Mapping[str, np.ndarray],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for spec in suite.tasks:
        arr = np.asarray(stage_episodes[spec.name], dtype=np.float64)
        finals = arr[-1]
        n = int(finals.size)
        successes = int(np.round(float(finals.sum())))
        lo, hi = wilson_interval(successes, n)
        stage_means = arr.mean(axis=1)
        forgetting = float(stage_means.max() - stage_means[-1])
        rows.append(
            {
                "task": spec.name,
                "family": getattr(spec, "family", ""),
                "instruction": spec.instruction,
                "final_success": round(float(finals.mean()), 4),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "forgetting": round(forgetting, 4),
                "n_episodes": n,
                "stage_success": [round(float(v), 4) for v in stage_means],
            }
        )
    return rows


def build_method_summary(
    method: str,
    suite: BenchmarkSuite,
    protocol: EvalProtocol,
    stage_episodes: Mapping[str, np.ndarray],
    elapsed_s: float = 0.0,
    heldout_episodes: Optional[Mapping[str, np.ndarray]] = None,
    status: str = "run",
    reason: str = "",
) -> MethodSummary:
    """Build a :class:`MethodSummary` (point estimates + CIs) from episode matrices."""
    if status != "run":
        return MethodSummary(
            method=method, suite=suite.name, protocol=protocol, overall_accuracy=0.0,
            overall_accuracy_ci=(0.0, 0.0), forgetting=0.0, forgetting_ci=(0.0, 0.0),
            plasticity=0.0, plasticity_ci=(0.0, 0.0), composite=0.0, n_tasks=0,
            n_episodes=0, status=status, reason=reason, elapsed_s=elapsed_s,
        )
    arrays = [np.asarray(stage_episodes[t.name], dtype=np.float64) for t in suite.tasks]
    acc, acc_lo, acc_hi = accuracy_ci(arrays, n_boot=protocol.bootstrap, alpha=protocol.alpha)
    fog, fog_lo, fog_hi = forgetting_ci(arrays, n_boot=protocol.bootstrap, alpha=protocol.alpha)
    pla, pla_lo, pla_hi = plasticity_ci(arrays, n_boot=protocol.bootstrap, alpha=protocol.alpha)
    per_family: Dict[str, FamilySummary] = {}
    for family in suite.families:
        names = [t.name for t in family.tasks if t.name in stage_episodes]
        if not names:
            continue
        per_family[family.name] = _family_summary(family.name, names, stage_episodes, protocol)
    heldout: Optional[FamilySummary] = None
    if heldout_episodes:
        heldout_names = [t.name for t in suite.heldout_tasks if t.name in heldout_episodes]
        if heldout_names:
            heldout = _family_summary("heldout", heldout_names, heldout_episodes, protocol)
    n_episodes = int(sum(int(a.shape[1]) for a in arrays))
    return MethodSummary(
        method=method,
        suite=suite.name,
        protocol=protocol,
        overall_accuracy=acc,
        overall_accuracy_ci=(acc_lo, acc_hi),
        forgetting=fog,
        forgetting_ci=(fog_lo, fog_hi),
        plasticity=pla,
        plasticity_ci=(pla_lo, pla_hi),
        composite=acc * (1.0 - fog),
        n_tasks=len(suite.tasks),
        n_episodes=n_episodes,
        per_family=per_family,
        per_task=_per_task_rows(suite, stage_episodes),
        heldout=heldout,
        status=status,
        reason=reason,
        elapsed_s=elapsed_s,
        stage_episodes={k: np.asarray(v, dtype=np.float64) for k, v in stage_episodes.items()},
        final_episodes={k: np.asarray(v, dtype=np.float64)[-1] for k, v in stage_episodes.items()},
    )


# ======================================================================================
# Gate-necessity verdict
# ======================================================================================
def gate_necessity_verdict(
    summaries: Mapping[str, MethodSummary],
    comparisons: Sequence[ComparisonRow],
    protocol: EvalProtocol,
) -> Dict[str, object]:
    """Answer "does the gate pay for itself?" under pre-registered criteria.

    Criteria (fixed before looking at the numbers):

    1. a treatment in :data:`GATE_TREATMENTS` is present and runnable;
    2. a sequential-LoRA reference in :data:`SEQUENTIAL_LORA` is present and runnable
       (``seq_lora`` is the external alias for the internal ``fixed_lora_16``);
    3. the paired accuracy difference is Holm-corrected significant with a CI that
       excludes zero, **and** its point estimate is at least
       ``protocol.gate_min_effect``;
    4. forgetting is not significantly *worse* for the treatment.

    Anything else is reported as ``no_evidence_gate_pays`` or ``inconclusive`` --
    never as a win.
    """
    def first_runnable(names: Sequence[str], *, external_alias: Optional[str] = None) -> Optional[str]:
        for name in names:
            if name in summaries and summaries[name].status == "run":
                return name
        if external_alias and external_alias in summaries:
            return None
        return None

    treatment = first_runnable(GATE_TREATMENTS)
    reference = first_runnable(SEQUENTIAL_LORA)
    if "seq_lora" in summaries and reference is None:
        # external alias: map to the internal equivalent when it was run
        if "fixed_lora_16" in summaries and summaries["fixed_lora_16"].status == "run":
            reference = "fixed_lora_16"
    if treatment is None or reference is None:
        missing = []
        if treatment is None:
            missing.append(f"no runnable treatment among {list(GATE_TREATMENTS)}")
        if reference is None:
            missing.append(f"no runnable sequential-LoRA reference among {list(SEQUENTIAL_LORA)}")
        return {
            "verdict": "not_applicable",
            "reference": reference,
            "treatment": treatment,
            "criteria": {"treatment": treatment is not None, "reference": reference is not None},
            "explanation": "gate-necessity is not testable here: " + "; ".join(missing),
        }

    def row_for(metric: str) -> Optional[ComparisonRow]:
        for row in comparisons:
            if row.method == treatment and row.reference == reference and row.metric == metric:
                return row
        return None

    acc_row = row_for("accuracy")
    fog_row = row_for("forgetting")
    if acc_row is None or acc_row.delta is None:
        return {
            "verdict": "inconclusive",
            "reference": reference,
            "treatment": treatment,
            "criteria": {"treatment": True, "reference": True},
            "explanation": "no paired accuracy comparison was available for the treatment/reference pair",
        }

    delta = float(acc_row.delta)
    enough_effect = delta >= protocol.gate_min_effect
    acc_significant = bool(acc_row.significant) and delta > 0.0
    forgetting_ok = True
    if fog_row is not None and fog_row.delta is not None and fog_row.significant:
        # treatment forgetting significantly worse than reference -> gate did not help stability
        forgetting_ok = not (float(fog_row.delta) > 0.0)

    # Episode budget for the *observed* effect (planning aid, normal approximation).
    p_ref = summaries[reference].overall_accuracy
    p_tr = summaries[treatment].overall_accuracy
    budget: Dict[str, object] = {"observed_acc_delta": round(delta, 4)}
    try:
        need = required_episodes(p_ref, p_tr, alpha=protocol.alpha, power=protocol.power)
        budget["required_episodes_per_method"] = need
        budget["current_episodes_per_method"] = int(
            protocol.episodes_per_task * len(summaries[treatment].per_task) * len(protocol.seeds)
        )
        budget["min_detectable_effect_at_current_n"] = round(
            min_detectable_effect(budget["current_episodes_per_method"], p=0.5, alpha=protocol.alpha), 4
        )
        budget["adequate"] = bool(budget["current_episodes_per_method"] >= need)
    except ValueError:
        budget["required_episodes_per_method"] = None
        budget["adequate"] = False
        budget["note"] = "the observed successes are identical; no finite budget separates them"

    if acc_significant and enough_effect and forgetting_ok:
        verdict = "gate_pays_for_itself"
        explanation = (
            f"{treatment} beats {reference} on success by {delta:+.3f} "
            f"(Holm-corrected paired CI excluding 0) and does not lose on forgetting; "
            f"the effect is at least the pre-registered {protocol.gate_min_effect:.3f}."
        )
    elif acc_significant and not enough_effect:
        verdict = "inconclusive"
        explanation = (
            f"the accuracy difference {delta:+.3f} is statistically resolvable but below the "
            f"pre-registered minimum effect {protocol.gate_min_effect:.3f}; it is not called a win."
        )
    elif acc_significant and not forgetting_ok:
        verdict = "mixed"
        explanation = (
            f"{treatment} gains {delta:+.3f} success but forgetting is significantly worse; "
            "the gate trades stability for plasticity rather than paying for itself."
        )
    else:
        verdict = "no_evidence_gate_pays"
        ci = f"[{acc_row.ci_lo:+.3f}, {acc_row.ci_hi:+.3f}]" if acc_row.ci_lo is not None else "n/a"
        explanation = (
            f"the paired accuracy difference {delta:+.3f} (95% CI {ci}) is not resolved at this "
            f"protocol; there is no evidence that the gate pays for itself."
        )
    return {
        "verdict": verdict,
        "reference": reference,
        "treatment": treatment,
        "criteria": {
            "accuracy_significant": acc_significant,
            "effect_at_least_min": enough_effect,
            "forgetting_not_worse": forgetting_ok,
            "alpha": protocol.alpha,
            "gate_min_effect": protocol.gate_min_effect,
        },
        "accuracy_row": acc_row.to_dict(),
        "forgetting_row": None if fog_row is None else fog_row.to_dict(),
        "episode_budget": budget,
        "explanation": explanation,
    }


# ======================================================================================
# Runner
# ======================================================================================
class BenchmarkRunner:
    """Run a set of methods on a semantic-conflict suite under one protocol."""

    def __init__(
        self,
        output_root: str | Path = "results/bench",
        device: Optional[str] = None,
        logger: Any = None,
        quiet: bool = False,
    ) -> None:
        self.output_root = Path(output_root)
        self.device = device
        self.logger = logger or get_logger("fable.bench", level=40 if quiet else 20)
        self.quiet = quiet

    # -- public API -------------------------------------------------------------------
    def run(
        self,
        methods: Sequence[str],
        suite: BenchmarkSuite,
        protocol: EvalProtocol,
        experiment_overrides: Optional[Sequence[str]] = None,
        quick: bool = False,
        run_name: Optional[str] = None,
    ) -> BenchmarkResult:
        """Execute ``methods`` on ``suite`` under ``protocol`` and write artifacts.

        Parameters
        ----------
        methods:
            Names from :data:`fable.baselines.registry.BASELINES`; names of built-in
            external manifests are accepted and reported as ``not_run``; anything
            else is reported as ``not_run`` with an "unknown method" reason.
        suite:
            A :class:`~fable.bench.families.BenchmarkSuite`.
        protocol:
            A validated :class:`~fable.bench.protocol.EvalProtocol`.
        experiment_overrides:
            Extra dotted ``a.b.c=value`` config overrides applied on top of the
            mode preset.
        quick:
            Use :func:`quick_experiment_overrides` (tiny real run, pipeline
            validation) instead of :func:`default_experiment_overrides`.
        """
        protocol.validate()
        methods = [str(m) for m in methods]
        if not methods:
            raise ValueError("methods must not be empty")
        if quick and len(suite.tasks) > 6:
            # keep the quick mode honest: it can only afford a couple of families
            available = {f.name for f in suite.families}
            wanted = [f for f in ("appearance", "goal") if f in available]
            if wanted:
                suite = suite.subset(families=wanted, tasks_per_family=2)
        seeds = tuple(protocol.seeds)
        overrides = (quick_experiment_overrides() if quick else default_experiment_overrides())
        if experiment_overrides:
            overrides = list(overrides) + [str(x) for x in experiment_overrides]

        run_root = self.output_root / suite.name
        ensure_dir(run_root)
        started = time.perf_counter()
        device = resolve_device(self.device or "auto")
        with _cpu_thread_limit(quick and device.type == "cpu"):
            return self._run_impl(
                methods=methods, suite=suite, protocol=protocol, quick=quick,
                overrides=overrides, seeds=seeds, run_root=run_root, started=started,
                device=device,
            )

    def _run_impl(
        self,
        *,
        methods: Sequence[str],
        suite: BenchmarkSuite,
        protocol: EvalProtocol,
        quick: bool,
        overrides: Sequence[str],
        seeds: Sequence[int],
        run_root: Path,
        started: float,
        device: Any,
    ) -> BenchmarkResult:
        # -- simulator / judge sanity check (does the scripted expert solve the suite?) --
        calibration: Dict[str, Dict[str, float]] = {}
        try:
            calibration = calibrate_suite(suite, n_episodes=max(8, min(32, protocol.episodes_per_task)))
            bad = {k: v for k, v in calibration.items() if v["expert_success"] < 0.8}
            if bad:
                self.logger.warning("[bench] expert sanity failed (<0.8) on: %s", sorted(bad))
        except Exception as exc:  # noqa: BLE001 - calibration must not kill a run
            self.logger.warning("[bench] calibration failed: %s", exc)

        # Run every seed as a replicate; pool episode-level outcomes per method.
        pooled: Dict[str, Dict[str, List[np.ndarray]]] = {m: {} for m in methods}
        pooled_heldout: Dict[str, Dict[str, List[np.ndarray]]] = {m: {} for m in methods}
        elapsed: Dict[str, float] = {m: 0.0 for m in methods}
        failures: Dict[str, str] = {}
        external_not_run: Dict[str, ExternalManifest] = {}

        for seed in seeds:
            seed_root = ensure_dir(run_root / f"seed{seed}")
            base_cfg = self._base_config(suite, protocol, seed, seed_root, overrides)
            self.logger.info(
                "[bench] seed %d: pretraining shared backbone (%d slots) on %s",
                seed, suite.slot_count, device,
            )
            backbone_path = Path(base_cfg.output_dir) / "checkpoints" / "pretrained.pt"
            marker_path = backbone_path.with_name("backbone_fingerprint.json")
            fingerprint = _backbone_fingerprint(base_cfg, suite, seed)
            reusable = False
            if backbone_path.exists() and marker_path.exists():
                try:
                    reusable = json.loads(marker_path.read_text(encoding="utf-8")).get("fingerprint") == fingerprint
                except (json.JSONDecodeError, OSError):
                    reusable = False
            if backbone_path.exists() and not reusable:
                self.logger.warning(
                    "[bench] stale backbone at %s does not match this suite/config; re-pretraining",
                    backbone_path,
                )
                backbone_path.unlink()
            with Timer() as pretrain_timer:
                load_or_pretrain(base_cfg, device, logger=self.logger)
            marker_path.parent.mkdir(parents=True, exist_ok=True)
            marker_path.write_text(json.dumps({"fingerprint": fingerprint}, indent=2), encoding="utf-8")
            self.logger.info(
                "[bench] backbone %s in %.1fs",
                "reused" if reusable else "pretrained", pretrain_timer.elapsed,
            )

            for method in methods:
                if method not in BASELINES:
                    manifest = BUILTIN_MANIFESTS.get(method)
                    reason = (
                        f"external method registered as {manifest.status!r}; not runnable here. "
                        f"{manifest.protocol_note}"
                        if manifest
                        else f"unknown method {method!r}: not in the baseline registry and no external manifest"
                    )
                    if manifest:
                        external_not_run[method] = manifest
                    self.logger.warning("[bench] %s: not run (%s)", method, reason[:120])
                    failures.setdefault(method, reason)
                    continue
                if method in failures:
                    continue
                try:
                    model = load_checkpoint(backbone_path, base_cfg, device)
                    cfg = build_baseline_config(method, base_cfg)
                    cfg.name = method
                    cfg.seed = int(seed)
                    cfg.apply_overrides([str(x) for x in overrides])
                    cfg.validate()
                    with Timer() as method_timer:
                        with semantic_benchmark_mode() as recorder:
                            stream = run_stream(
                                cfg, specs=list(suite.tasks), device=device, model=model,
                                logger=self.logger, save=True,
                            )
                            stage = reconstruct_stage_episodes(recorder.records, suite.tasks)
                            heldout = self._evaluate_heldout(
                                model, cfg, suite, protocol, device, seed, recorder
                            )
                    for task, arr in stage.items():
                        pooled[method].setdefault(task, []).append(arr)
                    for task, arr in heldout.items():
                        pooled_heldout[method].setdefault(task, []).append(arr)
                    elapsed[method] += method_timer.elapsed
                    self.logger.info(
                        "[bench] %s seed %d: ACC=%.3f F=%.3f (%.1fs)",
                        method, seed, stream.metrics["avg_accuracy"],
                        stream.metrics["avg_forgetting"], method_timer.elapsed,
                    )
                except Exception as exc:  # noqa: BLE001 - recorded, never faked
                    failures[method] = f"{type(exc).__name__}: {exc}"
                    self.logger.error("[bench] %s failed: %s", method, failures[method])

        # -- summaries -----------------------------------------------------------------
        summaries: Dict[str, MethodSummary] = {}
        for method in methods:
            if method in failures:
                summaries[method] = build_method_summary(
                    method, suite, protocol, {}, elapsed[method], status="not_run",
                    reason=failures[method],
                )
                continue
            stage = {
                task: np.concatenate(rows, axis=1)
                for task, rows in pooled[method].items()
            }
            heldout = {
                task: np.concatenate(rows, axis=1)
                for task, rows in pooled_heldout.get(method, {}).items()
            }
            summaries[method] = build_method_summary(
                method, suite, protocol, stage, elapsed[method], heldout_episodes=heldout
            )

        # -- comparisons ---------------------------------------------------------------
        reference = self._pick_reference(methods, summaries)
        comparisons = compare(list(summaries.values()), reference, alpha=protocol.alpha) if reference else []
        gate = gate_necessity_verdict(summaries, comparisons, protocol)

        # -- artifacts -----------------------------------------------------------------
        artifacts = self._write_artifacts(
            run_root, suite, protocol, summaries, comparisons, gate, calibration
        )
        elapsed_total = time.perf_counter() - started
        per_task: List[Dict[str, object]] = []
        for method in methods:
            for row in summaries[method].per_task:
                per_task.append({"method": method, **row})
        result = BenchmarkResult(
            suite=suite.summary(),
            protocol=protocol,
            methods=list(methods),
            summaries=summaries,
            comparisons=comparisons,
            gate_necessity=gate,
            per_task=per_task,
            calibration=calibration,
            artifacts=artifacts,
            elapsed_s=elapsed_total,
            quick=bool(quick),
            seeds=seeds,
            external_not_run=external_not_run,
        )
        save_json(result.to_dict(), run_root / "benchmark.json")
        report = build_report(result, suite)
        (run_root / "REPORT.md").write_text(report, encoding="utf-8")
        artifacts["report"] = str(run_root / "REPORT.md")
        artifacts["benchmark_json"] = str(run_root / "benchmark.json")
        self.logger.info("[bench] artifacts: %s", run_root)
        return result

    # -- internals --------------------------------------------------------------------
    def _base_config(
        self,
        suite: BenchmarkSuite,
        protocol: EvalProtocol,
        seed: int,
        output_dir: Path,
        overrides: Sequence[str],
    ) -> ExperimentConfig:
        cfg = ExperimentConfig()
        cfg.name = "bench"
        cfg.seed = int(seed)
        cfg.output_dir = str(output_dir)
        cfg.device = self.device or "auto"
        cfg.data.n_tasks = int(suite.slot_count)   # pretraining covers every instruction slot
        cfg.model.n_tasks = int(suite.slot_count)
        cfg.eval.episodes = int(protocol.episodes_per_task)
        cfg.eval.max_steps = int(protocol.horizon)
        cfg.eval.success_tol = float(protocol.success_tolerance)
        cfg.apply_overrides([str(o) for o in overrides])
        return cfg.validate()

    def _evaluate_heldout(
        self,
        model: Any,
        cfg: ExperimentConfig,
        suite: BenchmarkSuite,
        protocol: EvalProtocol,
        device: Any,
        seed: int,
        recorder: Any,
    ) -> Dict[str, np.ndarray]:
        """Evaluate the final adapted model on the heldout family (transfer)."""
        if not suite.heldout_tasks:
            return {}
        recorder.reset()
        evaluator = Evaluator(model, cfg, device, memory=None)
        for i, spec in enumerate(suite.heldout_tasks):
            evaluator.evaluate_task(
                spec,
                n_episodes=int(protocol.episodes_per_task),
                seed=int(seed) * 1000 + 31_000 + 97 * i,
            )
        heldout: Dict[str, np.ndarray] = {}
        for record, spec in zip(recorder.records, suite.heldout_tasks):
            heldout[spec.name] = np.asarray(record["episodes"], dtype=np.float64)[None, :]
        recorder.reset()
        return heldout

    def _pick_reference(self, methods: Sequence[str], summaries: Mapping[str, MethodSummary]) -> Optional[str]:
        for name in SEQUENTIAL_LORA:
            if name in summaries and summaries[name].status == "run":
                return name
        for name in methods:
            if summaries[name].status == "run":
                return name
        return None

    def _write_artifacts(
        self,
        run_root: Path,
        suite: BenchmarkSuite,
        protocol: EvalProtocol,
        summaries: Mapping[str, MethodSummary],
        comparisons: Sequence[ComparisonRow],
        gate: Mapping[str, object],
        calibration: Mapping[str, Dict[str, float]],
    ) -> Dict[str, str]:
        artifacts: Dict[str, str] = {}
        save_json(suite.summary(), run_root / "suite.json")
        artifacts["suite"] = str(run_root / "suite.json")
        save_json(protocol.to_dict(), run_root / "protocol.json")
        artifacts["protocol"] = str(run_root / "protocol.json")
        for method, summary in summaries.items():
            method_dir = ensure_dir(run_root / method)
            save_json(summary.to_dict(), method_dir / "bench_summary.json")
            episodes = {
                name: np.asarray(arr).tolist() for name, arr in summary.stage_episodes.items()
            }
            save_json(episodes, method_dir / "episodes.json")
            artifacts[f"{method}/summary"] = str(method_dir / "bench_summary.json")
            artifacts[f"{method}/episodes"] = str(method_dir / "episodes.json")
        # summary.csv
        csv_path = run_root / "summary.csv"
        columns = [
            "method", "status", "acc", "acc_lo", "acc_hi", "forgetting", "f_lo", "f_hi",
            "plasticity", "p_lo", "p_hi", "composite", "n_tasks", "n_episodes",
            "heldout_acc", "heldout_lo", "heldout_hi", "elapsed_s", "reason",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            for method in summaries:
                s = summaries[method]
                if s.status != "run":
                    writer.writerow([s.method, s.status, "", "", "", "", "", "", "", "", "",
                                     "", 0, 0, "", "", "", round(s.elapsed_s, 2), s.reason])
                    continue
                h = s.heldout
                writer.writerow([
                    s.method, s.status,
                    round(s.overall_accuracy, 4), round(s.overall_accuracy_ci[0], 4),
                    round(s.overall_accuracy_ci[1], 4),
                    round(s.forgetting, 4), round(s.forgetting_ci[0], 4), round(s.forgetting_ci[1], 4),
                    round(s.plasticity, 4), round(s.plasticity_ci[0], 4), round(s.plasticity_ci[1], 4),
                    round(s.composite, 4), s.n_tasks, s.n_episodes,
                    "" if h is None else round(h.accuracy, 4),
                    "" if h is None else round(h.accuracy_ci[0], 4),
                    "" if h is None else round(h.accuracy_ci[1], 4),
                    round(s.elapsed_s, 2), "",
                ])
        artifacts["summary_csv"] = str(csv_path)
        save_json(calibration, run_root / "calibration.json")
        save_json(
            {"comparisons": [r.to_dict() for r in comparisons], "gate_necessity": gate},
            run_root / "comparisons.json",
        )
        artifacts["comparisons"] = str(run_root / "comparisons.json")
        return artifacts


# ======================================================================================
# Markdown report
# ======================================================================================
def _fmt(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}"


def _external_section(result: BenchmarkResult) -> str:
    if not result.external_not_run:
        return (
            "_No external method was requested in this invocation. The manifests for "
            "CLARE / DMPEL / SkillsCrafter / sequential LoRA / LeRobot SmolVLA are shipped "
            "in `fable/bench/external.py`; they are all `external-not-run`._"
        )
    lines = [
        "| method | paper | code | why not run |",
        "| --- | --- | --- | --- |",
    ]
    for name, manifest in result.external_not_run.items():
        paper = f"[paper]({manifest.paper_url})" if manifest.paper_url else "—"
        code = f"[code]({manifest.code_url})" if manifest.code_url else "—"
        lines.append(f"| `{name}` | {paper} | {code} | {manifest.protocol_note} |")
    lines.append("")
    lines.append(
        "These rows are **not results**. They are recorded so the comparison is explicit and "
        "cannot be quietly dropped from a paper table."
    )
    return "\n".join(lines)


def build_report(result: BenchmarkResult, suite: BenchmarkSuite) -> str:
    """Render the CI-first markdown report (the artifact a reader should trust)."""
    protocol = result.protocol
    n_tasks = len(suite.tasks)
    lines: List[str] = []
    lines.append(f"# Benchmark report: `{suite.name}`")
    lines.append("")
    lines.append(
        f"Mode: **{'quick (pipeline validation)' if result.quick else 'full protocol'}**, "
        f"methods: {', '.join('`' + m + '`' for m in result.methods)}, seeds: "
        f"{', '.join(str(s) for s in result.seeds)}, wall time {result.elapsed_s:.1f}s."
    )
    lines.append("")
    lines.append("## Protocol")
    lines.append("")
    lines.append("```")
    lines.append(protocol.describe(n_tasks=n_tasks))
    lines.append("```")
    lines.append("")
    lines.append(
        "**Rules this report follows:** every number carries its episode count and a 95% CI; "
        "methods are only compared when their protocols match; a difference the protocol cannot "
        "resolve is printed as *inconclusive*, never ranked."
    )
    lines.append("")

    # -- headline table ----------------------------------------------------------------
    lines.append("## Headline (stream tasks, final stage)")
    lines.append("")
    lines.append("| method | ACC [95% CI] | forgetting [95% CI] | plasticity | composite | budget | time |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for method in result.methods:
        lines.append(result.summaries[method].to_markdown())
    lines.append("")
    lines.append(
        "ACC = mean closed-loop success on every stream task after the final task; "
        "forgetting = mean over tasks of `max_t acc(t) - acc(final)`; "
        "plasticity = mean success on each task right after learning it; "
        "composite = ACC x (1 - forgetting). CIs: episode bootstrap for accuracy/plasticity, "
        "episode-resampled stage statistic for forgetting (seed-paired within method)."
    )
    lines.append("")

    # -- per-family table ---------------------------------------------------------------
    observed = set()
    for summary in result.summaries.values():
        observed.update(summary.stage_episodes)
    families = [f.name for f in suite.families if any(t.name in observed for t in f.tasks)]
    if families:
        lines.append("## Per-family success (95% CI)")
        lines.append("")
        header = "| method | " + " | ".join(families) + " | heldout |"
        lines.append(header)
        lines.append("| --- | " + " | ".join("---" for _ in families) + " | --- |")
        for method in result.methods:
            summary = result.summaries[method]
            if summary.status != "run":
                lines.append(f"| `{method}` | " + " | ".join("not run" for _ in families) + " | not run |")
                continue
            cells = []
            for family in families:
                fam = summary.per_family.get(family)
                cells.append(
                    "—" if fam is None
                    else f"{fam.accuracy:.3f} [{fam.accuracy_ci[0]:.3f}, {fam.accuracy_ci[1]:.3f}]"
                )
            held = summary.heldout
            cells.append(
                "—" if held is None
                else f"{held.accuracy:.3f} [{held.accuracy_ci[0]:.3f}, {held.accuracy_ci[1]:.3f}]"
            )
            lines.append(f"| `{method}` | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append(
            "`heldout` is evaluated only after the final stream task on compositional tasks that "
            "were never trained on (forward transfer, not retained knowledge)."
        )
        lines.append("")

    # -- gate necessity -----------------------------------------------------------------
    gate = result.gate_necessity
    lines.append("## Does the gate pay for itself? (sequential LoRA vs gated FABLE)")
    lines.append("")
    lines.append(f"**Verdict: `{gate.get('verdict', 'not_applicable')}`** — {gate.get('explanation', '')}")
    lines.append("")
    criteria = gate.get("criteria") or {}
    lines.append("Pre-registered criteria: " + ", ".join(f"`{k}={v}`" for k, v in criteria.items()) + ".")
    lines.append("")
    relevant = [
        row for row in result.comparisons
        if gate.get("treatment") and gate.get("reference")
        and row.method == gate["treatment"] and row.reference == gate["reference"]
    ]
    if relevant:
        lines.append("| comparison | metric | delta | 95% CI | Holm p | verdict | pairs |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in relevant:
            lines.append(row.to_markdown())
        lines.append("")
    else:
        lines.append("_No paired comparison between the treatment and the sequential-LoRA reference "
                     "was available (one of them was not run here)._")
        lines.append("")

    # -- episode budget -----------------------------------------------------------------
    budget = gate.get("episode_budget") or {}
    lines.append("## Episode budget for the observed effect")
    lines.append("")
    if budget:
        lines.append(
            f"- observed ACC difference: `{_fmt(budget.get('observed_acc_delta'))}`\n"
            f"- episodes per method needed to resolve it at {int(protocol.power * 100)}% power "
            f"(two-proportion normal approximation): "
            f"`{budget.get('required_episodes_per_method')}`\n"
            f"- episodes per method actually run: `{budget.get('current_episodes_per_method')}`\n"
            f"- smallest detectable difference at the current budget (p=0.5): "
            f"`{budget.get('min_detectable_effect_at_current_n')}`\n"
            f"- adequate: `{budget.get('adequate')}`"
        )
    else:
        lines.append("_Not applicable: no treatment/reference pair was run._")
    lines.append("")
    lines.append(
        "The two-proportion approximation ignores continuity correction and assumes independent "
        "episodes; it is a planning aid. Exact statements always come from the bootstrap CIs above."
    )
    lines.append("")

    # -- per-task -----------------------------------------------------------------------
    lines.append("## Per-task results")
    lines.append("")
    lines.append("| method | task | family | success [95% CI] | forgetting | episodes |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for method in result.methods:
        summary = result.summaries[method]
        if summary.status != "run":
            continue
        for row in summary.per_task:
            lines.append(
                f"| `{method}` | `{row['task']}` | {row['family']} | "
                f"{row['final_success']:.3f} [{row['ci_lo']:.3f}, {row['ci_hi']:.3f}] | "
                f"{_fmt(row['forgetting'])} | {row['n_episodes']} |"
            )
    lines.append("")

    # -- calibration -------------------------------------------------------------------
    lines.append("## Judge sanity: scripted expert success")
    lines.append("")
    if result.calibration:
        lines.append("| task | family | expert success |")
        lines.append("| --- | --- | --- |")
        for task, row in result.calibration.items():
            lines.append(f"| `{task}` | {row.get('family', '')} | {row.get('expert_success', 0.0):.3f} |")
        lines.append("")
        lines.append(
            "A task below 0.8 means the *family is mis-specified* (the expert cannot solve it), not "
            "that a method is bad; such a task invalidates its family for this run."
        )
    else:
        lines.append("_Calibration did not run._")
    lines.append("")

    # -- external ----------------------------------------------------------------------
    lines.append("## External methods (comparison expressed, not fabricated)")
    lines.append("")
    lines.append(_external_section(result))
    lines.append("")

    # -- honesty section ----------------------------------------------------------------
    lines.append("## What this does NOT show")
    lines.append("")
    lines.extend(
        [
            "- **It is not a claim about method quality beyond the stated protocol.** "
            "If this is a quick run (episodes/task below 10, tiny backbone, 1-2 epochs), the "
            "protocol validates the pipeline only; it cannot resolve method differences.",
            "- **It is not a real-robot result.** Everything here runs on the NumPy tabletop "
            "proxy: a 2-D contact toy with a scripted expert. `benchmarks/openarm_suite.yaml` "
            "describes the same conflict axes for the physical OpenArm cell but was *not run*; "
            "no real-robot numbers are claimed.",
            "- **Absolute success rates are not comparable to the literature.** The backbone is "
            "a small MiniVLA proxy, the simulator is a proxy, and the episode budget differs from "
            "any published result. Only protocol-matched comparisons *within this report* are "
            "meaningful.",
            "- **The goal/sequence ambiguity is a proxy.** It is exact in rendering and in the "
            "success predicate (verified by tests), but the observation model is a 64-96 px "
            "procedural image, not a real camera; a real sink vs table is harder in ways this "
            "cannot capture.",
            "- **The distractor objects are rendered-only.** They are stationary scene content; "
            "the family measures salience robustness, not multi-object manipulation.",
            "- **Non-significance is not equivalence.** An `inconclusive` row means this budget "
            "could not separate the methods, not that they are the same.",
        ]
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    mode = "--quick" if result.quick else ""
    lines.append(
        f"python3 -m fable.bench.runner {mode} --suite {suite.name} "
        f"--methods {','.join(result.methods)} --out {Path(result.artifacts.get('summary_csv', 'results/bench')).parent}"
    )
    lines.append("# tests: python3 -m pytest tests/test_bench_*.py -q")
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


# ======================================================================================
# CLI
# ======================================================================================
def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m fable.bench.runner",
        description="Run the FABLE semantic-conflict benchmark with CIs and honest comparisons.",
    )
    parser.add_argument("--suite", default="semantic_conflict",
                        help="built-in suite name or path to a YAML suite spec")
    parser.add_argument("--out", default="results/bench", help="artifact root")
    parser.add_argument("--methods", default="fixed_lora_16,fable",
                        help="comma-separated method names (registry or external manifest names)")
    parser.add_argument("--quick", action="store_true", help="tiny but real configuration")
    parser.add_argument("--episodes", type=int, default=None, help="episodes per task per seed")
    parser.add_argument("--seeds", default=None, help="comma-separated seeds, e.g. 0,1,2")
    parser.add_argument("--families", default=None, help="comma-separated family subset")
    parser.add_argument("--tasks-per-family", type=int, default=None)
    parser.add_argument("--device", default=None, help="cpu|cuda|mps|auto")
    parser.add_argument("--set", dest="overrides", nargs="*", default=[],
                        help="extra dotted config overrides")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    logger = get_logger("fable.bench", level=40 if args.quiet else 20)
    if args.suite.endswith((".yaml", ".yml")):
        suite = load_suite(args.suite)
    else:
        suite = build_suite(args.suite)
    if args.families or args.tasks_per_family:
        families = [f.strip() for f in args.families.split(",")] if args.families else None
        suite = suite.subset(families=families, tasks_per_family=args.tasks_per_family)
    quick = bool(args.quick)
    if quick:
        protocol = EvalProtocol.quick_preset(episodes_per_task=int(args.episodes or 6))
    else:
        protocol = EvalProtocol.rigorous_preset(episodes_per_task=int(args.episodes or 24))
    if args.seeds:
        seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
        protocol = EvalProtocol(
            **{**protocol.__dict__, "seeds": seeds, "rigorous": protocol.rigorous, "name": protocol.name}
        )
    protocol.validate()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    runner = BenchmarkRunner(
        output_root=args.out, device=args.device, logger=logger, quiet=args.quiet
    )
    result = runner.run(
        methods, suite, protocol, experiment_overrides=list(args.overrides), quick=quick
    )
    print()
    print("=" * 100)
    print(protocol.describe(n_tasks=len(suite.tasks)))
    print("=" * 100)
    for method in result.methods:
        print(result.summaries[method].to_markdown())
    print("=" * 100)
    print(f"gate necessity: {result.gate_necessity.get('verdict')} -- "
          f"{result.gate_necessity.get('explanation')}")
    budget = result.gate_necessity.get("episode_budget") or {}
    if budget:
        print(
            "episode budget: observed ACC delta "
            f"{budget.get('observed_acc_delta')}; need "
            f"{budget.get('required_episodes_per_method')} episodes/method at "
            f"{int(protocol.power * 100)}% power; ran "
            f"{budget.get('current_episodes_per_method')} (adequate={budget.get('adequate')}); "
            f"smallest detectable effect at current n: "
            f"{budget.get('min_detectable_effect_at_current_n')}"
        )
    print("calibration (scripted expert): " + ", ".join(
        f"{name}={row['expert_success']:.2f}" for name, row in list(result.calibration.items())[:6]
    ))
    print(f"artifacts: {result.artifacts.get('report')}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
