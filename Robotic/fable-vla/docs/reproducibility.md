# Reproducibility

Everything reported in the README comes from artifacts produced by the commands below.
No dataset download, no model download, no simulator binary: the stream is generated
procedurally and the backbone is trained locally.

## Environment

| item | value used for the reference numbers |
|------|--------------------------------------|
| OS | macOS 26 (Apple Silicon, arm64) |
| Python | 3.13 |
| PyTorch | 2.15 (MPS backend) |
| NumPy | 2.5 |
| device | Apple MPS; CUDA and CPU follow the same code path |

CPU-only reproduction works; expect roughly 3-5x the wall-clock times below.
A CUDA GPU only changes `--device cuda`.

```bash
python -m pip install -e ".[dev]"     # installs torch, numpy, matplotlib, pyyaml, tqdm, pytest
```

## One-command quickstart

```bash
bash scripts/quickstart.sh
# or
python -m fable pretrain --config configs/quickstart.yaml
python -m fable run      --config configs/quickstart.yaml
python -m fable report   --runs results/quickstart --out results/quickstart/figures
```

Runtime on MPS: pretraining ~2-4 min (8 behaviour-cloning epochs + 3 DAgger rounds), one
FABLE run ~1-4 min depending on machine load, report ~2 s. Artifacts:

```
results/quickstart/
├── config.json          # the exact config of the run (re-runnable)
├── results.json         # metrics, success matrix, per-task report, theory check
├── acc_matrix.csv       # T x T closed-loop success
├── mse_matrix.csv       # T x T supervised loss
├── ledger.json          # per-task budgets, moments, reference weights
├── scheduler.json       # counters, final rank, trace tail
├── adapter.json         # rank caps, effective delta ranks, adapter memory
├── trace.jsonl          # one line per optimiser step (audit trail)
└── final_adapter.pt     # the adapted decoder
```

## Full benchmark (all tables and figures in the README)

```bash
bash scripts/run_benchmark.sh
# equivalent to
python scripts/run_benchmark.py --config configs/quickstart.yaml --out results/benchmark
```

This runs, in order:

1. backbone pretraining + DAgger (once, checkpointed to `results/benchmark/checkpoints/`),
2. 10 methods/ablations (`sweep.json`),
3. a `budget_frac` sweep for FABLE over `{2, 5, 10, 20, 40, 80}`,
4. `validate-theory` (Theorems 1-3 on a 3-task calibration stream),
5. the markdown report and all figures.

Wall-clock on MPS: ~20-30 min (the gate, the per-task DAgger pass and five evaluation
sweeps dominate). On CPU: roughly 3x that.

## Theory validation

```bash
python -m fable validate-theory --config configs/quickstart.yaml --out results/theory
```

Writes `results/theory/theory.json`, `summary.json` and `fig_theory.png`. The summary
contains three booleans that CI also asserts:

```json
{
  "rank_bound_is_upper_bound": true,
  "rank_bound_monotone": true,
  "sketch_bound_valid": true
}
```

plus `max_abs_identity_error`, the largest gap between the ledger's prediction and the
held-out loss change across the calibration stream.

## Seeds and determinism

* One seed governs the task stream, the expert data, the pretraining, the policy and the
  evaluation initial states (`ExperimentConfig.seed`, default `0`).
* `data_seed` (default `1234`) governs the demonstration sets separately, so changing the
  learning seed does not silently change the data.
* Evaluation initial states are fixed per task (`seed = 10_000 + 97 * task`), so every
  method is scored on identical episodes.
* `train.deterministic: true` sets CuDNN deterministic mode and the CuBLAS workspace
  config. On MPS some kernels are non-deterministic; runs are reproducible in the
  aggregate (metrics within ±0.03) but not bit-exact.

## Test suite

```bash
python -m pytest tests/ -q            # 63 tests, ~35 s
python -m fable smoke                 # ~60 s end-to-end CI run
```

The suite includes the algebraic checks of Theorems 1-3 (`tests/test_theory.py`), the
sketch/principal-angle geometry (`tests/test_subspace.py`), the ledger/gate/anchor
(`tests/test_scheduler.py`), the adapter rank machinery (`tests/test_lora.py`), the data
layer including "the scripted expert must solve every task" (`tests/test_data.py`), the
metrics (`tests/test_metrics.py`), config loading (`tests/test_config.py`) and a tiny but
complete continual run (`tests/test_e2e.py`).

## Hardware variability

`peak_memory_mb` is measured with the platform's own allocator counter:

* CUDA: `torch.cuda.max_memory_allocated` (exact),
* MPS: `torch.mps.current_allocated_memory` sampled at every step (slight under-count),
* CPU: process RSS peak (includes the interpreter, so it is dominated by the runtime).

Numbers are therefore comparable *within* a platform, which is how the tables are
reported. The 8 GiB analysis in `docs/architecture.md` uses the analytic footprint
(`4 m d` per adapter, `8 d²` per task summary) rather than the platform counters.

## Known sources of run-to-run variation

1. **Pretraining quality.** The frozen backbone determines how much plasticity each task
   needs. Two pretraining runs with different seeds give success rates that differ by a
   few points; the *relative* ordering of FABLE and the baselines is stable.
2. **Finite-sample moments.** With the default `n = 512` demonstrations and `d = 129`
   features, the ledger's prediction of the held-out loss change has an error of order
   `1e-2` in loss units (reported per run as `theory_check`).
3. **Closed-loop noise.** 12 evaluation episodes per task means a standard error of about
   `0.13` on a success rate near `0.5`. Use `--set eval.episodes=48` for tighter numbers.
