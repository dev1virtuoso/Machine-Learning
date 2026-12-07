# Reproducing the results

Everything below runs on a laptop CPU (Apple M2 tested) with no GPU, no MuJoCo
and no dataset download. A full reproduction is four commands.

## 1. Environment

```bash
git clone <repo-url> lowrank-vla && cd lowrank-vla
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python ≥ 3.10 and PyTorch ≥ 2.1 are required. CUDA / MPS / CPU are selected
automatically; force one with `--set device=cpu`.

## 2. Tests (≈ 30 s)

```bash
pytest -q
```

The suite covers finite-difference Jacobian checks, IK, LoRA rank constraints,
every theorem's numerical content, and a one-epoch end-to-end smoke run.

## 3. One-command reproduction (≈ 40 min)

```bash
make quickstart
```

This runs

```bash
lvla pretrain --out runs/pretrain
lvla sweep    --ckpt runs/pretrain/best.pt --out runs/sweep
lvla analyze  --sweep runs/sweep --ckpt runs/pretrain/best.pt --out results
```

and writes `results/REPORT.md` plus six figures.

## 4. Step by step

```bash
# source-embodiment pre-training  (~4 min)
lvla pretrain --out runs/pretrain

# inspect the analytic zero-shot projection
lvla adapt --ckpt runs/pretrain/best.pt --rp 6 --rl 0 --out runs/adapt_rp6_rl0

# a single cell of the frontier
lvla adapt --ckpt runs/pretrain/best.pt --rp 3 --rl 4 --out runs/adapt_rp3_rl4

# the full grid (resume-friendly: existing cells are skipped)
lvla sweep --ckpt runs/pretrain/best.pt --out runs/sweep

# theory estimate only
lvla theory --ckpt runs/pretrain/best.pt --out results/theory.json

# figures + report
lvla analyze --sweep runs/sweep --ckpt runs/pretrain/best.pt --out results
```

Any config field can be overridden without editing YAML:

```bash
lvla sweep --ckpt runs/pretrain/best.pt --out runs/sweep_big \
  --set sweep.rp="[0,2,4,6]" --set sweep.rl="[0,4,8]" --set sweep.epochs=12
```

## 5. What you should see

| Artefact | Content |
|---|---|
| `runs/pretrain/best.pt` | frozen trunk + `W_c` + source projection |
| `runs/pretrain/metrics.json` | pre-training curves, source success, oracle |
| `runs/sweep/sweep.csv` | one row per `(r_p, r_l)` with success and RMSE |
| `results/theory.json` | spectra, bounds, floors |
| `results/REPORT.md` | generated tables + figures |
| `results/fig_*.png` | the six figures used in the README |

## 6. Determinism and caching

- All seeds are fixed (`configs/quick_cpu.yaml`). Re-running a sweep cell
  reuses `runs/sweep/rpX_rlY/metrics.json`; delete the directory to force a
  re-run (`--no-resume` does the same).
- Goals and demonstrations are cached under `data/`. Deleting `data/` is safe
  and forces regeneration (≈ 3 min).
- MPS is ~3× faster than CPU per step for this model. On CUDA, set
  `--set device=cuda`; the 8 GB configuration is in `configs/gpu8gb.yaml`.

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `only found N/M feasible goals` | the sampling box is too wide for the arm; widen `WORKSPACE` or reduce `n_goals` |
| success stays at 0 | check `results/fig_frontier.png` RMSE panel; if RMSE is flat, the trunk did not learn to localise (increase `pretrain.epochs` or data) |
| `py_busy` / MPS OOM | reduce `pretrain.batch_size` to 64 |
| sweep takes hours | reduce the grid; each cell is independent and resumable |
