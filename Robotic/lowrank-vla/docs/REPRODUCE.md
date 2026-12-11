# Reproducing the results

Everything below runs on a laptop CPU (Apple M2 tested). The OpenArm digital
twin needs the official `openarm-mujoco` + `mujoco` packages; there is no GPU,
no dataset download and no robot required.

## 1. Environment

```bash
git clone <repo-url> lowrank-vla && cd lowrank-vla
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,openarm]"       # core + OpenArm v2 digital twin + tests
```

Python ≥ 3.10 and PyTorch ≥ 2.1 are required. CUDA / MPS / CPU are selected
automatically; force one with `--set device=cpu`. Native OpenGL rendering is
used when available and falls back to a NumPy projector (`render_backend` is
recorded in every run).

## 2. Verify the machine

```bash
pytest -q                        # unit + OpenArm + deployment tests (≈ 2 min)
lvla openarm-check --out results/openarm_check --episodes 8
```

`openarm-check` validates the installed MJCF, the grasp-point Jacobian against
finite differences, the expert, the Cell camera and the observation crop. Do not
run the long experiments if any check is false.

## 3. One-command reproduction

```bash
make quickstart     # fast config (64 px): ≈ 15-25 min
make reproduce      # scientific config (96 px): ≈ 1.5-3 h, resumable
```

`make quickstart` runs the OpenArm check, source pre-training, the `rho`
diagnostic, the analytic projection baseline, the diagnostic-selected frontier
and the analysis, writing `results/quick/REPORT.md` plus figures.

`make reproduce` is the long, scientific configuration
(`configs/openarm_cell.yaml`). Every stage is resumable.

### Full pose-path pipeline

```bash
# 1. 6-DoF source arm pre-training
lvla pretrain --config configs/openarm_cell.yaml --out runs/openarm_pose/pretrain

# 2. rho diagnostic on the OpenArm twin + cross-embodiment comparison
lvla diagnose --config configs/openarm_cell.yaml \
  --ckpt runs/openarm_pose/pretrain/best.pt --out results

# 3. zero-learning analytic projection baseline (S6 and OpenArm, ranks 6/7)
lvla baseline --config configs/openarm_cell.yaml \
  --out results/baseline.json --arms S6,OPENARM

# 4. diagnostic-selected frontier (four cells, resumable)
lvla sweep --config configs/openarm_cell.yaml \
  --ckpt runs/openarm_pose/pretrain/best.pt --out runs/openarm_pose/sweep

# 5. figures + generated report
lvla analyze --config configs/openarm_cell.yaml \
  --sweep runs/openarm_pose/sweep --ckpt runs/openarm_pose/pretrain/best.pt --out results
```

### Vision-only path (deployable setting)

```bash
lvla pretrain --config configs/openarm_cell_vision.yaml --out runs/openarm_vision/pretrain
lvla diagnose --config configs/openarm_cell_vision.yaml \
  --ckpt runs/openarm_vision/pretrain/best.pt --out results/vision
lvla sweep --config configs/openarm_cell_vision.yaml \
  --ckpt runs/openarm_vision/pretrain/best.pt --out runs/openarm_vision/sweep
lvla analyze --config configs/openarm_cell_vision.yaml \
  --sweep runs/openarm_vision/sweep --ckpt runs/openarm_vision/pretrain/best.pt --out results/vision

# visual-domain ablation: unfreeze the trunk (outside the linear theorem)
lvla adapt --config configs/openarm_cell_vision.yaml \
  --ckpt runs/openarm_vision/pretrain/best.pt --rp 6 --rl 8 --scope full \
  --out runs/openarm_vision/full
```

### Deployment bundle

```bash
lvla export --config configs/openarm_cell_vision.yaml \
  --ckpt runs/openarm_vision/pretrain/best.pt --rp 6 --rl 8 \
  --out runs/openarm_vision/bundle
lvla deploy-selftest --bundle runs/openarm_vision/bundle --steps 120
```

## 4. Overrides and grids

Any config field can be overridden without editing YAML:

```bash
lvla sweep --ckpt runs/openarm_pose/pretrain/best.pt --out runs/openarm_pose/sweep \
  --cells "0,0;2,8;4,8;6,4" --seeds 0,1,2

lvla sweep --ckpt runs/openarm_pose/pretrain/best.pt --out runs/openarm_pose/grid \
  --rp 0,2,4,6 --rl 0,4,8 --set sweep.epochs=12

lvla openarm-check --set openarm.render=numpy      # force the software renderer
lvla openarm-check --set openarm.control_mode=effort   # torque-controlled twin
```

## 5. What you should see

| Artefact | Content |
|---|---|
| `runs/openarm_pose/pretrain/best.pt` | frozen trunk + `W_c` + source projection |
| `runs/openarm_pose/pretrain/metrics.json` | pre-training curves, source success, oracle |
| `results/theory.json` | spectra, `rho`, bounds, floors, grid recommendation |
| `results/theory_compare.json` | `rho` on S6 vs OpenArm with the same frozen trunk |
| `results/baseline.json` | expert oracle + analytic projection baselines |
| `runs/openarm_pose/sweep/sweep.csv` | one row per cell with success, RMSE, params |
| `results/REPORT.md` | generated tables + figures |
| `results/fig_*.png` | frontier, rank budget, minimal LoRA, spectra, Pareto, comparison |
| `results/vision/REPORT.md` | vision-only report incl. the full-trunk ablation |
| `runs/openarm_vision/bundle/` | TorchScript + manifest + deploy.yaml |

## 6. Determinism and caching

- All seeds are fixed in the configuration. Re-running a sweep cell reuses
  `runs/.../rpX_rlY/metrics.json`; `--no-resume` forces a re-run.
- Goals and demonstrations are cached under `data/`. Deleting `data/` is safe
  and forces regeneration. Cache names include the arm, image size,
  `use_target_pose`, domain-randomisation flag, goal height and episode count,
  so a configuration change never silently reuses stale data.
- MPS is ~3× faster than CPU per training step. On CUDA use
  `--set device=cuda`.
- The MuJoCo renderer can be forced with `--set openarm.render=numpy` for CI or
  headless servers; results record which backend was used.

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `pip install` cannot find `openarm_mujoco` | install the extra: `pip install -e ".[openarm]"` |
| `native MuJoCo renderer unavailable` | no GL context; use `--set openarm.render=numpy` |
| `only found N/M feasible goals` | the sampling box is too wide for the arm; shrink `openarm.crop` or use the shipped goal cache |
| OpenArm expert success drops | check `openarm-check`; usually goal height or init jitter |
| success stays at 0 | check the RMSE panel; if flat, the trunk did not learn to localise (more `pretrain.epochs`, or use the vision `full` ablation) |
| sweep takes hours | each cell is independent and resumable; use `--cells` to run a subset |
| macOS `-x86_64` / GL errors | use `--set openarm.render=numpy`; the physics and the rest of the pipeline are unaffected |
