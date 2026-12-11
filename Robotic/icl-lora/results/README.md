# Results

Committed artefacts from the experiment scripts. Everything here is generated;
nothing is hand-edited. See `docs/results.md` for the interpretation and
`docs/experiments.md` for the protocols.

## Planar reference system (original release)

| file | content |
|---|---|
| `arm_tracking.csv`, `demo_scaling.csv`, `rank_sweep.csv`, `rank1_ablation.csv`, `equivalence.csv`, `edge_scaling.csv`, `icl_sweep.csv`, `vision.csv` | planar benchmark tables |
| `fig_*.png` | planar benchmark figures |
| `summary.json` | planar benchmark summary |

Reproduce: `python -m icl_lora.cli benchmark --out results`.

## OpenArm, phase 1

| file | content |
|---|---|
| `openarm/main.csv` | held-out behaviour × adaptation method (7-DOF) |
| `openarm/demo_scaling.csv` | demonstration scaling, analytic vs Adam LoRA |
| `openarm/rank_sweep.csv` | rank sweep: RRR vs spectral vs Adam |
| `openarm/equivalence.csv` | regression-level equivalence audit |
| `openarm/gravity_droop.csv`, `openarm/gravity_closed_loop.csv` | gravity-compensation ablation |
| `openarm/parity.csv` | torque vs vendor position loop, 100/200 Hz |
| `openarm/versions.csv` | OpenArm v1 vs v2 |
| `openarm/edge.csv` | adapter size / adaptation time / inference latency |
| `openarm/fig_*.png`, `openarm/render_frames.npz` | figures and MuJoCo frames |
| `openarm/summary.json` | configuration, aggregates, figure paths |

Reproduce: `python experiments/run_phase1_openarm.py --out results/openarm`.

## VLA surrogate, phase 2

`vla/` contains the dataset, the pretrained model, the per-run adaptation table
(`adapt.csv`), loss curves (`adapt_curves.json`), the aggregate
(`summary.json`), and the figures.

Reproduce: `python experiments/run_phase2_vla.py --out results/vla`.

## Deployment runs

`deploy/` contains mock and MuJoCo deployment runs (`run_*/episode.npz`,
`run_*/run.json`) and the commissioning record (`calibration/calibration.json`).
These are simulation/dry-run artefacts; see `docs/verification.md` for what has
and has not been run on hardware.
