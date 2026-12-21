# Artifacts

This directory holds the outputs of the simulation, training, and evaluation
pipeline. Some files are committed because they are small and document the
reported results; the large, regenerable outputs are ignored by Git.

## Committed

| Path | Contents |
|---|---|
| `results/*.json` | Evaluation results for every variant (`results.json` is the combined file) |
| `figures/*.png` | Figures used by [`docs/RESULTS.md`](../docs/RESULTS.md) and the README |
| `sim/sim_check.json` | Force-tracking validation |
| `scene/preview.png` | Rendered preview of the composed MuJoCo scene |
| `synthetic/recovery.json` | Synthetic identifiability check |
| `demo/*.json` | Live-demo summaries (episodes, R², MAE, per-setpoint error) |

## Not committed (regenerate locally)

| Path | Contents | How to regenerate |
|---|---|---|
| `data/tier1/` | Tier-1 grasp dataset (~80 MB, 24 templates × 8 grip-force setpoints) | `pdl-openarm collect --out artifacts/data/tier1` |
| `runs/demo_<variant>/` | Checkpoints produced by a live training demo | `./demo.sh --mode train` |
| `demo/*.gif` | Recordings of the live demo (a few MB each) | `./demo.sh --headless --episodes 5 --record artifacts/demo/demo.gif` |
| `runs/` | Per-variant checkpoints and training logs (~17 MB) | `pdl-openarm train ...` or `python scripts/run_experiments.py` |
| `logs/` | Raw run logs from the reference experiments | Produced automatically by the scripts |
| `scene/scene.xml` | Dumped scene XML (contains machine-local mesh paths) | `pdl-openarm scene --dump artifacts/scene/scene.xml` |

A full reproduction from a clean checkout:

```bash
python scripts/run_experiments.py
pdl-openarm eval --runs artifacts/runs --out artifacts/results
pdl-openarm report --results artifacts/results --out docs/RESULTS.md
```
