# Run artifacts

These files are generated, not hand-edited. The JSON is the source of truth; the Markdown
report is rendered from it and the `_trials.csv` files contain per-trial predictions.

| File | What it is |
|---|---|
| `demo.json` / `demo.md` / `demo_trials.csv` | `frad demo` pipeline fixture on the synthetic backend (50 concepts, 400 clips) |
| `exp1_clap_esc50_20261213_124821_primary.*` | CLAP + ESC-50, 1 distractor, 1250 clips / 50 concepts / 650 test |
| `exp1_clap_esc50_20261213_124821_hard.*` | same fit, 5 distractors |
| `exp1_qwen_esc50-core50map_<timestamp>_primary.*` | Qwen2-Audio on the ESC-50→core50 subset, 1 distractor |
| `exp1_qwen_esc50-core50map_<timestamp>_hard.*` | same fit, 5 distractors |
| `summary_clap_*.json` / `summary_qwen_*.json` | verdicts from both settings of one real run |
| `exp1/`, `run_all/` | scratch outputs from `make exp1` / `make run_all` on the demo corpus |

The numbers and their interpretation are summarised in [`docs/results.md`](../docs/results.md).
Hardware: Apple M2 Max, 64 GB, macOS 27.2.1, Python 3.12.11. Regenerate with the commands in
that document; runs are deterministic for a fixed seed and dataset, apart from floating-point
non-determinism in model inference.
