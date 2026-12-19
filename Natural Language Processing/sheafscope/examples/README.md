# SheafScope examples

Four small, runnable scripts. Three of them use the deterministic `synthetic`
backend, so they need nothing beyond `numpy` — no model download and no GPU.

> **The synthetic backend is not a semantic model.** It maps text to
> pseudo-random vectors by hashing. It exercises the whole pipeline
> (views → probes → sheaves → spectrum → score → report) reproducibly, but its
> scores say nothing about language-model coherence. Install the `hf` extra and
> pass `--backend hf --model Qwen/Qwen2.5-0.5B-Instruct` (or similar) to run any
> of them against a real model.

Run everything from the repository root:

```bash
# optional but recommended
.venv/bin/python -m pip install -e ".[hf,server]"
```

The scripts add the repository root to `sys.path`, so they also work before
`pip install` — useful in a fresh checkout.

## `quickstart.py`

Analyse one `(prompt, response)` trace, print `report.explain()`, and dump the
full JSON report.

```bash
.venv/bin/python examples/quickstart.py
```

Writes `examples/out/quickstart_report.json`.

## `detect_batch.py`

Read a JSONL file of `{"prompt", "response", "context"?}` records and print a
table of levels, scores and localised failures. Exit status is CI-friendly:
`1` if any trace is judged `incoherent`, `0` otherwise, `2` for bad input.

```bash
.venv/bin/python examples/detect_batch.py
.venv/bin/python examples/detect_batch.py --input my_traces.jsonl --json
.venv/bin/python examples/detect_batch.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct \
    --calibration calibration.json
```

The bundled `examples/traces.jsonl` has four traces, including a
self-contradicting one. With the synthetic backend the contradiction shows up
only as a modest raise (`watch`) — that is the expected, honest result for a
backend without semantics; with a real model and a fitted calibrator the same
kind of trace is what the claim layer is designed to catch.

## `calibrate_then_detect.py`

Build a coherent calibration set from the bundled
`sheafscope/data/seed_corpus.json`, fit a split-conformal calibrator, save it to
`examples/out/calibration.json`, then analyse a suspicious trace with the
calibrator attached. Prints the raw score, the calibrated score and the
conformal p-value.

```bash
.venv/bin/python examples/calibrate_then_detect.py
```

This is the workflow to copy into production: **fit the calibrator on
known-coherent traffic from the same model, version the artefact, apply it at
detection time.** Without it, scores are raw and model-specific.

## `guard_proxy_client.py`

Talks to a *running* guard server — it starts nothing. It exercises the direct
analysis endpoint and the OpenAI-compatible endpoint, which returns an
`x_sheafscope` block with the guard verdict.

```bash
# terminal 1
SHEAFSCOPE_BACKEND=synthetic .venv/bin/python -m sheafscope serve --port 8123

# terminal 2
.venv/bin/python examples/guard_proxy_client.py --port 8123
```

If the server is not reachable the script exits `2` and prints the command to
start it.

## Output directory

`examples/out/` is where the examples write their artefacts. The repository's
root `.gitignore` ignores `out/` directories, so treat the contents as scratch
output, not as shipped data. `.gitkeep` exists so the directory is present in a
fresh checkout; if you change the ignore rules, keep that file tracked.
