# Contributing

Thanks for helping.  FABLE is a research artifact: correctness of the *certificate*
matters more than benchmark points, so changes that touch `fable/theory/` or
`fable/continual/gated_optim.py` need a test and a short argument in the PR.

## Setup

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/ -q
python -m fable smoke
```

## Ground rules

1. **The gate must stay exact.**  Any change to `RiskLedger.evaluate` must keep
   `tests/test_theory.py::test_theorem1_identity_is_exact` passing at `1e-10`.
2. **A rejected step is a no-op.**  `GatedAdam.step()` may not advance Adam's step
   counter or touch parameters when the gate rejects.
3. **No silent config fallbacks.**  Unknown keys raise; unknown devices raise; a missing
   pretrained checkpoint is *created*, never silently replaced by random weights.
4. **Everything reported must be regenerable from artifacts.**  Figures read
   `results.json` / `trace.jsonl`; never plot from in-memory state.
5. **English in code, docs and commit messages.**

## Adding a baseline

Add an entry to `BASELINES` in `fable/baselines/registry.py`:

```python
"my_regulariser": BaselineSpec(
    name="my_regulariser",
    overrides=["scheduler.enabled=false", "train.regularizer=my_regulariser"],
    family="regularised",
    description="One sentence on what it does.",
),
```

then implement the regulariser as a small class with `update(model, dataset)` and
`penalty(model)` (see `fable/continual/ewc.py`) and wire it in
`fable/continual/stream.py::_build_ewc`.  The comparison is then automatically fair:
every method runs through the same runner, data, seeds and evaluation episodes.

## Adding a task

Append a `TaskSpec` to `STREAM_TASKS` in `fable/data/spec.py`.  `tests/test_data.py`
parametrises over the stream and asserts that the scripted expert solves the new task
with ≥ 90% success -- if it does not, the task is not a valid benchmark.

## Style

* `ruff check fable tests scripts` must pass (line length 110).
* Public functions get type hints and a docstring that says what is *measured*.
* Keep the dependency set small: numpy, torch, matplotlib, pyyaml, tqdm.  No
  simulator, no dataset, no network access at import time.

## Reporting a result

Please include the exact command, the `config.json` of the run, and the seed.  Runs
whose `config.json` cannot be found in the PR are not reproducible by definition.
