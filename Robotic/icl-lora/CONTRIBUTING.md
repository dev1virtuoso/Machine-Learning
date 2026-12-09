# Contributing

Thanks for taking the translation layer seriously. The project is intentionally
small and auditable; please keep it that way.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
icl-lora verify
```

## What we look for

- **Math changes come with a test.** If you change the RRR projection, the
  ridge solve, or the factorisation, add a property test that would fail on the
  old code.
- **Benchmarks are generated, never hand-edited.** If you change an experiment,
  rerun `python -m icl_lora.cli benchmark` and commit the regenerated
  `results/` artifacts along with the code change.
- **Claims match evidence.** The README's "what is verified" section should
  only contain statements backed by a test or a benchmark artifact. If a result
  is perception-limited, say so.
- **Keep the dependencies light.** NumPy, Torch, Matplotlib, pytest. A real-VLA
  adapter can be an optional extra.

## Style

- Python 3.10+, type hints on public functions.
- `from __future__ import annotations` at the top of modules.
- Dataclasses for configuration and results.
- No silent shape coercion: raise a clear `ValueError` on a bad shape.
- Prefer explicit math over clever one-liners; the code is part of the
  documentation.

## Pull request checklist

- [ ] `pytest -q` passes.
- [ ] `icl-lora verify` passes.
- [ ] `python -m icl_lora.cli benchmark --quick --no-vision` runs.
- [ ] New public behaviour is documented in `README.md` or `docs/`.
- [ ] `results/` is regenerated if an experiment changed.
- [ ] No fabricated numbers, no placeholder tables.

## Reporting a bug

Please include:

- the command you ran;
- the full traceback;
- `python -c "import torch; print(torch.__version__)"`;
- whether the vision cache exists (`artifacts/coord_encoder.pt`).

## Code of conduct

Be precise, be kind, and assume the other person is trying to make the system
more honest.
