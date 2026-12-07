# Contributing

Thanks for taking a look. This repository is a research artifact, so the most
valuable contributions are **reproductions** and **stress tests of the theory**.

## Before you open a PR

```bash
pip install -e ".[dev]"
pytest -q          # must pass
make preview       # renders results/preview.png, a 20-second sanity check
```

## What is most useful

- **A failed reproduction.** Open an issue with the config, the commit hash and
  the full log. Failing to reproduce is more informative than a passing run.
- **A new embodiment.** Add a `SerialArm` in `sim/embodiments.py` and a test;
  the theory code is morphology-agnostic.
- **A tighter theorem.** If you can remove an assumption in
  `docs/THEORY.md`, the proof and the numerical check in
  `tests/test_theory.py` should change together.
- **A real VLA integration.** `docs/INTEGRATION.md` has the recipe; a validated
  OpenVLA/PaliGemma run would be the single most valuable addition.

## Style

- `ruff` line length 100, type hints on public functions, no new hard
  dependencies (NumPy / PyTorch / PyYAML / matplotlib only).
- Every claim in a doc should point at a script, a test or a generated file.
- Do not hand-edit `results/REPORT.md`; regenerate it.
