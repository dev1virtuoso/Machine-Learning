## What changed

<!-- One paragraph. Link the issue if there is one. -->

## Which claim does this affect?

- [ ] Theory / certificate (docs/THEORY.md, docs/CERTIFICATE.md)
- [ ] Runtime / control path (docs/ARCHITECTURE.md, docs/LATENCY.md)
- [ ] Robot / safety (docs/OPENARM.md, docs/SAFETY.md)
- [ ] Evaluation (docs/EVALUATION.md, benchmarks/)
- [ ] Docs only

## Evidence

<!-- Paste the commands you ran and their output. A claim without a command is a rumour. -->

```
python -m pytest tests/ -q
```

## Checklist

- [ ] Tests added or updated for the new behaviour
- [ ] No new dependency (or it is optional and imported lazily)
- [ ] Docs updated where the claim changed
- [ ] `ruff check fable tests scripts` passes
- [ ] If this touches the control path: no blocking I/O, no allocation in the tick
- [ ] If this touches safety: docs/SAFETY.md updated and failure mode documented
- [ ] If this reports a number: the run directory / command is included
