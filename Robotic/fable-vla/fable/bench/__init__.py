"""FABLE semantic-conflict benchmark subsystem (v0.2 evaluation methodology).

Public API::

    from fable.bench import build_suite, EvalProtocol, BenchmarkRunner, compare

    suite = build_suite("semantic_conflict")
    protocol = EvalProtocol.rigorous_preset()
    runner = BenchmarkRunner()
    result = runner.run(["fixed_lora_16", "fable"], suite, protocol, quick=True)

The module is organised by concern:

* :mod:`fable.bench.protocol` -- Wilson/bootstrap CIs, paired tests, Holm
  correction, power analysis, :class:`EvalProtocol`, :class:`MethodSummary`,
  :func:`compare`.
* :mod:`fable.bench.families` -- the semantic-conflict task suite and the
  simulator extension that makes goal/sequence conflicts expressible without
  forking the stock NumPy simulator.
* :mod:`fable.bench.runner` -- runs methods x suite with the protocol, writes
  reproducible artifacts and the honest report.
* :mod:`fable.bench.external` -- the external-method contract, manifests for
  CLARE / DMPEL / SkillsCrafter / sequential LoRA / LeRobot SmolVLA and the
  :class:`NotRunError` stub so the harness can express comparisons it cannot run.
"""

from __future__ import annotations

from .external import (  # noqa: F401
    BUILTIN_MANIFESTS,
    ExternalManifest,
    ExternalMethod,
    ExternalMethodStub,
    NotRunError,
    as_method,
    builtin_manifests,
    load_manifests,
    register_external,
    validate_manifest,
)
from .families import (  # noqa: F401
    SUITE_NAME,
    BenchmarkSuite,
    ConflictFamily,
    DualObjectTabletopSim,
    DualSimState,
    SemanticTaskSpec,
    build_suite,
    calibrate_suite,
    load_suite,
    render_observation,
    save_suite,
    semantic_benchmark_mode,
)
from .protocol import (  # noqa: F401
    ComparisonRow,
    EvalProtocol,
    FamilySummary,
    MethodSummary,
    bootstrap_ci,
    compare,
    forgetting_ci,
    holm_adjust,
    min_detectable_effect,
    paired_bootstrap_ci,
    paired_bootstrap_test,
    protocol_signature,
    required_episodes,
    wilson_interval,
)
from .runner import (  # noqa: F401
    BenchmarkResult,
    BenchmarkRunner,
    default_experiment_overrides,
    quick_experiment_overrides,
)

__all__ = [
    # protocol
    "EvalProtocol",
    "MethodSummary",
    "FamilySummary",
    "ComparisonRow",
    "wilson_interval",
    "bootstrap_ci",
    "paired_bootstrap_ci",
    "paired_bootstrap_test",
    "forgetting_ci",
    "holm_adjust",
    "required_episodes",
    "min_detectable_effect",
    "compare",
    "protocol_signature",
    # families
    "SUITE_NAME",
    "SemanticTaskSpec",
    "ConflictFamily",
    "BenchmarkSuite",
    "build_suite",
    "load_suite",
    "save_suite",
    "calibrate_suite",
    "semantic_benchmark_mode",
    "render_observation",
    "DualObjectTabletopSim",
    "DualSimState",
    # runner
    "BenchmarkRunner",
    "BenchmarkResult",
    "quick_experiment_overrides",
    "default_experiment_overrides",
    # external
    "ExternalMethod",
    "ExternalManifest",
    "ExternalMethodStub",
    "NotRunError",
    "as_method",
    "register_external",
    "load_manifests",
    "validate_manifest",
    "builtin_manifests",
    "BUILTIN_MANIFESTS",
]
