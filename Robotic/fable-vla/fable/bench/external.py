"""External-method comparison contract.

The FABLE benchmark must be able to *express* comparisons against methods from the
continual-VLA literature (CLARE / DMPEL / SkillsCrafter), against the "is a gate
even needed?" baseline (plain sequential LoRA) and against a LeRobot-style policy
(SmolVLA + LoRA) -- **without inventing numbers**.  This module provides:

* :class:`ExternalMethod` -- the small protocol an external implementation must
  satisfy to be driven by the benchmark harness (prepare/train_task/act +
  checkpointing).  It is a superset of what a real continual-VLA method needs, and
  deliberately minimal: anything richer belongs in the method, not in the harness.
* :class:`ExternalManifest` -- a JSON-serialisable description of a method
  (paper/code links, contact, checkpoint, status, ``protocol_note``).
* :func:`validate_manifest`, :func:`load_manifests`, :func:`register_external`,
  :func:`builtin_manifests`.
* :class:`ExternalMethodStub` / :func:`as_method` -- an object that satisfies the
  protocol but raises :class:`NotRunError` on every call.  The runner can then
  report ``not_run`` with a reason instead of a fabricated score.

A manifest with ``status: "external-not-run"`` is a *claim about the literature*,
not a result.  The benchmark report must list it under "not run" and must not put
its numbers next to ours.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Protocol, runtime_checkable

__all__ = [
    "NotRunError",
    "ExternalMethod",
    "ExternalManifest",
    "ExternalMethodStub",
    "as_method",
    "register_external",
    "REGISTERED_EXTERNALS",
    "load_manifests",
    "validate_manifest",
    "builtin_manifests",
    "write_builtin_manifests",
    "BUILTIN_MANIFESTS",
]

#: Statuses a manifest may declare.
VALID_STATUSES = ("external-not-run", "run", "internal")


class NotRunError(RuntimeError):
    """Raised when an external method that was never run is actually invoked.

    This is the honest failure mode: the harness knows the method exists and how
    it would have to be measured, but did not measure it here.  It must never be
    caught and turned into a number.
    """


# --------------------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------------------
@runtime_checkable
class ExternalMethod(Protocol):
    """What the harness needs from a third-party continual-VLA method.

    Implementations are wrapped by the benchmark's ``external`` runner (planned;
    the interface is stable) so the *policy* and the *adaptation* are both pluggable:

    ``prepare(suite, workdir)``
        Called once per run.  Build the method (load a frozen backbone/checkpoint,
        allocate adapters).  Must be deterministic given the workdir and suite.
    ``train_task(task, dataset)``
        Adapt to one stream task.  ``task`` is a
        :class:`fable.bench.families.SemanticTaskSpec`; ``dataset`` is a
        :class:`fable.data.tasks.TaskDataset` of demonstrations for that task.
        The method must not see future tasks.
    ``act(images, instruction) -> actions``
        Closed-loop policy: ``(B, 3, S, S)`` float images + instruction strings ->
        ``(B, H, 3)`` normalised ``dx, dy, gripper`` actions in ``[-1, 1]``.  This
        is the exact interface the stock :class:`fable.continual.evaluator.Evaluator`
        uses (with a slot instead of a string, which the implementation encapsulates).
    ``state_dict() / load_state_dict(state)``
        Checkpoint the adapted state so a run can be audited/replayed.

    Optional metadata: ``name`` (str) and ``capabilities`` (dict).
    """

    name: str

    def prepare(self, suite: Any, workdir: Path) -> None: ...

    def train_task(self, task: Any, dataset: Any) -> None: ...

    def act(self, images: Any, instruction: Any) -> Any: ...

    def state_dict(self) -> Dict[str, Any]: ...

    def load_state_dict(self, state: Dict[str, Any]) -> None: ...


# --------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------
@dataclass
class ExternalManifest:
    """Everything a reader needs to know about an external comparison point.

    ``protocol_note`` is mandatory and must say *exactly* what would have to be run
    on a common benchmark (task set, episode budget, seeds, observations, action
    space) for the number to be comparable.  An empty note is a validation error:
    it is precisely the honesty escape hatch the v0.1 evaluation lacked.
    """

    name: str
    status: str = "external-not-run"
    paper_url: str = ""
    code_url: str = ""
    contact: str = ""
    checkpoint: str = ""
    reported_on: str = ""
    notes: str = ""
    protocol_note: str = ""
    venue: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ExternalManifest":
        known = {k for k in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in dict(raw).items() if k in known}
        unknown = {k: v for k, v in dict(raw).items() if k not in known}
        manifest = cls(**kwargs)
        if unknown:
            manifest.extra.update(unknown)
        return manifest


def validate_manifest(manifest: ExternalManifest | Dict[str, Any]) -> List[str]:
    """Return a list of problems with ``manifest`` (empty list means valid).

    Validation never guesses: a missing name, an unknown status, a protocol note
    that does not describe the measurement, or a non-http resource link are all
    errors.  A missing URL is fine (we do not guess URLs we do not know).
    """
    if isinstance(manifest, dict):
        manifest = ExternalManifest.from_dict(manifest)
    if not isinstance(manifest, ExternalManifest):
        return [f"expected ExternalManifest or dict, got {type(manifest).__name__}"]
    problems: List[str] = []
    if not str(manifest.name or "").strip():
        problems.append("name must be a non-empty string")
    if manifest.status not in VALID_STATUSES:
        problems.append(f"status must be one of {list(VALID_STATUSES)}, got {manifest.status!r}")
    note = str(manifest.protocol_note or "").strip()
    if len(note) < 20:
        problems.append(
            "protocol_note must describe exactly what would have to be run on a common "
            "benchmark (task set, episodes, seeds, observations, action space); it is "
            f"too short ({len(note)} chars)"
        )
    for label in ("paper_url", "code_url"):
        url = str(getattr(manifest, label) or "").strip()
        if url and not (url.startswith("http://") or url.startswith("https://")):
            problems.append(f"{label} must be empty or an http(s) URL, got {url!r}")
    for label in ("notes", "contact", "checkpoint", "reported_on", "venue"):
        if getattr(manifest, label) is None:
            problems.append(f"{label} must be a string (use '' when unknown)")
    if not isinstance(manifest.extra, dict):
        problems.append("extra must be a dict")
    return problems


# --------------------------------------------------------------------------------------
# Registry / loader
# --------------------------------------------------------------------------------------
REGISTERED_EXTERNALS: Dict[str, ExternalManifest] = {}


def register_external(manifest: ExternalManifest | Dict[str, Any]) -> ExternalManifest:
    """Validate and register an external manifest (in-process registry)."""
    if isinstance(manifest, dict):
        manifest = ExternalManifest.from_dict(manifest)
    problems = validate_manifest(manifest)
    if problems:
        raise ValueError(f"invalid external manifest {manifest.name!r}: " + "; ".join(problems))
    REGISTERED_EXTERNALS[manifest.name] = manifest
    return manifest


def load_manifests(directory: str | Path) -> Dict[str, ExternalManifest]:
    """Load and validate all ``*.json`` manifests in ``directory``.

    Returns a ``{name: manifest}`` mapping.  Raises ``ValueError`` listing every
    invalid manifest instead of silently skipping one -- a missing comparison is a
    result too.
    """
    directory = Path(directory)
    if directory.is_file():
        files = [directory]
    elif directory.is_dir():
        files = sorted(directory.glob("*.json"))
    else:
        raise FileNotFoundError(f"no such manifest file or directory: {directory}")
    if not files:
        raise FileNotFoundError(f"no *.json manifests found in {directory}")
    manifests: Dict[str, ExternalManifest] = {}
    problems: List[str] = []
    for path in files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive
            problems.append(f"{path.name}: invalid JSON ({exc})")
            continue
        manifest = ExternalManifest.from_dict(raw)
        issues = validate_manifest(manifest)
        if issues:
            problems.append(f"{path.name} ({manifest.name or '?'}): " + "; ".join(issues))
            continue
        manifests[manifest.name] = manifest
    if problems:
        raise ValueError("invalid external manifest(s):\n  " + "\n  ".join(problems))
    return manifests


# --------------------------------------------------------------------------------------
# The not-run stub
# --------------------------------------------------------------------------------------
@dataclass
class ExternalMethodStub:
    """Satisfies :class:`ExternalMethod`, raises :class:`NotRunError` on use.

    The runner can build a comparison plan containing external methods and mark
    them ``not_run`` with ``manifest.protocol_note`` as the reason.  Nothing here
    invents a score.
    """

    manifest: ExternalManifest

    @property
    def name(self) -> str:
        return self.manifest.name

    @property
    def status(self) -> str:
        return self.manifest.status

    def _fail(self, what: str) -> NotRunError:
        return NotRunError(
            f"external method {self.manifest.name!r} was not run here "
            f"(status={self.manifest.status!r}); {what} is unavailable. "
            f"To include it, run: {self.manifest.protocol_note}"
        )

    def prepare(self, suite: Any, workdir: Path) -> None:  # pragma: no cover - always raises
        raise self._fail("prepare()")

    def train_task(self, task: Any, dataset: Any) -> None:  # pragma: no cover - always raises
        raise self._fail("train_task()")

    def act(self, images: Any, instruction: Any) -> Any:  # pragma: no cover - always raises
        raise self._fail("act()")

    def state_dict(self) -> Dict[str, Any]:  # pragma: no cover - always raises
        raise self._fail("state_dict()")

    def load_state_dict(self, state: Dict[str, Any]) -> None:  # pragma: no cover - always raises
        raise self._fail("load_state_dict()")

    def __repr__(self) -> str:
        return f"ExternalMethodStub(name={self.manifest.name!r}, status={self.manifest.status!r})"


def as_method(manifest: ExternalManifest | Dict[str, Any]) -> ExternalMethodStub:
    """Wrap a manifest in a protocol-compliant stub; every call raises ``NotRunError``."""
    if isinstance(manifest, dict):
        manifest = ExternalManifest.from_dict(manifest)
    problems = validate_manifest(manifest)
    if problems:
        raise ValueError(f"invalid external manifest {manifest.name!r}: " + "; ".join(problems))
    return ExternalMethodStub(manifest)


# --------------------------------------------------------------------------------------
# Built-in manifests
# --------------------------------------------------------------------------------------
# URLs are only filled in where the link is known with confidence; unknown links are
# left empty on purpose (a wrong URL is worse than no URL in a comparison table).
def _builtin_specs() -> List[ExternalManifest]:
    common = dict(status="external-not-run", contact="")
    return [
        ExternalManifest(
            name="clare",
            paper_url="",
            code_url="",
            notes=(
                "CLARE-style continual adaptation for vision-language-action policies: a "
                "continual-learning method reported in the continual-VLA literature. The exact "
                "paper/code link is not asserted here because it could not be verified offline."
            ),
            protocol_note=(
                "Run the authors' implementation on benchmarks/semantic_conflict.yaml with the "
                "rigid protocol: 24 episodes/task x 3 seeds x 24 steps, identical episode seeds "
                "across methods, closed-loop success per family with 95% Wilson CIs. The method "
                "must consume the same rendered observations and emit 3-D (dx, dy, gripper) "
                "actions; a measured score must be checkpointed and replayed."
            ),
            venue="",
            **common,
        ),
        ExternalManifest(
            name="dmpel",
            paper_url="",
            code_url="",
            notes=(
                "DMPEL-style continual-VLA adaptation (method family from the continual-VLA "
                "literature); no verified paper/code URL is asserted offline."
            ),
            protocol_note=(
                "Same common protocol as the harness: benchmarks/semantic_conflict.yaml, 24 "
                "episodes/task, 3 seeds, fixed episode ids, per-family success with CIs and "
                "paired comparisons against sequential LoRA and gated FABLE. DMPEL's own task "
                "set/episode budget cannot be reused: cross-paper numbers are not comparable."
            ),
            venue="",
            **common,
        ),
        ExternalManifest(
            name="skillscrafter",
            paper_url="",
            code_url="",
            notes=(
                "SkillsCrafter-style skill-composition method (continual-VLA literature); no "
                "verified paper/code URL is asserted offline."
            ),
            protocol_note=(
                "Run on benchmarks/semantic_conflict.yaml under the rigid protocol (24 episodes "
                "per task x 3 seeds x 24 steps) and report per-family success with 95% CIs. In particular "
                "the goal-conflict family must be evaluated closed-loop from pixel-identical "
                "initial observations, otherwise the instruction grounding is not measured."
            ),
            venue="",
            **common,
        ),
        ExternalManifest(
            name="seq_lora",
            paper_url="",
            code_url="",
            notes=(
                "Plain sequential LoRA (no gate, no regulariser). This is NOT an external number: "
                "the harness runs the equivalent internal baseline fixed_lora_16 "
                "(fable.baselines.registry). The manifest exists so the head-to-head 'does the "
                "gate pay for itself?' comparison is explicit and protocol-matched."
            ),
            protocol_note=(
                "Internal baseline fixed_lora_16 is run directly by the harness on the same "
                "protocol (same episode seeds, episodes per task, horizon and tolerance); no external "
                "run is needed and no external score is imported."
            ),
            venue="",
            **common,
        ),
        ExternalManifest(
            name="lerobot_smolvla",
            paper_url="",
            code_url="https://github.com/huggingface/lerobot",
            notes=(
                "LeRobot SmolVLA: a small open vision-language-action policy (Hugging Face "
                "LeRobot stack) that would replace the MiniVLA backbone. It tests whether FABLE's "
                "gate still pays for itself on a larger pretrained VLA, which is exactly the "
                "open question raised by recent results."
            ),
            protocol_note=(
                "Load the SmolVLA checkpoint through LeRobot, freeze the backbone, attach the "
                "same action-head adapter, and evaluate on the stock observation/action interface: "
                "the NumPy tabletop renderer at the benchmark image size, instructions as strings, "
                "3-D normalised actions. Report the rigid protocol (24 episodes per task x 3 seeds) per "
                "family with CIs; the checkpoint path and LeRobot version must be recorded."
            ),
            venue="",
            **common,
        ),
    ]


def builtin_manifests() -> Dict[str, ExternalManifest]:
    """The manifests shipped with the benchmark (all ``external-not-run``)."""
    return {m.name: m for m in _builtin_specs()}


BUILTIN_MANIFESTS: Dict[str, ExternalManifest] = builtin_manifests()


def write_builtin_manifests(directory: str | Path) -> List[Path]:
    """Write the built-in manifests as ``*.json`` files (for ``load_manifests``)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for name, manifest in BUILTIN_MANIFESTS.items():
        path = directory / f"{name}.json"
        path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
        paths.append(path)
    return paths
