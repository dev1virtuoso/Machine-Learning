"""Command-line interface for TopoBind.

Commands
--------
``groups``     list registered finite groups (table or ``--json``)
``braid``      random braid word on a register, showing charge conservation
``demo``       end-to-end binding example + scramble invariance + certificate
``compile``    natural language -> certified program
``ask``        natural language -> answer + certificate verdict
``verify``     verify a program JSON file
``bench``      run the benchmark suite (``--quick``) if it is installed
``serve``      start the HTTP API
``selfcheck``  exhaustive offline sanity checks; exits non-zero on failure

Rich is used for tables/status when installed, with a plain-text fallback.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from . import __version__
from .config import Settings, default_settings
from .errors import TopoBindError
from .groups.core import FiniteGroup
from .groups.families import available_groups, get_group
from .llm.backends import make_backend
from .llm.compiler import CompileResult, SemanticCompiler
from .llm.verifier import Verifier
from .tasks.binding import BindingGenerator
from .vm import (
    Op,
    OpKind,
    Program,
    compile_binding,
    execute,
    read_binding_answer,
)

try:  # pragma: no cover - trivial import guard
    from rich.console import Console
    from rich.table import Table

    _CONSOLE: Console | None = Console()
    _RICH = True
except ImportError:  # pragma: no cover - rich is a soft dependency
    _CONSOLE = None
    _RICH = False

app = typer.Typer(
    name="topobind",
    help="Discrete topological-phase reasoning with exact certificates.",
    no_args_is_help=True,
    add_completion=False,
)


# --------------------------------------------------------------------------- output helpers


def _out(message: str = "") -> None:
    """Print a plain line (no rich markup interpretation)."""
    if _RICH and _CONSOLE is not None:
        _CONSOLE.print(message, markup=False, highlight=False)
    else:
        typer.echo(message)


def _status(label: str, ok: bool, detail: str = "") -> None:
    """Print a coloured PASS/FAIL line when possible."""
    verdict = "PASS" if ok else "FAIL"
    text = f"{verdict} {label}" + (f": {detail}" if detail else "")
    if _RICH and _CONSOLE is not None:
        style = "green" if ok else "red"
        _CONSOLE.print(f"[{style}]{text}[/{style}]")
    else:
        typer.echo(text)


def _table(title: str, columns: list[str], rows: list[list[Any]]) -> None:
    """Render a table with rich, or a pipe-separated plain fallback."""
    if _RICH and _CONSOLE is not None:
        table = Table(title=title, header_style="bold")
        for column in columns:
            table.add_column(column)
        for row in rows:
            table.add_row(*[str(cell) for cell in row])
        _CONSOLE.print(table)
        return
    typer.echo(title)
    typer.echo(" | ".join(columns))
    typer.echo("-+-".join("-" * len(column) for column in columns))
    for row in rows:
        typer.echo(" | ".join(str(cell) for cell in row))


def _fail(message: str, code: int = 1) -> NoReturn:
    """Print an error and terminate with ``code``."""
    _out(f"error: {message}")
    raise typer.Exit(code=code)


def _resolve_group(name: str) -> FiniteGroup:
    """Look up a group, turning a registry error into a clean CLI failure."""
    try:
        return get_group(name)
    except TopoBindError as exc:
        _fail(str(exc))


def _parse_name_list(raw: str | None) -> tuple[str, ...] | None:
    """Split a comma-separated CLI list into a tuple (or ``None``)."""
    if raw is None or not raw.strip():
        return None
    return tuple(piece.strip() for piece in raw.split(",") if piece.strip())


def _compile_text(
    text: str,
    backend: str,
    group: str,
    n_samples: int,
    temperature: float,
    variables: str | None = None,
    values: str | None = None,
    max_repairs: int | None = None,
) -> CompileResult:
    """Shared compile path used by ``compile``, ``ask`` and ``demo``."""
    settings = default_settings()
    try:
        selected = make_backend(backend, settings=settings)
        compiler = SemanticCompiler(
            backend=selected,
            group_name=group,
            max_repairs=settings.max_repairs if max_repairs is None else max_repairs,
            n_samples=n_samples,
            temperature=temperature,
        )
        return compiler.compile(
            text,
            variables=_parse_name_list(variables),
            values=_parse_name_list(values),
        )
    except TopoBindError as exc:
        _fail(str(exc))


def _format_ops(program: Program, group: FiniteGroup, limit: int = 24) -> list[str]:
    """Render a program's operations as human-readable strings."""
    lines = [
        f"    {index:>3}  {op.describe(group)}" for index, op in enumerate(program.ops[:limit])
    ]
    if len(program.ops) > limit:
        lines.append(f"    ... ({len(program.ops) - limit} more ops)")
    return lines


# --------------------------------------------------------------------------- groups


@app.command()
def groups(
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """List every finite group in the registry with its basic invariants."""
    rows: list[list[Any]] = []
    payload: list[dict[str, Any]] = []
    for name in available_groups():
        group = _resolve_group(name)
        description = group.describe()
        payload.append(description)
        rows.append(
            [
                description["name"],
                description["order"],
                "yes" if description["abelian"] else "no",
                description["n_conjugacy_classes"],
                description["identity"],
            ]
        )
    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return
    _table("Registered finite groups", ["name", "order", "abelian", "classes", "identity"], rows)


# --------------------------------------------------------------------------- braid


@app.command()
def braid(
    group: str = typer.Option("S3", "--group", help="Finite-group registry name."),
    n: int = typer.Option(5, "--n", help="Number of register sites (>= 2)."),
    length: int = typer.Option(12, "--length", help="Number of braid generators."),
    seed: int = typer.Option(0, "--seed", help="Deterministic RNG seed."),
) -> None:
    """Apply a random braid word and display exact total-charge invariance."""
    grp = _resolve_group(group)
    if n < 2:
        _fail("--n must be >= 2 for braiding", code=2)
    if length < 0:
        _fail("--length must be >= 0", code=2)
    rng = random.Random(seed)
    charges = tuple(grp.index_of(grp.random_element(rng)) for _ in range(n))
    generators = [rng.randrange(n - 1) for _ in range(length)]
    ops = tuple(Op(OpKind.BRAID, (index,)) for index in generators)
    program = Program(
        group_name=grp.name,
        n_sites=n,
        ops=ops,
        answer_site=0,
        initial_charges=charges,
        metadata={"task": "braid", "seed": seed},
    )
    try:
        result = execute(program, grp, collect_ledger=True)
    except TopoBindError as exc:
        _fail(str(exc))
    word = " ".join(f"\u03c3{index}" for index in generators) or "(empty)"
    certificate = result.certificate
    conserved = certificate.initial_total == certificate.final_total
    _out(f"TopoBind braid — group {grp.name}, n={n}, length={length}, seed={seed}")
    _out(f"  braid word : {word}")
    _out(f"  initial word: {list(charges)}")
    _out(f"  final word  : {[grp.index_of(charge) for charge in result.final_word]}")
    _out(f"  initial total charge : {list(grp.to_json(certificate.initial_total))}")
    _out(f"  final total charge   : {list(grp.to_json(certificate.final_total))}")
    _out(f"  certificate          : {certificate.summary()}")
    _status("total charge invariance", conserved and result.ok)
    if not (conserved and result.ok):
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- demo


@app.command()
def demo(
    group: str = typer.Option("S3", "--group", help="Finite-group registry name."),
    seed: int = typer.Option(7, "--seed", help="Instance seed."),
) -> None:
    """Run a complete binding example: compile, execute, certificate, invariance."""
    grp = _resolve_group(group)
    generator = BindingGenerator(
        group_name=grp.name,
        n_vars=5,
        chain_depth=3,
        n_distractors=2,
        seed=seed,
    )
    try:
        instance = generator.sample()
    except TopoBindError as exc:
        _fail(str(exc))

    _out("TopoBind demo — semantic compiler + exact gauge register")
    _out("")
    _out(f"Instance ({grp.name}, seed={seed}, chain_depth={instance.chain_depth}):")
    for line in instance.render_text().splitlines():
        _out(f"  {line}")
    _out(f"  reference answer: {instance.answer}")
    _out("")

    outcome = _compile_text(
        instance.render_text(),
        backend="rule",
        group=grp.name,
        n_samples=1,
        temperature=0.0,
        variables=",".join(instance.variables),
        values=",".join(instance.values),
        max_repairs=0,
    )
    _out("1. Semantic compile (deterministic offline backend)")
    _status(
        "compilation",
        outcome.valid,
        f"answer='{outcome.answer_name}' attempts={outcome.attempts} "
        f"latency={outcome.latency_ms:.2f}ms backend={outcome.backend}",
    )
    if outcome.program is not None:
        _out("   compiled program:")
        for line in _format_ops(outcome.program, grp):
            _out(line)
    if not outcome.valid:
        for problem in outcome.problems:
            _out(f"   problem: {problem}")
        raise typer.Exit(code=1)

    matches = outcome.answer_name == instance.answer
    _status(
        "answer vs reference",
        matches,
        f"compiled='{outcome.answer_name}' reference='{instance.answer}'",
    )

    _out("")
    _out("2. Exact execution + certificate")
    if outcome.certificate is None:
        _fail("compilation produced no certificate")
    certificate_valid = outcome.certificate.verify(outcome.program)
    _status("certificate", certificate_valid, outcome.certificate.summary())

    _out("")
    _out("3. Scramble invariance (random braid loop around the binding)")
    scrambled = compile_binding(instance, grp, scramble=8, rng=random.Random(seed + 1))
    scrambled_result = execute(scrambled, grp, collect_ledger=True)
    scrambled_name = read_binding_answer(scrambled_result, instance, grp)
    invariance = scrambled_name == instance.answer and scrambled_result.ok
    _status(
        "scrambled answer",
        invariance,
        f"scrambled='{scrambled_name}' reference='{instance.answer}' ops={len(scrambled)}",
    )

    _out("")
    overall = outcome.valid and matches and certificate_valid and invariance
    _status("demo", overall, "all checks passed" if overall else "see failures above")
    if not overall:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- compile / ask


@app.command()
def compile(  # noqa: A001 - command name intentionally mirrors the operation
    text: str = typer.Option(..., "--text", help="Instance text (formal or natural language)."),
    backend: str = typer.Option("auto", "--backend", help="rule | ollama | openai | hf | auto."),
    group: str = typer.Option("S3", "--group", help="Finite-group registry name."),
    n_samples: int = typer.Option(1, "--n-samples", help="Self-consistency samples."),
    temperature: float = typer.Option(0.0, "--temperature", help="Sampling temperature."),
    variables: str | None = typer.Option(
        None, "--variables", help="Comma-separated declared variables (optional)."
    ),
    values: str | None = typer.Option(
        None, "--values", help="Comma-separated declared values (optional)."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit the full result as JSON."),
) -> None:
    """Compile instance text into a certified gauge-register program."""
    _resolve_group(group)
    result = _compile_text(
        text,
        backend=backend,
        group=group,
        n_samples=n_samples,
        temperature=temperature,
        variables=variables,
        values=values,
    )
    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2))
        if not result.valid:
            raise typer.Exit(code=1)
        return
    _out(f"TopoBind compile — backend={result.backend} group={result.group_name}")
    _status(
        "compilation", result.valid, f"attempts={result.attempts} latency={result.latency_ms:.2f}ms"
    )
    if result.answer_name:
        _out(f"  answer: {result.answer_name}")
    if result.program is not None:
        grp = _resolve_group(result.group_name)
        _out("  program:")
        for line in _format_ops(result.program, grp):
            _out(line)
    if result.certificate is not None:
        _out(f"  certificate: {result.certificate.summary()}")
    for problem in result.problems:
        _out(f"  problem: {problem}")
    if not result.valid:
        raise typer.Exit(code=1)


@app.command()
def ask(
    text: str = typer.Option(..., "--text", help="Instance text (formal or natural language)."),
    backend: str = typer.Option("auto", "--backend", help="rule | ollama | openai | hf | auto."),
    group: str = typer.Option("S3", "--group", help="Finite-group registry name."),
    n_samples: int = typer.Option(1, "--n-samples", help="Self-consistency samples."),
) -> None:
    """Compile, execute and report the answer with its certificate verdict."""
    _resolve_group(group)
    result = _compile_text(text, backend=backend, group=group, n_samples=n_samples, temperature=0.0)
    _out(f"TopoBind ask — backend={result.backend} group={result.group_name}")
    if result.valid:
        _out(f"  answer      : {result.answer_name}")
        _out(f"  certificate : {result.certificate.summary() if result.certificate else 'none'}")
        _out(f"  agreement   : {result.agreement:.2f}  attempts={result.attempts}")
        _status("verdict", True, "answer certified by exact replay")
        return
    _out(f"  answer      : {result.answer_name or 'none'}")
    _status("verdict", False, f"{len(result.problems)} problem(s)")
    for problem in result.problems:
        _out(f"  problem: {problem}")
    raise typer.Exit(code=1)


# --------------------------------------------------------------------------- verify


@app.command()
def verify(
    program: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            dir_okay=False,
            help="Path to a program JSON file (or a CompileResult JSON containing one).",
        ),
    ],
) -> None:
    """Verify a program JSON file structurally, statically and by execution."""
    try:
        payload = json.loads(program.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail(f"cannot read program file {program}: {exc}")
    if not isinstance(payload, dict):
        _fail(f"{program} does not contain a JSON object")
    if "ops" not in payload and isinstance(payload.get("program"), dict):
        payload = payload["program"]
    try:
        vm_program = Program.from_json(payload)
        group = get_group(vm_program.group_name)
        valid, problems = Verifier().check(vm_program, group)
        result = execute(vm_program, group, collect_ledger=True)
    except TopoBindError as exc:
        _fail(f"invalid program: {exc}")
    _out(f"TopoBind verify — group={vm_program.group_name} ops={len(vm_program)}")
    _out(f"  certificate: {result.certificate.summary()}")
    _status("verification", valid, "program is well-typed, executes cleanly and is certified")
    for problem in problems:
        _out(f"  problem: {problem}")
    if not valid:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- bench


def _quick_bench_overrides(config_class: Any) -> dict[str, Any]:
    """Pick a small subset of ``BenchConfig`` fields for ``bench --quick``."""
    import inspect

    desired: dict[str, Any] = {
        "n_eval": 3,
        "min_eval": 1,
        "train_size": 32,
        "val_size": 8,
        "epochs": 1,
        "seeds": (0,),
        "distractors": (0, 8),
        "noise_levels": (0.0, 0.1),
        "systems": ("topobind",),
        "statement_budget": 2_000,
    }
    try:
        parameters = inspect.signature(config_class).parameters
    except (TypeError, ValueError) as exc:  # pragma: no cover - exotic config class
        raise TypeError(f"cannot inspect BenchConfig signature: {exc}") from exc
    return {key: value for key, value in desired.items() if key in parameters}


@app.command()
def bench(
    quick: bool = typer.Option(False, "--quick", help="Run a reduced benchmark configuration."),
) -> None:
    """Run the benchmark suite if the (independently owned) module is installed."""
    try:
        from .bench import runner as bench_runner  # type: ignore[attr-defined]
    except ImportError as exc:
        _out("The benchmark runner is not available in this build.")
        _out(
            "`topobind.bench.runner` is owned by the neural-bench module and may not be installed yet."
        )
        _out(f"(import error: {exc})")
        raise typer.Exit(code=2) from exc
    run_benchmark = getattr(bench_runner, "run_benchmark", None)
    if not callable(run_benchmark):
        _out("topobind.bench.runner does not expose a callable run_benchmark().")
        raise typer.Exit(code=2)
    config: Any = None
    config_class = getattr(bench_runner, "BenchConfig", None)
    if config_class is not None:
        try:
            if quick:
                config = config_class(**_quick_bench_overrides(config_class))
            else:
                config = config_class()
        except TypeError as exc:
            _out(f"could not construct BenchConfig: {exc}")
            raise typer.Exit(code=2) from exc
    try:
        report = run_benchmark(config) if config is not None else run_benchmark()
    except TopoBindError as exc:
        _fail(f"benchmark failed: {exc}")
    markdown = getattr(report, "to_markdown", None)
    if callable(markdown):
        _out(markdown())
    else:
        _out(repr(report))


# --------------------------------------------------------------------------- serve


@app.command()
def serve(
    host: str = typer.Option("", "--host", help="Bind address (default from settings)."),
    port: int = typer.Option(0, "--port", help="Bind port (default from settings)."),
    backend: str = typer.Option("auto", "--backend", help="rule | ollama | openai | hf | auto."),
) -> None:
    """Start the TopoBind HTTP API with uvicorn."""
    settings: Settings = default_settings()
    bind_host = host or settings.host
    bind_port = port or settings.port
    try:
        import uvicorn
    except ImportError:  # pragma: no cover - depends on install
        _fail("uvicorn is not installed; `pip install 'topobind[server]'`", code=2)
    from .server.app import create_app

    application = create_app(make_backend(backend, settings=settings))
    _out(f"TopoBind server — http://{bind_host}:{bind_port}  (docs at /docs)")
    uvicorn.run(application, host=bind_host, port=bind_port)


# --------------------------------------------------------------------------- selfcheck


def _selfcheck_groups() -> tuple[bool, str]:
    """Audit every registered group's algebra exhaustively."""
    failures: list[str] = []
    for name in available_groups():
        try:
            if not get_group(name).verify():
                failures.append(name)
        except TopoBindError as exc:
            failures.append(f"{name} ({exc})")
    detail = (
        f"{len(available_groups())} groups" if not failures else f"failed: {', '.join(failures)}"
    )
    return (not failures), detail


def _selfcheck_binding_agreement(count: int = 240) -> tuple[bool, str]:
    """Compare engine answers against the pure-Python reference interpreter."""
    checked = 0
    mismatches: list[str] = []
    for seed in range(count // 8):
        for depth in (1, 2, 3, 5):
            for n_distractors in (0, 2):
                generator = BindingGenerator(
                    group_name="S3",
                    n_vars=depth + 2,
                    chain_depth=depth,
                    n_distractors=n_distractors,
                    seed=seed,
                )
                instance = generator.sample()
                program = compile_binding(instance)
                result = execute(program, collect_ledger=True)
                decoded = read_binding_answer(result, instance)
                checked += 1
                if (
                    not result.ok
                    or decoded != instance.answer
                    or not result.certificate.verify(program)
                ):
                    mismatches.append(f"seed={seed} depth={depth} distractors={n_distractors}")
    detail = f"{checked} instances, {len(mismatches)} mismatch(es)"
    if mismatches:
        detail += f": {mismatches[:5]}"
    return (not mismatches), detail


def _selfcheck_certificate() -> tuple[bool, str]:
    """Check certificate validity, reversibility, and tamper rejection."""
    instance = BindingGenerator(
        group_name="S3", n_vars=6, chain_depth=4, n_distractors=2, seed=3
    ).sample()
    program = compile_binding(instance)
    result = execute(program, collect_ledger=True, verify_reversible=True)
    certificate = result.certificate
    if not certificate.verify(program):
        return False, "certificate failed verification"
    if certificate.reversible is not True:
        return False, "inverse replay did not restore the initial state"
    verifier = Verifier()
    ok, _ = verifier.verify_certificate(result, program)
    if not ok:
        return False, "verifier rejected a valid certificate"
    tampered = Program(
        group_name=program.group_name,
        n_sites=program.n_sites,
        ops=program.ops + (Op(OpKind.BRAID, (0,)),),
        answer_site=program.answer_site,
        initial_charges=program.initial_charges,
    )
    tampered_ok, _ = verifier.verify_certificate(result, tampered)
    if tampered_ok:
        return False, "verifier accepted a certificate for a different program"
    return True, "valid, reversible, tamper-rejecting"


def _selfcheck_ir_roundtrip() -> tuple[bool, str]:
    """Program JSON must round-trip exactly and execute identically."""
    instance = BindingGenerator(
        group_name="S3", n_vars=5, chain_depth=3, n_distractors=1, seed=11
    ).sample()
    program = compile_binding(instance)
    restored = Program.from_json(json.loads(json.dumps(program.to_json())))
    if restored.digest() != program.digest():
        return False, "digest changed after round-trip"
    first = execute(program)
    second = execute(restored)
    if first.answer != second.answer or first.certificate.digest != second.certificate.digest:
        return False, "execution differs after round-trip"
    return True, f"digest={program.digest()}"


def _selfcheck_determinism() -> tuple[bool, str]:
    """Compilation and execution must be byte-for-byte deterministic."""
    instance = BindingGenerator(
        group_name="S3", n_vars=5, chain_depth=3, n_distractors=2, seed=21
    ).sample()
    text = instance.render_text()
    compiler = SemanticCompiler(backend=make_backend("rule"), group_name="S3", max_repairs=0)
    first = compiler.compile(text, variables=instance.variables, values=instance.values)
    second = compiler.compile(text, variables=instance.variables, values=instance.values)
    if not first.valid or not second.valid:
        return False, "offline compilation failed"
    if first.program is None or second.program is None:
        return False, "no program produced"
    if first.program.digest() != second.program.digest():
        return False, "program digest is not deterministic"
    if first.answer != second.answer:
        return False, "answer is not deterministic"
    return True, f"answer='{first.answer_name}' digest={first.program.digest()}"


@app.command()
def selfcheck() -> None:
    """Run the complete offline sanity suite; exits non-zero on any failure."""
    _out(f"TopoBind selfcheck — version {__version__}")
    checks: list[tuple[str, Any]] = [
        ("group algebra audit", _selfcheck_groups),
        ("engine vs reference (240 binding instances)", _selfcheck_binding_agreement),
        ("certificate + reversibility", _selfcheck_certificate),
        ("IR JSON round-trip", _selfcheck_ir_roundtrip),
        ("determinism", _selfcheck_determinism),
    ]
    failures = 0
    for label, function in checks:
        try:
            ok, detail = function()
        except TopoBindError as exc:
            ok, detail = False, f"raised {type(exc).__name__}: {exc}"
        except (ValueError, TypeError, AssertionError) as exc:
            ok, detail = False, f"raised {type(exc).__name__}: {exc}"
        _status(label, ok, detail)
        if not ok:
            failures += 1
    _out("")
    if failures:
        _out(f"selfcheck FAILED ({failures} of {len(checks)} checks)")
        raise typer.Exit(code=1)
    _out(f"selfcheck PASSED ({len(checks)} of {len(checks)} checks)")


def main() -> None:
    """Console-script entry point (``topobind = topobind.cli:main``)."""
    app()


if __name__ == "__main__":  # pragma: no cover - module entry point
    main()
