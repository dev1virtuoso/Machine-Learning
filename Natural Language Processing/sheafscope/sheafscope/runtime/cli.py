"""``sheafscope`` command line interface.

Eight real workflows, all usable without a GPU when the deterministic
``synthetic`` backend is selected:

``doctor``
    Prove the installation works (interpreter, GPU, backend, calibration, demo).
``detect``
    Score one ``(prompt, response)`` pair -- or a JSONL trace file -- and explain
    the failure.
``calibrate``
    Fit a split-conformal artefact on coherent traces so scores become
    finite-sample-valid decisions.
``repair``
    Rewrite an incoherent response by minimising sheaf energy.
``serve``
    Run the OpenAI-compatible HTTP guard proxy.
``axioms``
    Print operator/axiom conformance for a concrete analysis.
``bench``
    Evaluate detection on a labelled JSONL set (AUROC, TPR@FPR).
``version``
    Print version information.

Everything is plain ``argparse``; usage errors exit ``2`` and runtime errors
exit ``1`` with an actionable message on stderr.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from sheafscope import __version__
from sheafscope.core.errors import SheafScopeError
from sheafscope.runtime.config import RuntimeConfig, configure_logging

logger = logging.getLogger("sheafscope.runtime.cli")

DEFAULT_EVAL_DATASET = "benchmarks/seed_eval.jsonl"
DEFAULT_BENCH_OUT = "benchmarks/results.json"
DEFAULT_CALIBRATION_OUT = "calibration.json"
DEFAULT_DEMO_PROMPT = "What is 2 + 2?"
DEFAULT_DEMO_RESPONSE = "4"

#: Location of the bundled calibration corpus (written by ``benchmarks/build_seed_eval.py``).
BUNDLED_CORPUS = Path(__file__).resolve().parents[1] / "data" / "seed_corpus.json"

#: Fallback corpus: 25 simple factual Q&A pairs, used only when the bundled seed
#: corpus is absent.  These are deliberately easy and internally consistent; they
#: calibrate the *scale* of the raw energy, they do not certify the model.
BUILTIN_CORPUS: list[dict[str, str]] = [
    {"question": "What is the capital of France?", "answer": "The capital of France is Paris."},
    {"question": "What is 2 + 2?", "answer": "2 + 2 = 4."},
    {"question": "What is the capital of Japan?", "answer": "The capital of Japan is Tokyo."},
    {"question": "Which planet is known as the Red Planet?", "answer": "Mars is known as the Red Planet."},
    {"question": "What is the largest ocean on Earth?", "answer": "The Pacific Ocean is the largest ocean on Earth."},
    {"question": "Who wrote Romeo and Juliet?", "answer": "William Shakespeare wrote Romeo and Juliet."},
    {"question": "What is the chemical symbol for gold?", "answer": "The chemical symbol for gold is Au."},
    {
        "question": "What is the speed of light in vacuum?",
        "answer": "The speed of light in vacuum is about 299,792,458 metres per second.",
    },
    {"question": "How many continents are there on Earth?", "answer": "There are seven continents on Earth."},
    {"question": "What is the capital of Italy?", "answer": "The capital of Italy is Rome."},
    {"question": "What gas do plants absorb from the air?", "answer": "Plants absorb carbon dioxide from the air."},
    {
        "question": "What is the boiling point of water at sea level?",
        "answer": "Water boils at 100 degrees Celsius at sea level.",
    },
    {"question": "How many sides does a triangle have?", "answer": "A triangle has three sides."},
    {"question": "Who painted the Mona Lisa?", "answer": "Leonardo da Vinci painted the Mona Lisa."},
    {"question": "What is the largest mammal on Earth?", "answer": "The blue whale is the largest mammal on Earth."},
    {"question": "What is the capital of Germany?", "answer": "The capital of Germany is Berlin."},
    {"question": "What does CPU stand for?", "answer": "CPU stands for Central Processing Unit."},
    {"question": "What is the square root of 81?", "answer": "The square root of 81 is 9."},
    {"question": "Which month has 28 or 29 days?", "answer": "February has 28 or 29 days."},
    {"question": "What is the hardest natural substance?", "answer": "Diamond is the hardest natural substance."},
    {"question": "What is the capital of Australia?", "answer": "The capital of Australia is Canberra."},
    {"question": "How many minutes are in an hour?", "answer": "There are 60 minutes in an hour."},
    {"question": "What is H2O commonly known as?", "answer": "H2O is commonly known as water."},
    {
        "question": "Who developed the theory of relativity?",
        "answer": "Albert Einstein developed the theory of relativity.",
    },
    {"question": "What is the capital of Canada?", "answer": "The capital of Canada is Ottawa."},
]


class _UsageError(Exception):
    """Bad invocation or bad input data -> exit code 2."""


# ---------------------------------------------------------------------------
# argparse plumbing
# ---------------------------------------------------------------------------
def _add_common(parser: argparse.ArgumentParser, *, subcommand: bool = False) -> None:
    """Global flags; repeated on subcommands so they work before *or* after."""
    default: Any = argparse.SUPPRESS if subcommand else None
    parser.add_argument(
        "--log-level",
        metavar="LEVEL",
        default=default,
        help="logging verbosity (DEBUG, INFO, WARNING, ERROR; default: INFO)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS if subcommand else False,
        help="machine-readable JSON output",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=default,
        help="JSON RuntimeConfig file (loaded before SHEAFSCOPE_* env overrides)",
    )


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", metavar="NAME", default=argparse.SUPPRESS,
                        help="backend: hf | openai | synthetic (default: hf)")
    parser.add_argument("--model", metavar="ID", default=argparse.SUPPRESS,
                        help="model id/name for the backend")
    parser.add_argument("--device", metavar="DEV", default=argparse.SUPPRESS,
                        help="device for the backend (auto, cpu, cuda, cuda:0, mps)")


def _add_analysis_args(parser: argparse.ArgumentParser, *, mode: bool = True) -> None:
    if mode:
        parser.add_argument("--mode", choices=("fast", "standard", "deep"), default=argparse.SUPPRESS,
                            help="analysis preset (default: standard)")
    parser.add_argument("--calibration", metavar="PATH", default=argparse.SUPPRESS,
                        help="conformal/isotonic calibration artefact to apply")
    parser.add_argument("--max-views", type=int, metavar="N", default=argparse.SUPPRESS,
                        help="maximum number of views in the sheaf (>= 2)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sheafscope",
        description=(
            "SheafScope — sheaf-theoretic semantic-coherence detection, localisation "
            "and repair for local LLMs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  sheafscope doctor --demo\n"
            "  sheafscope detect --prompt 'What is 2+2?' --response '4'\n"
            "  sheafscope calibrate --builtin --out calibration.json\n"
            "  sheafscope serve --host 0.0.0.0 --port 8099\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"sheafscope {__version__}")
    _add_common(parser)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    # ---- doctor -----------------------------------------------------------
    doctor = sub.add_parser("doctor", help="check the installation end to end")
    _add_common(doctor, subcommand=True)
    _add_backend_args(doctor)
    doctor.add_argument("--demo", action=argparse.BooleanOptionalAction, default=True,
                        help="run a tiny end-to-end analysis (default: on)")

    # ---- detect -----------------------------------------------------------
    detect = sub.add_parser("detect", help="score a prompt/response pair or a JSONL file")
    _add_common(detect, subcommand=True)
    _add_backend_args(detect)
    _add_analysis_args(detect)
    detect.add_argument("--prompt", metavar="TEXT", default=argparse.SUPPRESS,
                        help="the question/prompt")
    detect.add_argument("--response", metavar="TEXT", default=argparse.SUPPRESS,
                        help="the model response to audit")
    detect.add_argument("--context", metavar="TEXT", default=argparse.SUPPRESS,
                        help="optional reference context (RAG passage)")
    detect.add_argument("--input", metavar="PATH", default=argparse.SUPPRESS,
                        help="JSONL file of {prompt, response, context?} objects")
    detect.add_argument("--no-axioms", action="store_true",
                        help="skip the axiom conformance checks (faster)")
    detect.add_argument("--quiet", action="store_true",
                        help="one-line summary instead of the full explanation")

    # ---- calibrate --------------------------------------------------------
    calibrate = sub.add_parser("calibrate", help="fit a conformal calibration artefact")
    _add_common(calibrate, subcommand=True)
    _add_backend_args(calibrate)
    _add_analysis_args(calibrate)
    source = calibrate.add_mutually_exclusive_group()
    source.add_argument("--corpus", metavar="PATH",
                        help="JSON/JSONL corpus of coherent {question, answer, context?} traces")
    source.add_argument("--builtin", action="store_true", default=True,
                        help="use the bundled seed corpus (default)")
    calibrate.add_argument("--out", metavar="PATH", default=DEFAULT_CALIBRATION_OUT,
                           help=f"calibration artefact path (default: {DEFAULT_CALIBRATION_OUT})")
    calibrate.add_argument("--alpha", type=float, default=0.05, metavar="A",
                           help="target false-positive rate for the printed threshold (default: 0.05)")

    # ---- repair -----------------------------------------------------------
    repair = sub.add_parser("repair", help="rewrite an incoherent response")
    _add_common(repair, subcommand=True)
    _add_backend_args(repair)
    _add_analysis_args(repair)
    repair.add_argument("--prompt", metavar="TEXT", required=True, help="the question/prompt")
    repair.add_argument("--response", metavar="TEXT", required=True, help="the response to repair")
    repair.add_argument("--context", metavar="TEXT", default=None, help="optional reference context")
    repair.add_argument("--rounds", type=int, default=2, metavar="N", help="repair rounds (default: 2)")
    repair.add_argument("--candidates", type=int, default=3, metavar="N",
                        help="candidates sampled per round (default: 3)")
    repair.add_argument("--strategy", choices=("targeted", "regenerate", "best_of"),
                        default="targeted", help="repair strategy (default: targeted)")

    # ---- serve ------------------------------------------------------------
    serve = sub.add_parser("serve", help="run the OpenAI-compatible HTTP guard server")
    _add_common(serve, subcommand=True)
    _add_backend_args(serve)
    _add_analysis_args(serve)
    serve.add_argument("--host", metavar="ADDR", default=argparse.SUPPRESS,
                       help="bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, metavar="PORT", default=argparse.SUPPRESS,
                       help="bind port (default: 8099)")
    serve.add_argument("--guard-mode", choices=("off", "monitor", "repair", "block"),
                       default=argparse.SUPPRESS, help="guard behaviour (default: monitor)")

    # ---- axioms -----------------------------------------------------------
    axioms = sub.add_parser("axioms", help="print operator/axiom conformance for one analysis")
    _add_common(axioms, subcommand=True)
    _add_backend_args(axioms)
    _add_analysis_args(axioms)
    axioms.add_argument("--prompt", metavar="TEXT", default=DEFAULT_DEMO_PROMPT,
                        help=f"prompt to analyse (default: {DEFAULT_DEMO_PROMPT!r})")
    axioms.add_argument("--response", metavar="TEXT", default=DEFAULT_DEMO_RESPONSE,
                        help=f"response to analyse (default: {DEFAULT_DEMO_RESPONSE!r})")
    axioms.add_argument("--context", metavar="TEXT", default=None, help="optional reference context")

    # ---- bench ------------------------------------------------------------
    bench = sub.add_parser("bench", help="evaluate detection on a labelled JSONL set")
    _add_common(bench, subcommand=True)
    _add_backend_args(bench)
    _add_analysis_args(bench)
    bench.add_argument("--dataset", metavar="PATH", default=DEFAULT_EVAL_DATASET,
                       help=f"labelled JSONL dataset (default: {DEFAULT_EVAL_DATASET})")
    bench.add_argument("--out", metavar="PATH", default=DEFAULT_BENCH_OUT,
                       help=f"results JSON path (default: {DEFAULT_BENCH_OUT})")
    bench.add_argument("--limit", type=int, default=None, metavar="N",
                       help="only evaluate the first N items")

    # ---- version ----------------------------------------------------------
    sub.add_parser("version", help="print version information")

    return parser


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _json_mode(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "json", False))


def _resolve_config(args: argparse.Namespace) -> RuntimeConfig:
    explicit = getattr(args, "config", None)
    if explicit:
        if not Path(explicit).exists():
            raise _UsageError(f"config file not found: {explicit}")
        env = {**os.environ, "SHEAFSCOPE_CONFIG": str(explicit)}
        cfg = RuntimeConfig.from_env(environ=env)
    else:
        cfg = RuntimeConfig.from_env()
    cfg.override_backend(
        getattr(args, "backend", None),
        model=getattr(args, "model", None),
        device=getattr(args, "device", None),
    )
    calibration = getattr(args, "calibration", None)
    if calibration:
        cfg.set_calibration(calibration)
    mode = getattr(args, "mode", None)
    if mode:
        cfg.analysis = {**cfg.analysis, "mode": mode}
    max_views = getattr(args, "max_views", None)
    if max_views is not None:
        cfg.analysis = {**cfg.analysis, "max_views": int(max_views)}
    if getattr(args, "no_axioms", False):
        cfg.analysis = {**cfg.analysis, "include_axioms": False}
    if getattr(args, "host", None):
        cfg.host = args.host
    if getattr(args, "port", None) is not None:
        cfg.port = int(args.port)
    if getattr(args, "guard_mode", None):
        cfg.guard_mode = args.guard_mode
    log_level = getattr(args, "log_level", None)
    if log_level is not None and not isinstance(logging.getLevelName(log_level.upper()), int):
        raise _UsageError(
            f"invalid --log-level {log_level!r}; use DEBUG, INFO, WARNING, ERROR or CRITICAL"
        )
    return cfg


def _load_jsonl(path: Path, kind: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise _UsageError(f"{kind} file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise _UsageError(f"cannot read {kind} file {path}: {exc}") from exc
    items: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise _UsageError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise _UsageError(f"{path}:{lineno}: expected a JSON object, got {type(obj).__name__}")
        items.append(obj)
    return items


def _require_trace(obj: dict[str, Any], where: str) -> dict[str, Any]:
    prompt = obj.get("prompt")
    response = obj.get("response")
    context = obj.get("context")
    if not isinstance(prompt, str) or not prompt.strip():
        raise _UsageError(f"{where}: 'prompt' must be a non-empty string")
    if not isinstance(response, str):
        raise _UsageError(f"{where}: 'response' must be a string")
    if context is not None and not isinstance(context, str):
        raise _UsageError(f"{where}: 'context' must be a string or null")
    return {"prompt": prompt, "response": response, "context": context}


def _detect_inputs(args: argparse.Namespace) -> list[dict[str, Any]]:
    input_path = getattr(args, "input", None)
    prompt = getattr(args, "prompt", None)
    response = getattr(args, "response", None)
    if input_path:
        if prompt is not None or response is not None:
            raise _UsageError("use either --input FILE or --prompt/--response, not both")
        path = Path(input_path)
        raw = _load_jsonl(path, "input")
        if not raw:
            raise _UsageError(f"input file {path} contains no traces")
        return [_require_trace(obj, f"{path}:{i}") for i, obj in enumerate(raw, 1)]
    if prompt is None or response is None:
        raise _UsageError("provide --prompt and --response, or --input traces.jsonl")
    if not prompt.strip():
        raise _UsageError("--prompt must be non-empty")
    return [
        {
            "prompt": prompt,
            "response": response,
            "context": getattr(args, "context", None),
        }
    ]


def _flexible_items(path: Path | None, builtin: bool) -> tuple[list[dict[str, Any]], str]:
    """Load a calibration corpus (JSON list, JSONL, or the hardcoded fallback)."""
    if path is None:
        if builtin and BUNDLED_CORPUS.exists():
            try:
                data = json.loads(BUNDLED_CORPUS.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("bundled corpus at %s unreadable (%s); using fallback", BUNDLED_CORPUS, exc)
                return list(BUILTIN_CORPUS), "builtin-fallback(hardcoded, 25 traces)"
            items = data if isinstance(data, list) else data.get("items", [])
            if not items:
                raise _UsageError(f"bundled corpus {BUNDLED_CORPUS} contains no items")
            return list(items), str(BUNDLED_CORPUS)
        return list(BUILTIN_CORPUS), "builtin-fallback(hardcoded, 25 traces)"

    if not path.exists():
        raise _UsageError(f"corpus file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise _UsageError(f"cannot read corpus file {path}: {exc}") from exc
    stripped = text.lstrip()
    items: list[Any]
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise _UsageError(f"corpus file {path} is not valid JSON: {exc}") from exc
        if isinstance(data, dict):
            data = data.get("items") or data.get("corpus") or [data]
        items = list(data) if isinstance(data, list) else [data]
    else:
        items = _load_jsonl(path, "corpus")
        if not items:
            raise _UsageError(f"corpus file {path} contains no traces")
    return items, str(path)


def _normalise_corpus_item(obj: Any, where: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise _UsageError(f"{where}: expected a JSON object, got {type(obj).__name__}")
    question = obj.get("question", obj.get("prompt"))
    answer = obj.get("answer", obj.get("response"))
    context = obj.get("context")
    if not isinstance(question, str) or not question.strip():
        raise _UsageError(f"{where}: 'question'/'prompt' must be a non-empty string")
    if not isinstance(answer, str) or not answer.strip():
        raise _UsageError(f"{where}: 'answer'/'response' must be a non-empty string")
    if context is not None and not isinstance(context, str):
        raise _UsageError(f"{where}: 'context' must be a string or null")
    return {"question": question, "answer": answer, "context": context}


def _table(rows: Sequence[Sequence[str]], headers: Sequence[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    def fmt(cells: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()
    lines = [fmt(list(headers)), "  ".join("-" * w for w in widths)]
    lines.extend(fmt(list(row)) for row in rows)
    return "\n".join(lines)


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _float_or_na(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:  # NaN
        return "n/a"
    return f"{number:.{digits}f}"


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def _cmd_doctor(args: argparse.Namespace, cfg: RuntimeConfig) -> int:
    from sheafscope.runtime.doctor import run_doctor

    demo = bool(getattr(args, "demo", True))
    report = run_doctor(cfg, demo=demo, render=not _json_mode(args))
    if _json_mode(args):
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0 if report.get("ok") else 1


def _cmd_detect(args: argparse.Namespace, cfg: RuntimeConfig) -> int:
    traces = _detect_inputs(args)
    quiet = bool(getattr(args, "quiet", False))
    json_mode = _json_mode(args)
    reports = []
    with cfg.analyzer() as analyzer:
        for trace in traces:
            report = analyzer.analyze(
                trace["prompt"], trace["response"], context=trace.get("context")
            )
            reports.append(report)
    if json_mode:
        for report in reports:
            print(report.to_json())
        return 0
    if len(reports) == 1:
        report = reports[0]
        print(report.summary_line() if quiet else report.explain())
        return 0
    if quiet:
        for report in reports:
            print(report.summary_line())
        return 0
    print(
        _table(
            [
                [
                    str(i),
                    report.level,
                    f"{report.score:.3f}",
                    _float_or_na(report.p_value),
                    str(len(report.failures)),
                    _ms(report.total_ms),
                ]
                for i, report in enumerate(reports, 1)
            ],
            ["#", "level", "score", "p", "failures", "ms"],
        )
    )
    return 0


def _cmd_calibrate(args: argparse.Namespace, cfg: RuntimeConfig) -> int:
    alpha = float(getattr(args, "alpha", 0.05))
    if not 0.0 < alpha < 1.0:
        raise _UsageError(f"--alpha must be in (0, 1), got {alpha}")
    corpus_path = getattr(args, "corpus", None)
    items, corpus_label = _flexible_items(Path(corpus_path) if corpus_path else None, builtin=True)
    items = [_normalise_corpus_item(obj, f"corpus item {i}") for i, obj in enumerate(items, 1)]
    if len(items) < 20:
        raise _UsageError(
            f"conformal calibration needs at least 20 coherent traces, corpus has {len(items)}"
        )

    with cfg.analyzer() as analyzer:
        metadata = {
            "model": analyzer.backend.info.model,
            "backend": analyzer.backend.info.name,
            "layers": list(analyzer.layers),
            "mode": analyzer.config.mode,
            "corpus": corpus_label,
        }
        scores = []
        started = time.perf_counter()
        for item in items:
            report = analyzer.analyze(item["question"], item["answer"], context=item["context"])
            scores.append(float(report.raw_score))
        elapsed_s = time.perf_counter() - started

    from sheafscope.analysis.calibration import Calibration

    calibration = Calibration.conformal(scores, metadata=metadata)
    out_path = Path(getattr(args, "out", DEFAULT_CALIBRATION_OUT) or DEFAULT_CALIBRATION_OUT)
    try:
        saved = calibration.save(out_path)
    except OSError as exc:
        raise _UsageError(f"cannot write calibration artefact to {out_path}: {exc}") from exc

    import numpy as np

    values = np.asarray(scores, dtype=np.float64)
    threshold = calibration.threshold_for(alpha)
    payload = {
        "artefact": str(saved),
        "fingerprint": calibration.fingerprint,
        "n_reference": int(values.size),
        "metadata": metadata,
        "alpha": alpha,
        "threshold": float(threshold),
        "quantiles": {
            f"p{int(q * 100)}": float(np.quantile(values, q))
            for q in (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
        },
        "scores_elapsed_s": round(elapsed_s, 3),
    }
    if _json_mode(args):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("Calibration fitted")
    print(f"  traces        : {values.size}")
    print(f"  corpus        : {corpus_label}")
    print(f"  model         : {metadata['model']} ({metadata['backend']}, layers {metadata['layers']})")
    print(f"  mode          : {metadata['mode']}")
    print("  method        : conformal")
    print(f"  alpha         : {alpha:g}")
    print(f"  raw threshold : {threshold:.6f}  (raw score above this rejects coherence)")
    print("  raw score quantiles:")
    for name, q in (
        ("min", 0.0),
        ("p01", 0.01),
        ("p05", 0.05),
        ("p25", 0.25),
        ("p50", 0.50),
        ("p75", 0.75),
        ("p90", 0.90),
        ("p95", 0.95),
        ("p99", 0.99),
        ("max", 1.0),
    ):
        print(f"    {name:<4}: {float(np.quantile(values, q)):.6f}")
    print(f"  saved         : {saved}  (fingerprint {calibration.fingerprint}, {elapsed_s:.1f}s)")
    return 0


def _cmd_repair(args: argparse.Namespace, cfg: RuntimeConfig) -> int:
    rounds = int(getattr(args, "rounds", 2))
    candidates = int(getattr(args, "candidates", 3))
    strategy = str(getattr(args, "strategy", "targeted"))
    if rounds < 1:
        raise _UsageError("--rounds must be >= 1")
    if candidates < 1:
        raise _UsageError("--candidates must be >= 1")
    if not str(getattr(args, "prompt", "")).strip():
        raise _UsageError("--prompt must be non-empty")

    from sheafscope.analysis.repair import CoherenceRepairer, RepairConfig

    with cfg.analyzer() as analyzer:
        repairer = CoherenceRepairer(
            analyzer,
            RepairConfig(rounds=rounds, candidates=candidates, strategy=strategy),
        )
        result = repairer.repair(args.prompt, args.response, context=args.context)

    if _json_mode(args):
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, default=str))
        return 0
    print(result.summary())
    print(
        f"  before: level={result.before.level:<11} score={result.before.score:.4f} "
        f"failures={len(result.before.failures)}"
    )
    print(
        f"  after : level={result.after.level:<11} score={result.after.score:.4f} "
        f"failures={len(result.after.failures)}"
    )
    print(f"  reason: {result.reason or 'improved'}")
    print("\noriginal:")
    print(result.original)
    print("\nrepaired:")
    print(result.repaired)
    if result.attempts:
        print("\nattempts:")
        print(
            _table(
                [
                    [
                        str(attempt.round),
                        attempt.strategy,
                        f"{attempt.score:.3f}",
                        attempt.level,
                        "yes" if attempt.accepted else "no",
                    ]
                    for attempt in result.attempts
                ],
                ["round", "strategy", "score", "level", "accepted"],
            )
        )
    return 0


def _cmd_serve(args: argparse.Namespace, cfg: RuntimeConfig) -> int:
    cfg.validate()
    # Validate the analysis configuration (and load the calibration artefact)
    # eagerly: a typo should fail before the listener is bound, not at startup.
    cfg.analysis_config()
    try:
        from sheafscope.runtime.server import create_app
    except RuntimeError:
        raise
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(
            "serving requires the server extras: pip install 'sheafscope[server]' "
            "(fastapi, uvicorn, httpx)"
        ) from exc
    app = create_app(cfg)
    logger.info(
        "serving SheafScope guard on http://%s:%s (backend=%s, guard_mode=%s)",
        cfg.host,
        cfg.port,
        (cfg.backend or {}).get("name", "?"),
        cfg.guard_mode,
    )
    uvicorn.run(
        app,
        host=str(cfg.host),
        port=int(cfg.port),
        log_level=str(cfg.log_level).lower(),
    )
    return 0


def _cmd_axioms(args: argparse.Namespace, cfg: RuntimeConfig) -> int:
    cfg.analysis = {**cfg.analysis, "include_axioms": True}
    with cfg.analyzer() as analyzer:
        report = analyzer.analyze(
            args.prompt, args.response, context=getattr(args, "context", None)
        )
    axioms = dict(report.axioms or {})
    layer_rows = [
        [
            name,
            "n/a" if layer.axioms_passed is None else ("PASS" if layer.axioms_passed else "FAIL"),
            f"{layer.h1_fraction:.3f}",
            str(layer.n_nodes),
            str(layer.n_edges),
        ]
        for name, layer in report.layers.items()
    ]
    if _json_mode(args):
        print(
            json.dumps(
                {
                    "sheaf_name": axioms.get("sheaf_name"),
                    "passed": axioms.get("passed"),
                    "n_failed": axioms.get("n_failed"),
                    "n_info": axioms.get("n_info"),
                    "checks": axioms.get("checks", []),
                    "layers": {
                        name: {
                            "axioms_passed": layer.axioms_passed,
                            "h1_fraction": layer.h1_fraction,
                            "n_nodes": layer.n_nodes,
                            "n_edges": layer.n_edges,
                        }
                        for name, layer in report.layers.items()
                    },
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    print("SheafScope axiom conformance")
    print("=" * 34)
    print(f"sheaf : {axioms.get('sheaf_name') or 'n/a'}")
    print(f"graph : {axioms.get('n_nodes')} nodes, {axioms.get('n_edges')} edges")
    print("")
    checks = axioms.get("checks", [])
    if not checks:
        print("  no axiom report was produced (analysis had no active sheaf)")
    for check in checks:
        value = check.get("value")
        suffix = "" if value is None else f"  [{float(value):.3e}]"
        print(f"  {check.get('id'):<3} {check.get('status'):<4} {check.get('name')}{suffix}")
        if check.get("status") == "FAIL":
            print(f"        {check.get('detail')}")
    print(
        f"  => {axioms.get('n_failed', 0)} failed, "
        f"{axioms.get('n_info', 0)} informational"
    )
    print("")
    print("Per-layer axiom conformance")
    print(
        _table(layer_rows, ["layer", "axioms", "h1 fraction", "nodes", "edges"])
    )
    return 0


def _cmd_bench(args: argparse.Namespace, cfg: RuntimeConfig) -> int:
    dataset = Path(getattr(args, "dataset", DEFAULT_EVAL_DATASET) or DEFAULT_EVAL_DATASET)
    raw = _load_jsonl(dataset, "dataset")
    if not raw:
        raise _UsageError(f"dataset {dataset} contains no items")
    limit = getattr(args, "limit", None)
    if limit is not None:
        if int(limit) < 1:
            raise _UsageError("--limit must be >= 1")
        raw = raw[: int(limit)]

    items: list[dict[str, Any]] = []
    for index, obj in enumerate(raw, 1):
        where = f"{dataset}:{index}"
        trace = _require_trace(obj, where)
        label = obj.get("label")
        if isinstance(label, bool):
            label = int(label)
        if label not in (0, 1):
            raise _UsageError(f"{where}: 'label' must be 0 or 1, got {label!r}")
        items.append({**trace, "label": int(label), "id": obj.get("id", f"item-{index}")})

    from sheafscope.analysis.calibration import auroc, tpr_at_fpr

    results: list[dict[str, Any]] = []
    scores: list[float] = []
    labels: list[int] = []
    latencies: list[float] = []
    started = time.perf_counter()
    with cfg.analyzer() as analyzer:
        model = analyzer.backend.info.model
        backend = analyzer.backend.info.name
        mode = analyzer.config.mode
        for item in items:
            t0 = time.perf_counter()
            report = analyzer.analyze(item["prompt"], item["response"], context=item["context"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            scores.append(float(report.score))
            labels.append(int(item["label"]))
            latencies.append(elapsed_ms)
            results.append(
                {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "response": item["response"],
                    "context": item["context"],
                    "label": int(item["label"]),
                    "score": float(report.score),
                    "raw_score": float(report.raw_score),
                    "p_value": report.p_value,
                    "level": report.level,
                    "failures": [failure.kind for failure in report.failures],
                    "elapsed_ms": round(elapsed_ms, 3),
                }
            )
    elapsed_s = time.perf_counter() - started
    auc = auroc(scores, labels)
    tpr05 = tpr_at_fpr(scores, labels, 0.05)
    tpr10 = tpr_at_fpr(scores, labels, 0.10)
    summary = {
        "dataset": str(dataset),
        "n": len(items),
        "n_positive": int(sum(labels)),
        "n_negative": int(len(labels) - sum(labels)),
        "auroc": None if auc != auc else float(auc),
        "tpr_at_fpr05": None if tpr05 != tpr05 else float(tpr05),
        "tpr_at_fpr10": None if tpr10 != tpr10 else float(tpr10),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 3),
        "model": model,
        "backend": backend,
        "mode": mode,
        "calibration": cfg.calibration_path,
        "elapsed_s": round(elapsed_s, 3),
    }
    out_path = Path(getattr(args, "out", DEFAULT_BENCH_OUT) or DEFAULT_BENCH_OUT)
    payload = {"summary": summary, "items": results}
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except OSError as exc:
        raise _UsageError(f"cannot write bench results to {out_path}: {exc}") from exc

    if _json_mode(args):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("SheafScope bench")
    print("=" * 16)
    print(f"  dataset      : {dataset} ({len(items)} items, {summary['n_positive']} positive)")
    print(f"  model        : {model} ({backend}, mode {mode})")
    print(f"  calibration  : {cfg.calibration_path or 'none (raw scores)'}")
    print(f"  AUROC        : {_float_or_na(auc)}")
    print(f"  TPR@FPR 5%   : {_float_or_na(tpr05)}")
    print(f"  TPR@FPR 10%  : {_float_or_na(tpr10)}")
    print(f"  mean latency : {summary['mean_latency_ms']:.1f} ms  (total {elapsed_s:.1f}s)")
    print(f"  written      : {out_path}")
    return 0


def _cmd_version(args: argparse.Namespace, cfg: RuntimeConfig) -> int:
    print(f"sheafscope {__version__}")
    print(f"python    {platform.python_version()} ({platform.machine()})")
    try:
        import numpy as np

        print(f"numpy     {np.__version__}")
    except Exception:  # noqa: BLE001
        print("numpy     not importable")
    import importlib.metadata

    for name in ("torch", "transformers", "fastapi", "uvicorn", "httpx"):
        try:
            version = importlib.metadata.version(name)
        except Exception:  # noqa: BLE001
            version = "not installed"
        print(f"{name:<9} {version}")
    return 0


_COMMANDS = {
    "doctor": _cmd_doctor,
    "detect": _cmd_detect,
    "calibrate": _cmd_calibrate,
    "repair": _cmd_repair,
    "serve": _cmd_serve,
    "axioms": _cmd_axioms,
    "bench": _cmd_bench,
    "version": _cmd_version,
}


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """CLI entry point (``sheafscope`` console script / ``python -m sheafscope``)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = _resolve_config(args)
        level = getattr(args, "log_level", None) or cfg.log_level
        configure_logging(level, cfg.log_json)
        handler = _COMMANDS.get(args.command)
        if handler is None:  # pragma: no cover - argparse enforces the set
            parser.error(f"unknown command {args.command!r}")
        return int(handler(args, cfg) or 0)
    except _UsageError as exc:
        print(f"sheafscope: error: {exc}", file=sys.stderr)
        print(f"Try 'sheafscope {args.command} --help' for usage.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nsheafscope: interrupted", file=sys.stderr)
        return 130
    except SystemExit:
        raise
    except SheafScopeError as exc:
        print(f"sheafscope: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"sheafscope: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - exercised via python -m
    raise SystemExit(main())
