"""``sheafscope doctor``: prove the installation actually works.

The doctor is deliberately paranoid: it collects facts about the interpreter,
the hardware, the optional acceleration stack, the backend and the calibration
artefact, then (unless disabled) runs one real end-to-end analysis on the loaded
backend.  Every probe is isolated, so a broken GPU stack or a missing calibration
file degrades one line of the report instead of crashing it.

``run_doctor`` never raises; it returns a nested, JSON-serialisable dict and
renders a Rich (or plain-text) report for humans.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import sys
import time
from typing import Any, TextIO

from sheafscope import __version__
from sheafscope.runtime.config import RuntimeConfig

DEMO_PROMPT = "What is 2 + 2?"
DEMO_RESPONSE = "4"


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None




def _ram_stats() -> dict[str, Any]:
    """Total/available RAM in GiB, best-effort across macOS/Linux."""
    total: int | None = None
    available: int | None = None
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        total, available = int(vm.total), int(vm.available)
    except Exception:
        try:
            if sys.platform.startswith("linux"):
                info: dict[str, int] = {}
                with open("/proc/meminfo", encoding="utf-8") as fh:
                    for line in fh:
                        key, _, rest = line.partition(":")
                        parts = rest.split()
                        if parts:
                            info[key.strip()] = int(parts[0]) * 1024
                total = info.get("MemTotal")
                available = info.get("MemAvailable")
            else:
                total = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        except Exception:
            pass
    return {
        "total_gb": round(total / 2**30, 2) if total else None,
        "available_gb": round(available / 2**30, 2) if available else None,
    }


def _torch_info() -> dict[str, Any]:
    meta_version = _package_version("torch")
    out: dict[str, Any] = {
        "installed": meta_version is not None,
        "version": meta_version,
        "importable": False,
        "cuda_available": False,
        "mps_available": False,
        "device": "cpu",
        "devices": [],
    }
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["importable"] = True
    out["version"] = str(getattr(torch, "__version__", meta_version))
    try:
        cuda = bool(torch.cuda.is_available())
        out["cuda_available"] = cuda
        if cuda:
            devices = []
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append(
                    {
                        "index": index,
                        "name": str(props.name),
                        "total_memory_gb": round(float(props.total_memory) / 2**30, 2),
                        "capability": f"{props.major}.{props.minor}",
                    }
                )
            out["devices"] = devices
            total = sum(d["total_memory_gb"] for d in devices)
            out["cuda_total_memory_gb"] = round(total, 2)
    except Exception as exc:  # noqa: BLE001
        out["cuda_error"] = f"{type(exc).__name__}: {exc}"
    try:
        mps = getattr(torch.backends, "mps", None)
        out["mps_available"] = bool(mps and mps.is_available())
    except Exception as exc:  # noqa: BLE001
        out["mps_error"] = f"{type(exc).__name__}: {exc}"
    out["device"] = "cuda" if out["cuda_available"] else ("mps" if out["mps_available"] else "cpu")
    return out


def _transformers_info() -> dict[str, Any]:
    """Presence/version of ``transformers`` without paying for a full import.

    The doctor is a fast diagnostic; importing ``transformers`` (~2 s) for a
    version string is not worth it.  The backend load below exercises the import
    for real when the ``hf`` backend is selected.
    """
    version = _package_version("transformers")
    try:
        import importlib.util

        present = importlib.util.find_spec("transformers") is not None
    except Exception:  # noqa: BLE001 - broken installs are a finding, not a crash
        present = version is not None
    return {
        "installed": version is not None,
        "version": version,
        "importable": present,
        "error": None if present else "transformers is not installed",
    }


def _calibration_info(config: RuntimeConfig, backend: Any) -> dict[str, Any]:
    path = config.calibration_path
    info: dict[str, Any] = {"configured": bool(path), "path": path, "loaded": False}
    if not path:
        info["message"] = "no calibration configured (raw, model-specific scores)"
        return info
    try:
        from sheafscope.analysis.calibration import Calibration

        cal = Calibration.load(path)
    except Exception as exc:  # noqa: BLE001 - any failure is a doctor finding
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    model = None
    try:
        if backend is not None:
            model = backend.info.model
    except Exception:
        model = None
    compatible: bool | None = None
    message = ""
    if model:
        try:
            compatible, message = cal.check_compatible(model)
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
    info.update(
        {
            "loaded": True,
            "method": cal.method,
            "fingerprint": cal.fingerprint,
            "n_reference": int(cal.reference_scores.size),
            "metadata": dict(cal.metadata),
            "model": model,
            "compatible": compatible,
            "message": message,
        }
    )
    return info


def _demo_analysis(config: RuntimeConfig, backend: Any) -> dict[str, Any]:
    demo: dict[str, Any] = {
        "requested": True,
        "ok": False,
        "prompt": DEMO_PROMPT,
        "response": DEMO_RESPONSE,
    }
    if backend is None:
        demo["error"] = "backend not loaded"
        return demo
    try:
        from sheafscope.analysis.analyzer import CoherenceAnalyzer

        analyzer = CoherenceAnalyzer(backend, config.analysis_config())
        started = time.perf_counter()
        report = analyzer.analyze(DEMO_PROMPT, DEMO_RESPONSE)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        demo.update(
            {
                "ok": True,
                "score": round(float(report.score), 6),
                "raw_score": round(float(report.raw_score), 6),
                "level": report.level,
                "severity": report.severity,
                "p_value": report.p_value,
                "elapsed_ms": round(elapsed_ms, 2),
                "timing_ms": dict(report.timing_ms),
                "n_failures": len(report.failures),
                "failures": [f.kind for f in report.failures[:5]],
                "active_layers": [name for name, layer in report.layers.items() if layer.active],
                "capabilities": dict(analyzer.capabilities),
                "warnings": list(report.warnings),
            }
        )
    except Exception as exc:  # noqa: BLE001 - the doctor reports, never raises
        demo["error"] = f"{type(exc).__name__}: {exc}"
    return demo


def run_doctor(
    config: RuntimeConfig | None = None,
    *,
    demo: bool = True,
    render: bool = True,
    stream: TextIO | None = None,
) -> dict[str, Any]:
    """Collect a full installation report and (optionally) render it.

    Parameters
    ----------
    config:
        Runtime configuration; ``None`` means :meth:`RuntimeConfig.from_env`.
    demo:
        Run one tiny end-to-end analysis on the loaded backend.
    render:
        Print the human-readable report (Rich when available, plain otherwise).
    stream:
        Output stream for the rendered report (default: stdout).
    """
    started = time.perf_counter()
    errors: list[str] = []
    report: dict[str, Any] = {
        "ok": False,
        "version": __version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": {},
        "platform": {},
        "hardware": {},
        "packages": {},
        "backend": {},
        "capabilities": {},
        "calibration": {},
        "demo": {"requested": bool(demo), "ok": False},
        "errors": errors,
    }

    try:
        cfg = config if config is not None else RuntimeConfig.from_env()
    except Exception as exc:  # noqa: BLE001 - e.g. broken config file
        cfg = RuntimeConfig()
        errors.append(f"config: {type(exc).__name__}: {exc}")

    # -- interpreter / platform ---------------------------------------------
    try:
        report["python"] = {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "prefix": sys.prefix,
        }
    except Exception as exc:  # noqa: BLE001
        errors.append(f"python: {type(exc).__name__}: {exc}")
    try:
        report["platform"] = {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
        }
    except Exception as exc:  # noqa: BLE001
        errors.append(f"platform: {type(exc).__name__}: {exc}")
    try:
        report["hardware"] = {"cpu_count": os.cpu_count(), **_ram_stats()}
    except Exception as exc:  # noqa: BLE001
        errors.append(f"hardware: {type(exc).__name__}: {exc}")

    # -- packages -----------------------------------------------------------
    try:
        import numpy as np

        numpy_version: str | None = np.__version__
    except Exception:  # noqa: BLE001
        numpy_version = _package_version("numpy")
    report["packages"] = {
        "numpy": numpy_version,
        "torch": _torch_info(),
        "transformers": _transformers_info(),
    }

    # -- backend ------------------------------------------------------------
    backend: Any = None
    backend_info: dict[str, Any] | None = None
    try:
        backend = cfg.build_backend()
        backend_info = backend.info.to_dict()
        report["backend"] = {
            "spec": dict(cfg.backend or {}),
            "loaded": True,
            "info": backend_info,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        report["backend"] = {
            "spec": dict(cfg.backend or {}),
            "loaded": False,
            "info": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
        errors.append(f"backend: {type(exc).__name__}: {exc}")

    # -- capability matrix ---------------------------------------------------
    try:
        from sheafscope.backends.base import CAPABILITIES

        available = set(backend_info.get("capabilities", [])) if backend_info else set()
        report["capabilities"] = {
            cap: cap in available for cap in sorted(set(CAPABILITIES) | available)
        }
    except Exception as exc:  # noqa: BLE001
        errors.append(f"capabilities: {type(exc).__name__}: {exc}")

    # -- calibration ---------------------------------------------------------
    report["calibration"] = _calibration_info(cfg, backend)

    # -- demo analysis -------------------------------------------------------
    if demo:
        report["demo"] = _demo_analysis(cfg, backend)
        if not report["demo"].get("ok"):
            errors.append(f"demo: {report['demo'].get('error', 'failed')}")

    # -- teardown ------------------------------------------------------------
    if backend is not None:
        try:
            backend.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"backend.close: {type(exc).__name__}: {exc}")

    report["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    report["ok"] = bool(report["backend"].get("loaded")) and (
        not demo or bool(report["demo"].get("ok"))
    )
    if render:
        try:
            render_doctor(report, stream=stream)
        except Exception as exc:  # noqa: BLE001 - rendering must never hide the data
            print(f"doctor: could not render report ({type(exc).__name__}: {exc})", file=stream or sys.stdout)
            print(json.dumps(report, indent=2, default=str), file=stream or sys.stdout)
    return report


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _fmt(value: Any, default: str = "n/a") -> str:
    if value is None or value == "":
        return default
    return str(value)


def _demo_summary(report: dict[str, Any]) -> list[tuple[str, str]]:
    demo = report.get("demo") or {}
    rows = [("requested", "yes" if demo.get("requested") else "no")]
    if not demo.get("requested"):
        return rows
    rows.append(("status", "OK" if demo.get("ok") else "FAILED"))
    if demo.get("ok"):
        rows.extend(
            [
                ("prompt / response", f"{demo.get('prompt')!r} / {demo.get('response')!r}"),
                ("score", f"{demo.get('score')} ({demo.get('level')}, raw {demo.get('raw_score')})"),
                ("failures", str(demo.get("n_failures"))),
                ("active layers", ", ".join(demo.get("active_layers") or []) or "none"),
                ("elapsed", f"{demo.get('elapsed_ms')} ms"),
            ]
        )
    elif demo.get("error"):
        rows.append(("error", str(demo["error"])))
    return rows


def render_doctor(report: dict[str, Any], stream: TextIO | None = None) -> str:
    """Render the doctor report as text (Rich when available, else plain)."""
    out = stream if stream is not None else sys.stdout
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
    except Exception:  # pragma: no cover - rich is an optional nicety
        text = _render_plain(report)
        print(text, file=out)
        return text

    console = Console(file=out, force_terminal=False, width=110, highlight=False, record=True)
    ok = bool(report.get("ok"))
    title = "[bold green]SheafScope doctor — OK[/]" if ok else "[bold red]SheafScope doctor — ISSUES FOUND[/]"
    console.print(
        Panel.fit(
            f"{title}\n[dim]sheafscope {report.get('version', '?')} · "
            f"{report.get('timestamp', '')} · {report.get('elapsed_ms', 0)} ms[/]",
            border_style="green" if ok else "red",
        )
    )

    # system + packages
    system = Table(title="System", title_justify="left", show_header=True, header_style="bold")
    system.add_column("item", style="cyan", no_wrap=True)
    system.add_column("value")
    py = report.get("python") or {}
    plat = report.get("platform") or {}
    hw = report.get("hardware") or {}
    pkgs = report.get("packages") or {}
    torch_info = pkgs.get("torch") or {}
    system.add_row("python", f"{py.get('version', '?')} ({py.get('implementation', '?')})")
    system.add_row("platform", f"{plat.get('system', '?')} {plat.get('release', '?')} ({plat.get('machine', '?')})")
    system.add_row("cpu", _fmt(hw.get("cpu_count")))
    system.add_row(
        "ram",
        f"{_fmt(hw.get('total_gb'))} GiB total / {_fmt(hw.get('available_gb'))} GiB available",
    )
    system.add_row("numpy", _fmt(pkgs.get("numpy")))
    system.add_row(
        "torch",
        f"{_fmt(torch_info.get('version'))} (device: {_fmt(torch_info.get('device'), 'cpu')}, "
        f"cuda: {torch_info.get('cuda_available')}, mps: {torch_info.get('mps_available')})",
    )
    system.add_row("transformers", _fmt((pkgs.get("transformers") or {}).get("version")))
    console.print(system)

    # backend + capabilities
    backend = report.get("backend") or {}
    info = backend.get("info") or {}
    be = Table(title="Backend", title_justify="left", show_header=True, header_style="bold")
    be.add_column("item", style="cyan", no_wrap=True)
    be.add_column("value")
    be.add_row("spec", json.dumps(backend.get("spec") or {}))
    be.add_row("status", "loaded" if backend.get("loaded") else f"FAILED — {backend.get('error')}")
    if info:
        be.add_row("name / model", f"{info.get('name')} / {info.get('model')}")
        be.add_row("device / dtype", f"{info.get('device')} / {info.get('dtype')}")
        be.add_row("hidden / layers / vocab", f"{info.get('hidden_dim')} / {info.get('n_layers')} / {info.get('vocab_size')}")
    caps = report.get("capabilities") or {}
    if caps:
        be.add_row(
            "capabilities",
            "  ".join(f"{'[green]✓[/]' if v else '[red]✗[/]'} {k}" for k, v in caps.items()),
        )
    console.print(be)

    # calibration
    cal = report.get("calibration") or {}
    ct = Table(title="Calibration", title_justify="left", show_header=True, header_style="bold")
    ct.add_column("item", style="cyan", no_wrap=True)
    ct.add_column("value")
    if cal.get("configured"):
        ct.add_row("path", _fmt(cal.get("path")))
        if cal.get("loaded"):
            ct.add_row("method / fingerprint", f"{cal.get('method')} / {cal.get('fingerprint')}")
            ct.add_row("reference traces", str(cal.get("n_reference")))
            ct.add_row(
                "model match",
                _fmt(cal.get("compatible")) + (f" — {cal.get('message')}" if cal.get("message") else ""),
            )
        else:
            ct.add_row("status", f"FAILED — {cal.get('error')}")
    else:
        ct.add_row("status", "none (raw scores; run `sheafscope calibrate`)")
    console.print(ct)

    # demo
    dt = Table(title="End-to-end demo", title_justify="left", show_header=True, header_style="bold")
    dt.add_column("item", style="cyan", no_wrap=True)
    dt.add_column("value")
    for key, value in _demo_summary(report):
        dt.add_row(key, value)
    console.print(dt)

    errors = report.get("errors") or []
    if errors:
        console.print(Panel("\n".join(f"• {e}" for e in errors), title="[red]Findings[/]", border_style="red"))
    text = console.export_text()
    return text


def _render_plain(report: dict[str, Any]) -> str:
    lines: list[str] = []
    ok = bool(report.get("ok"))
    lines.append("=" * 62)
    lines.append(f"SheafScope doctor — {'OK' if ok else 'ISSUES FOUND'}")
    lines.append(
        f"sheafscope {report.get('version', '?')} · {report.get('timestamp', '')} · "
        f"{report.get('elapsed_ms', 0)} ms"
    )
    lines.append("=" * 62)
    py = report.get("python") or {}
    plat = report.get("platform") or {}
    hw = report.get("hardware") or {}
    pkgs = report.get("packages") or {}
    torch_info = pkgs.get("torch") or {}
    lines.append("\n[system]")
    lines.append(f"  python       : {py.get('version')} ({py.get('implementation')})")
    lines.append(f"  platform     : {plat.get('system')} {plat.get('release')} ({plat.get('machine')})")
    lines.append(f"  cpu          : {_fmt(hw.get('cpu_count'))}")
    lines.append(
        f"  ram          : {_fmt(hw.get('total_gb'))} GiB total / "
        f"{_fmt(hw.get('available_gb'))} GiB available"
    )
    lines.append(f"  numpy        : {_fmt(pkgs.get('numpy'))}")
    lines.append(
        f"  torch        : {_fmt(torch_info.get('version'))} "
        f"(device: {_fmt(torch_info.get('device'), 'cpu')}, cuda: {torch_info.get('cuda_available')}, "
        f"mps: {torch_info.get('mps_available')})"
    )
    lines.append(f"  transformers : {_fmt((pkgs.get('transformers') or {}).get('version'))}")

    backend = report.get("backend") or {}
    info = backend.get("info") or {}
    lines.append("\n[backend]")
    lines.append(f"  spec         : {json.dumps(backend.get('spec') or {})}")
    lines.append(
        "  status       : "
        + ("loaded" if backend.get("loaded") else f"FAILED — {backend.get('error')}")
    )
    if info:
        lines.append(f"  name / model : {info.get('name')} / {info.get('model')}")
        lines.append(f"  device/dtype : {info.get('device')} / {info.get('dtype')}")
        lines.append(
            f"  hidden/layers/vocab: {info.get('hidden_dim')} / {info.get('n_layers')} / {info.get('vocab_size')}"
        )
    caps = report.get("capabilities") or {}
    if caps:
        lines.append("  capabilities : " + "  ".join(f"{'✓' if v else '✗'} {k}" for k, v in caps.items()))

    cal = report.get("calibration") or {}
    lines.append("\n[calibration]")
    if cal.get("configured"):
        lines.append(f"  path         : {cal.get('path')}")
        if cal.get("loaded"):
            lines.append(f"  method       : {cal.get('method')} (fingerprint {cal.get('fingerprint')})")
            lines.append(f"  reference    : {cal.get('n_reference')} traces")
            lines.append(
                f"  model match  : {cal.get('compatible')} {cal.get('message') or ''}".rstrip()
            )
        else:
            lines.append(f"  status       : FAILED — {cal.get('error')}")
    else:
        lines.append("  status       : none (raw scores; run `sheafscope calibrate`)")

    lines.append("\n[demo]")
    for key, value in _demo_summary(report):
        lines.append(f"  {key:<20}: {value}")

    errors = report.get("errors") or []
    if errors:
        lines.append("\n[findings]")
        for error in errors:
            lines.append(f"  ! {error}")
    lines.append("")
    return "\n".join(lines)


__all__ = ["DEMO_PROMPT", "DEMO_RESPONSE", "render_doctor", "run_doctor"]
