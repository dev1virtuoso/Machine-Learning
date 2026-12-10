"""Telemetry and run artifacts for a deployment.

Two constraints shape this module:

* the control path must never block on I/O, so :class:`JsonlTelemetry` writes from
  a background thread through a *bounded* queue and drops records when the queue is
  full (a dropped telemetry line is always preferable to a late servo command);
* a run must be auditable after the fact, so every record carries a monotonic
  timestamp and the run directory is self-describing (config + certificate + ticks +
  decisions + events + summary).

Nothing here is required for control: :class:`NullTelemetry` is the default in tests
and in any deployment that does not want to write to disk.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Protocol, runtime_checkable

import numpy as np

from ..api import AdapterVersion, TickReport
from ...utils import get_logger

__all__ = [
    "TelemetrySink",
    "NullTelemetry",
    "JsonlTelemetry",
    "RunArtifacts",
    "Heartbeat",
    "PrometheusExporter",
    "JsonlWriter",
]


# --------------------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------------------
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float):
        # JSON has no NaN/Inf; a non-finite metric is "not measured", not "zero".
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "to_dict"):
        return _jsonable(obj.to_dict())
    return repr(obj)


class JsonlWriter:
    """Append-only JSONL writer that is safe to call from multiple threads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = open(self.path, "a", encoding="utf-8")
        self.count = 0

    def write(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(_jsonable(record), separators=(",", ":"), allow_nan=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()
            self.count += 1

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


@dataclass
class RunArtifacts:
    """Self-describing directory for one deployment run."""

    root: Path
    _writers: Dict[str, JsonlWriter] = field(default_factory=dict)

    def __init__(self, root: str | Path, *, name: str = "", config: Any = None) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = Path(root) / (f"{name}-{stamp}" if name else stamp)
        base.mkdir(parents=True, exist_ok=True)
        self.root = base
        self._writers = {}
        if config is not None:
            self.write_json("config.json", config.to_dict() if hasattr(config, "to_dict") else config)
        self.write_json("run.json", {"created_ns": time.time_ns(), "name": name, "dir": str(base)})

    # -- primitives --------------------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.root / name

    def write_json(self, name: str, payload: Any) -> Path:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(_jsonable(payload), indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(path)
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def writer(self, name: str) -> JsonlWriter:
        if name not in self._writers:
            self._writers[name] = JsonlWriter(self.path(name))
        return self._writers[name]

    def close(self) -> None:
        for w in self._writers.values():
            w.close()
        self._writers.clear()

    def __enter__(self) -> "RunArtifacts":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------------------
# Sinks
# --------------------------------------------------------------------------------------
@runtime_checkable
class TelemetrySink(Protocol):
    def tick(self, report: TickReport) -> None: ...
    def event(self, name: str, **fields: Any) -> None: ...
    def decision(self, record: Mapping[str, Any]) -> None: ...
    def adapter(self, version: AdapterVersion) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class NullTelemetry:
    """Collects nothing; keeps the control path branch-free."""

    def tick(self, report: TickReport) -> None:  # noqa: D102
        pass

    def event(self, name: str, **fields: Any) -> None:  # noqa: D102
        pass

    def decision(self, record: Mapping[str, Any]) -> None:  # noqa: D102
        pass

    def adapter(self, version: AdapterVersion) -> None:  # noqa: D102
        pass

    def flush(self) -> None:  # noqa: D102
        pass

    def close(self) -> None:  # noqa: D102
        pass


class JsonlTelemetry:
    """Bounded-queue, background-thread JSONL sink.

    ``drop_policy`` is deliberately "drop oldest-of-the-new": when the writer falls
    behind, new records are discarded and counted, never buffered without bound.
    """

    def __init__(
        self,
        artifacts: RunArtifacts,
        *,
        max_queue: int = 16384,
        ticks: bool = True,
        decisions: bool = True,
        events: bool = True,
        logger=None,
    ) -> None:
        self.artifacts = artifacts
        self._queue: "queue.Queue[tuple[str, Any]]" = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="fable-telemetry", daemon=True)
        self._ticks = ticks
        self._decisions = decisions
        self._events = events
        self._records = {"tick": 0, "decision": 0, "event": 0, "adapter": 0}
        self.dropped = 0
        self.logger = logger or get_logger("fable.telemetry")
        self._thread.start()

    # -- sink API ----------------------------------------------------------------------
    def tick(self, report: TickReport) -> None:
        if self._ticks:
            self._put("ticks.jsonl", report)

    def event(self, name: str, **fields: Any) -> None:
        if self._events:
            self._put("events.jsonl", {"event": name, **fields, "wall_ns": time.time_ns()})

    def decision(self, record: Mapping[str, Any]) -> None:
        if self._decisions:
            self._put("decisions.jsonl", record)

    def adapter(self, version: AdapterVersion) -> None:
        self._put("adapters.jsonl", version.to_metadata())

    # -- internals ---------------------------------------------------------------------
    def _put(self, stream: str, payload: Any) -> None:
        try:
            self._queue.put_nowait((stream, payload))
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        writers: Dict[str, JsonlWriter] = {}
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    stream, payload = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                writer = writers.get(stream)
                if writer is None:
                    writer = writers[stream] = self.artifacts.writer(stream)
                if isinstance(payload, TickReport):
                    record = {
                        "tick": payload.tick,
                        "ts_ns": payload.timestamp_ns,
                        "period_ns": payload.period_ns,
                        "jitter_ns": payload.jitter_ns,
                        "horizon_index": payload.horizon_index,
                        "adapter": payload.adapter_version,
                        "policy_ms": round(payload.policy_ms, 3),
                        "gate_ms": round(payload.gate_ms, 3),
                        "clamped": payload.command_clamped,
                        "missed": payload.deadline_missed,
                        "health": getattr(payload.health, "value", str(payload.health)),
                        "note": payload.note,
                    }
                    self._records["tick"] += 1
                else:
                    record = _jsonable(payload)
                    key = {"events.jsonl": "event", "decisions.jsonl": "decision", "adapters.jsonl": "adapter"}[stream]
                    self._records[key] += 1
                writer.write(record)
        finally:
            for w in writers.values():
                w.close()

    def flush(self) -> None:
        deadline = time.time() + 2.0
        while not self._queue.empty() and time.time() < deadline:
            time.sleep(0.01)

    def close(self) -> None:
        self.flush()
        self._stop.set()
        self._thread.join(timeout=3.0)

    @property
    def stats(self) -> Dict[str, int]:
        return {**self._records, "dropped": self.dropped, "queued": self._queue.qsize()}


# --------------------------------------------------------------------------------------
# Prometheus (stdlib only; text exposition format 0.0.4)
# --------------------------------------------------------------------------------------
class PrometheusExporter:
    """Minimal Prometheus text endpoint.  Off by default; no external dependency."""

    def __init__(self, port: int = 9464, host: str = "127.0.0.1") -> None:
        self.port = int(port)
        self.host = host
        self._gauges: Dict[str, float] = {}
        self._counters: Dict[str, float] = {}
        self._server = None
        self._thread: threading.Thread | None = None

    def set(self, name: str, value: float) -> None:
        self._gauges[name] = float(value)

    def inc(self, name: str, amount: float = 1.0) -> None:
        self._counters[name] = self._counters.get(name, 0.0) + float(amount)

    def render(self) -> str:
        lines = []
        for name, value in sorted(self._gauges.items()):
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {value:.6g}")
        for name, value in sorted(self._counters.items()):
            lines.append(f"# TYPE {name} counter")
            lines.append(f"{name} {value:.6g}")
        return "\n".join(lines) + "\n"

    def start(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        exporter = self

        class Handler(BaseHTTPRequestHandler):  # pragma: no cover - network side effect
            def do_GET(self) -> None:  # noqa: N802
                body = exporter.render().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:  # silence access log
                return

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


# --------------------------------------------------------------------------------------
# Heartbeat
# --------------------------------------------------------------------------------------
class Heartbeat:
    """Detects a stalled control path (used by the supervisor / ops dashboard)."""

    def __init__(self, stale_s: float = 5.0) -> None:
        self.stale_s = float(stale_s)
        self._last_ns = time.monotonic_ns()
        self._beats = 0

    def beat(self) -> None:
        self._last_ns = time.monotonic_ns()
        self._beats += 1

    @property
    def beats(self) -> int:
        return self._beats

    def age_s(self) -> float:
        return (time.monotonic_ns() - self._last_ns) / 1e9

    def stalled(self) -> bool:
        return self.age_s() > self.stale_s
