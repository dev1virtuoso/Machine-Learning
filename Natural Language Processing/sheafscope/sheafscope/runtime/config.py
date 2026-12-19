"""Runtime configuration: one declarative object for CLI, server and deploys.

:class:`RuntimeConfig` is the single source of truth for *everything* the
runtime layer needs: which backend to load, how to configure the analysis, which
calibration artefact to apply, where the HTTP guard server listens and how it
should treat an incoherent completion (``off`` / ``monitor`` / ``repair`` /
``block``).

Configuration is layered, later layers winning:

1. dataclass defaults (a local Qwen2.5-1.5B-Instruct on the ``hf`` backend);
2. an optional JSON file (``SHEAFSCOPE_CONFIG`` or ``--config``);
3. ``SHEAFSCOPE_*`` environment variables.

Every value is plain JSON-serialisable data so a deployment can diff and audit
its configuration exactly like a calibration artefact.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from sheafscope.core.errors import CalibrationError, ConfigurationError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sheafscope.analysis.analyzer import AnalysisConfig
    from sheafscope.backends.base import Backend

#: Guard server behaviour when a completion is judged incoherent.
GUARD_MODES = ("off", "monitor", "repair", "block")

#: Default backend spec: a small instruction-tuned Qwen on consumer hardware.
DEFAULT_BACKEND: dict[str, Any] = {
    "name": "hf",
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "device": "auto",
}

_ANALYSIS_FIELDS: frozenset[str] | None = None

_TAG = "_sheafscope_handler"


def _analysis_field_names() -> frozenset[str]:
    """Field names of ``AnalysisConfig`` (imported lazily: it pulls in graphs)."""
    global _ANALYSIS_FIELDS
    if _ANALYSIS_FIELDS is None:
        from dataclasses import fields as dc_fields

        from sheafscope.analysis.analyzer import AnalysisConfig

        _ANALYSIS_FIELDS = frozenset(f.name for f in dc_fields(AnalysisConfig))
    return _ANALYSIS_FIELDS


def _as_int(value: Any, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be an integer, got {value!r}") from exc


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be a number, got {value!r}") from exc


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "on", "y"}:
            return True
        if v in {"0", "false", "no", "off", "n"}:
            return False
    raise ConfigurationError(f"{name} must be a boolean, got {value!r}")


def _clean_env_value(env: Mapping[str, str], key: str) -> str | None:
    raw = env.get(key)
    if raw is None:
        return None
    raw = raw.strip()
    return raw or None


@dataclass
class RuntimeConfig:
    """Complete runtime configuration for the CLI and the HTTP guard server.

    Attributes
    ----------
    backend:
        Declarative backend spec: ``{"name": ..., **kwargs}``.  The ``name``
        key selects a backend registered in :mod:`sheafscope.backends`; the
        remaining keys are forwarded to its constructor.
    analysis:
        Keyword arguments forwarded to
        :class:`~sheafscope.analysis.analyzer.AnalysisConfig` (``calibration``
        excepted; use :attr:`calibration_path`).
    calibration_path:
        Optional path to a conformal/isotonic calibration artefact.
    host, port:
        Guard-server bind address.
    log_level, log_json:
        Logging verbosity and JSON-lines output.
    guard_mode:
        ``off`` (pass through), ``monitor`` (annotate), ``repair`` (rewrite) or
        ``block`` (HTTP 422 on incoherence).
    upstream:
        Optional OpenAI-compatible upstream used by the guard proxy:
        ``{"base_url": ..., "api_key": ..., "model": ..., "timeout": ...}``.
    request_timeout_s:
        Per-request wall-clock budget for analysis/repair work.
    max_concurrency:
        Maximum number of in-flight analyses.
    metrics_enabled:
        Expose Prometheus text metrics on ``/metrics``.
    analyzer_warmup:
        Run one tiny analysis at server startup so the first request is fast.
    """

    backend: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_BACKEND))
    analysis: dict[str, Any] = field(default_factory=dict)
    calibration_path: str | None = None
    host: str = "127.0.0.1"
    port: int = 8099
    log_level: str = "INFO"
    log_json: bool = False
    guard_mode: str = "monitor"
    upstream: dict[str, Any] | None = None
    request_timeout_s: float = 120.0
    max_concurrency: int = 4
    metrics_enabled: bool = True
    analyzer_warmup: bool = True

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "RuntimeConfig":
        """Load a configuration from a JSON file of :class:`RuntimeConfig` fields."""
        p = Path(path)
        if not p.exists():
            raise ConfigurationError(f"config file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"config file {p} is not valid JSON: {exc}") from exc
        except OSError as exc:
            raise ConfigurationError(f"cannot read config file {p}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigurationError(
                f"config file {p} must contain a JSON object, got {type(data).__name__}"
            )
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigurationError(
                f"unknown key(s) in config file {p}: {', '.join(unknown)}; "
                f"known keys: {', '.join(sorted(known))}"
            )
        try:
            return cls(**data)
        except TypeError as exc:
            raise ConfigurationError(f"invalid config file {p}: {exc}") from exc

    @classmethod
    def from_env(
        cls,
        prefix: str = "SHEAFSCOPE_",
        environ: Mapping[str, str] | None = None,
    ) -> "RuntimeConfig":
        """Build a config from the environment, over a base file if configured.

        ``<prefix>CONFIG`` names a JSON file loaded first; every other variable
        overrides the corresponding field.  Recognised variables are listed in
        ``deploy/sheafscope.env.example``; the ones that do not map 1:1 to a
        field are ``BACKEND``, ``MODEL`` and ``DEVICE`` (merged into
        :attr:`backend`) and ``MODE`` (analysis mode preset).
        """
        env: Mapping[str, str] = os.environ if environ is None else environ
        env = {str(k): str(v) for k, v in env.items()}
        config_path = _clean_env_value(env, f"{prefix}CONFIG")
        cfg = cls.from_file(config_path) if config_path else cls()

        def get(name: str) -> str | None:
            return _clean_env_value(env, f"{prefix}{name}")

        # --- backend spec ---------------------------------------------------
        backend_name = get("BACKEND")
        model = get("MODEL")
        device = get("DEVICE")
        if backend_name or model or device:
            cfg.override_backend(backend_name, model=model, device=device)

        # --- server / analysis ---------------------------------------------
        host = get("HOST")
        if host:
            cfg.host = host
        port = get("PORT")
        if port is not None:
            cfg.port = _as_int(port, f"{prefix}PORT")
        guard_mode = get("GUARD_MODE")
        if guard_mode:
            cfg.guard_mode = guard_mode.lower()
        calibration = get("CALIBRATION")
        if calibration:
            cfg.calibration_path = calibration
        log_level = get("LOG_LEVEL")
        if log_level:
            cfg.log_level = log_level.upper()
        log_json = get("LOG_JSON")
        if log_json is not None:
            cfg.log_json = _as_bool(log_json, f"{prefix}LOG_JSON")
        mode = get("MODE")
        if mode:
            cfg.analysis = {**cfg.analysis, "mode": mode.lower()}
        timeout = get("REQUEST_TIMEOUT_S")
        if timeout is not None:
            cfg.request_timeout_s = _as_float(timeout, f"{prefix}REQUEST_TIMEOUT_S")
        concurrency = get("MAX_CONCURRENCY")
        if concurrency is not None:
            cfg.max_concurrency = _as_int(concurrency, f"{prefix}MAX_CONCURRENCY")
        metrics = get("METRICS_ENABLED")
        if metrics is not None:
            cfg.metrics_enabled = _as_bool(metrics, f"{prefix}METRICS_ENABLED")
        warmup = get("ANALYZER_WARMUP")
        if warmup is not None:
            cfg.analyzer_warmup = _as_bool(warmup, f"{prefix}ANALYZER_WARMUP")

        # --- upstream guard proxy ------------------------------------------
        upstream_url = get("UPSTREAM_URL")
        upstream_key = get("UPSTREAM_API_KEY")
        upstream_model = get("UPSTREAM_MODEL")
        upstream_timeout = get("UPSTREAM_TIMEOUT_S")
        if upstream_url:
            upstream = dict(cfg.upstream or {})
            upstream["base_url"] = upstream_url
            if upstream_key:
                upstream["api_key"] = upstream_key
            if upstream_model:
                upstream["model"] = upstream_model
            if upstream_timeout is not None:
                upstream["timeout"] = _as_float(upstream_timeout, f"{prefix}UPSTREAM_TIMEOUT_S")
            cfg.upstream = upstream
        return cfg

    # ------------------------------------------------------------------ filling
    def override_backend(
        self,
        name: str | None = None,
        *,
        model: str | None = None,
        device: str | None = None,
    ) -> "RuntimeConfig":
        """Override the backend spec in place (used by env vars and CLI flags).

        Switching to a *different* backend discards the previous constructor
        kwargs (so ``--backend synthetic`` does not accidentally receive
        ``model=...``); re-selecting the current backend merges them.
        """
        if name:
            name = name.strip().lower()
            current = str((self.backend or {}).get("name", "")).strip().lower()
            if name != current:
                self.backend = {"name": name}
            else:
                self.backend = {**(self.backend or {}), "name": name}
        if model is not None:
            self.backend = {**(self.backend or {}), "model": model}
        if device is not None:
            self.backend = {**(self.backend or {}), "device": device}
        return self

    def set_calibration(self, path: str | os.PathLike[str] | None) -> "RuntimeConfig":
        self.calibration_path = None if path is None else str(path)
        return self

    # ------------------------------------------------------------------ building
    def analysis_config(self) -> "AnalysisConfig":
        """Build the :class:`AnalysisConfig`, loading the calibration artefact."""
        from sheafscope.analysis.analyzer import AnalysisConfig

        kwargs = dict(self.analysis or {})
        kwargs.pop("calibration", None)
        declared = _analysis_field_names()
        unknown = sorted(set(kwargs) - declared)
        if unknown:
            raise ConfigurationError(
                f"unknown analysis option(s): {', '.join(unknown)}; "
                f"valid options: {', '.join(sorted(declared))}"
            )
        if self.calibration_path:
            from sheafscope.analysis.calibration import Calibration

            try:
                kwargs["calibration"] = Calibration.load(self.calibration_path)
            except CalibrationError as exc:
                raise ConfigurationError(
                    f"cannot load calibration from {self.calibration_path!r}: {exc}"
                ) from exc
        try:
            return AnalysisConfig(**kwargs)
        except ConfigurationError:
            raise
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"invalid analysis configuration: {exc}") from exc

    def build_backend(self) -> "Backend":
        """Instantiate the configured backend."""
        from sheafscope.backends.base import backend_from_spec

        spec = dict(self.backend or {})
        if not spec.get("name"):
            raise ConfigurationError("backend spec must contain a 'name' key")
        try:
            return backend_from_spec(spec)
        except ConfigurationError:
            raise
        except ValueError as exc:  # unknown backend name, bad kwargs
            raise ConfigurationError(f"cannot build backend {spec!r}: {exc}") from exc

    def analyzer(self):
        """Build a :class:`CoherenceAnalyzer` with backend + analysis config."""
        from sheafscope.analysis.analyzer import CoherenceAnalyzer

        backend = self.build_backend()
        try:
            return CoherenceAnalyzer(backend, self.analysis_config())
        except Exception:
            backend.close()
            raise

    # ------------------------------------------------------------------ validation
    def validate(self) -> "RuntimeConfig":
        """Fail fast on contradictory settings; returns ``self``."""
        if not isinstance(self.backend, dict) or not self.backend.get("name"):
            raise ConfigurationError(
                "backend must be a dict with a 'name' (e.g. {\"name\": \"hf\", \"model\": \"...\"})"
            )
        if self.guard_mode not in GUARD_MODES:
            raise ConfigurationError(
                f"guard_mode must be one of {', '.join(GUARD_MODES)}; got {self.guard_mode!r}"
            )
        try:
            port = int(self.port)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"port must be an integer, got {self.port!r}") from exc
        if not 0 < port < 65536:
            raise ConfigurationError(f"port must be in 1..65535, got {port}")
        if int(self.max_concurrency) < 1:
            raise ConfigurationError("max_concurrency must be >= 1")
        if float(self.request_timeout_s) <= 0:
            raise ConfigurationError("request_timeout_s must be > 0")
        if not isinstance(self.log_level, str) or not self.log_level.strip():
            raise ConfigurationError("log_level must be a non-empty string")
        if self.upstream is not None:
            if not isinstance(self.upstream, dict):
                raise ConfigurationError("upstream must be a dict or null")
            if not self.upstream.get("base_url"):
                raise ConfigurationError("upstream requires a 'base_url' (e.g. http://localhost:11434/v1)")
        if self.analysis:
            declared = _analysis_field_names()
            unknown = sorted(set(self.analysis) - declared - {"calibration"})
            if unknown:
                raise ConfigurationError(
                    f"unknown analysis option(s): {', '.join(unknown)}; "
                    f"valid options: {', '.join(sorted(declared))}"
                )
        try:
            level = str(self.log_level).upper()
            if level not in logging._nameToLevel:  # noqa: SLF001 - public mapping is fine
                raise ConfigurationError(
                    f"unknown log_level {self.log_level!r}; use e.g. DEBUG, INFO, WARNING, ERROR"
                )
        except AttributeError:  # pragma: no cover - defensive
            pass
        return self

    # ------------------------------------------------------------------ export
    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": dict(self.backend or {}),
            "analysis": dict(self.analysis or {}),
            "calibration_path": self.calibration_path,
            "host": self.host,
            "port": int(self.port),
            "log_level": self.log_level,
            "log_json": bool(self.log_json),
            "guard_mode": self.guard_mode,
            "upstream": dict(self.upstream) if self.upstream else None,
            "request_timeout_s": float(self.request_timeout_s),
            "max_concurrency": int(self.max_concurrency),
            "metrics_enabled": bool(self.metrics_enabled),
            "analyzer_warmup": bool(self.analyzer_warmup),
        }


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
class _JsonFormatter(logging.Formatter):
    """One JSON object per line, with the fields log shippers expect."""

    def format(self, record: logging.LogRecord) -> str:
        import datetime
        import traceback

        payload: dict[str, Any] = {
            "ts": datetime.datetime.fromtimestamp(record.created, datetime.timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = "".join(traceback.format_exception(*record.exc_info)).strip()
        if record.stack_info:
            payload["stack"] = record.stack_info
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO", json_mode: bool = False) -> logging.Logger:
    """Configure the ``sheafscope`` logger (idempotent).

    ``json_mode`` switches to JSON-lines output for container/edge deployments;
    otherwise a compact human format is used on stderr.
    """
    logger = logging.getLogger("sheafscope")
    numeric = logging.getLevelName(str(level).upper())
    if not isinstance(numeric, int):  # unknown name -> fall back to INFO
        numeric = logging.INFO
    logger.setLevel(numeric)

    handler: logging.Handler | None = None
    for existing in list(logger.handlers):
        if getattr(existing, _TAG, False):
            handler = existing
            break
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        setattr(handler, _TAG, True)
        logger.addHandler(handler)
    handler.setLevel(numeric)
    if json_mode:
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
        )
    # Containers want timestamps on every line; never double-log through root.
    logger.propagate = False
    for noisy in ("urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(max(numeric, logging.WARNING))
    return logger


__all__ = [
    "DEFAULT_BACKEND",
    "GUARD_MODES",
    "RuntimeConfig",
    "configure_logging",
]
