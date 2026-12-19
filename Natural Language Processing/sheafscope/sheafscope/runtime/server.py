"""OpenAI-compatible HTTP guard server for SheafScope.

The server wraps a :class:`~sheafscope.runtime.config.RuntimeConfig` and exposes
three kinds of endpoint:

Diagnostics
    ``GET /healthz``, ``GET /readyz``, ``GET /metrics`` (Prometheus text, no
    ``prometheus_client`` dependency).

Direct analysis
    ``POST /v1/coherence`` returns the full :class:`CoherenceReport` dict;
    ``POST /v1/repair`` runs the bounded repair loop.

Guard proxy
    ``POST /v1/chat/completions`` is drop-in OpenAI-compatible.  With
    ``guard_mode="monitor"`` it annotates the response with an ``x_sheafscope``
    block; ``"repair"`` rewrites an incoherent completion; ``"block"`` returns
    HTTP 422; ``"off"`` disables analysis entirely.  If ``config.upstream`` is
    set the request is forwarded to that OpenAI-compatible endpoint, otherwise
    it is served by the locally configured backend.

FastAPI/httpx are imported inside :func:`create_app` so ``import
sheafscope.runtime`` keeps working without the ``server`` extras.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable, Mapping

from sheafscope import __version__
from sheafscope.core.errors import BackendError, SheafScopeError
from sheafscope.runtime.config import RuntimeConfig

logger = logging.getLogger("sheafscope.runtime.server")

SERVER_EXTRAS_HINT = (
    "the HTTP guard server requires the 'server' extras: "
    "pip install 'sheafscope[server]' (fastapi, uvicorn, httpx)"
)


# ---------------------------------------------------------------------------
# structured errors
# ---------------------------------------------------------------------------
class _ApiError(Exception):
    """An error that maps to a structured JSON HTTP response."""

    def __init__(
        self,
        status_code: int,
        error_type: str,
        message: str,
        **extra: Any,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.error_type = str(error_type)
        self.message = str(message)
        self.extra = extra

    def payload(self) -> dict[str, Any]:
        error = {"type": self.error_type, "message": self.message}
        error.update(self.extra)
        return {"error": error}


# ---------------------------------------------------------------------------
# metrics (Prometheus text exposition, hand-rolled)
# ---------------------------------------------------------------------------
def _label(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class _Metrics:
    """Tiny thread-safe metrics registry (no third-party dependency)."""

    #: Upper bounds of the score histogram (scores live in [0, 1]).
    BUCKETS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str], int] = {}
        self._incoherent_total = 0
        self._repairs_total = 0
        self._duration_sum = 0.0
        self._duration_count = 0
        self._last_score: float | None = None
        self._score_buckets = [0 for _ in self.BUCKETS]
        self._score_sum = 0.0
        self._score_count = 0

    # ------------------------------------------------------------------ record
    def record_request(
        self,
        mode: str,
        endpoint: str,
        duration_s: float,
        *,
        score: float | None = None,
        incoherent: bool = False,
        repaired: bool = False,
    ) -> None:
        with self._lock:
            key = (str(mode), str(endpoint))
            self._requests[key] = self._requests.get(key, 0) + 1
            self._duration_sum += max(0.0, float(duration_s))
            self._duration_count += 1
            if incoherent:
                self._incoherent_total += 1
            if repaired:
                self._repairs_total += 1
            if score is not None:
                value = float(score)
                self._last_score = value
                self._score_sum += value
                self._score_count += 1
                for index, bound in enumerate(self.BUCKETS):
                    if value <= bound:
                        self._score_buckets[index] += 1

    # ------------------------------------------------------------------ render
    def render(self) -> str:
        with self._lock:
            requests = sorted(self._requests.items())
            incoherent = self._incoherent_total
            repairs = self._repairs_total
            duration_sum = self._duration_sum
            duration_count = self._duration_count
            last_score = self._last_score
            buckets = list(self._score_buckets)
            score_sum = self._score_sum
            score_count = self._score_count

        lines: list[str] = [
            "# HELP sheafscope_requests_total Guarded requests by mode and endpoint.",
            "# TYPE sheafscope_requests_total counter",
        ]
        for (mode, endpoint), count in requests:
            lines.append(
                f'sheafscope_requests_total{{mode="{_label(mode)}",endpoint="{_label(endpoint)}"}} {count}'
            )
        lines += [
            "# HELP sheafscope_incoherent_total Responses judged incoherent.",
            "# TYPE sheafscope_incoherent_total counter",
            f"sheafscope_incoherent_total {incoherent}",
            "# HELP sheafscope_repairs_total Repair loops executed.",
            "# TYPE sheafscope_repairs_total counter",
            f"sheafscope_repairs_total {repairs}",
            "# HELP sheafscope_request_duration_seconds Guarded request latency.",
            "# TYPE sheafscope_request_duration_seconds summary",
            f"sheafscope_request_duration_seconds_sum {duration_sum:.6f}",
            f"sheafscope_request_duration_seconds_count {duration_count}",
            "# HELP sheafscope_last_score Most recently computed coherence score.",
            "# TYPE sheafscope_last_score gauge",
            f"sheafscope_last_score {'NaN' if last_score is None else f'{last_score:.6f}'}",
            "# HELP sheafscope_score_histogram Distribution of coherence scores.",
            "# TYPE sheafscope_score_histogram histogram",
        ]
        for bound, count in zip(self.BUCKETS, buckets):
            lines.append(
                f'sheafscope_score_histogram_bucket{{le="{bound:g}"}} {count}'
            )
        lines.append(f'sheafscope_score_histogram_bucket{{le="+Inf"}} {score_count}')
        lines.append(f"sheafscope_score_histogram_sum {score_sum:.6f}")
        lines.append(f"sheafscope_score_histogram_count {score_count}")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# request-body helpers (module level: pure, testable)
# ---------------------------------------------------------------------------
def _content_text(content: Any) -> str | None:
    """Flatten an OpenAI message ``content`` (string or list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts) if parts else None
    return None


def _extract_chat_messages(body: Mapping[str, Any]) -> tuple[str, str | None]:
    """Return ``(last_user_prompt, system_prompt)`` from an OpenAI request body."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise _ApiError(
            400, "invalid_request_error", "'messages' must be a non-empty array"
        )
    system_parts: list[str] = []
    user_parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            raise _ApiError(400, "invalid_request_error", "each message must be an object")
        role = message.get("role", "user")
        text = _content_text(message.get("content"))
        if text is None:
            continue
        if role == "system":
            system_parts.append(text)
        elif role == "user":
            user_parts.append(text)
    if not user_parts:
        raise _ApiError(400, "invalid_request_error", "the request has no user message")
    system = "\n\n".join(system_parts) if system_parts else None
    return user_parts[-1], system


def _chat_completions_url(upstream: Mapping[str, Any]) -> str:
    base = str(upstream.get("base_url") or "").strip()
    if not base:
        raise _ApiError(500, "configuration_error", "upstream.base_url is empty")
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _parse_upstream_payload(status: int, raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001 - upstream may return HTML/plain text
        text = raw.decode("utf-8", "replace")[:4000]
        return {"error": {"type": "upstream_error", "message": text}}


def _urllib_post_json(
    url: str, body: Mapping[str, Any], headers: Mapping[str, str], timeout: float
) -> tuple[int, Any]:
    import urllib.error
    import urllib.request

    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url, data=payload, headers=dict(headers), method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return int(response.status), _parse_upstream_payload(int(response.status), response.read())
    except urllib.error.HTTPError as exc:
        return int(exc.code), _parse_upstream_payload(int(exc.code), exc.read())
    except urllib.error.URLError as exc:
        raise _ApiError(
            502, "upstream_error", f"upstream request to {url} failed: {exc.reason}"
        ) from exc


def _first_completion_text(payload: Any) -> str | None:
    try:
        choices = payload["choices"]
        message = choices[0]["message"]
        content = message.get("content")
        if isinstance(content, str):
            return content
        return _content_text(content)
    except (KeyError, IndexError, TypeError):
        return None


# ---------------------------------------------------------------------------
# app factory
# ---------------------------------------------------------------------------
def create_app(config: RuntimeConfig | None = None):
    """Build the FastAPI application.

    FastAPI/uvicorn/httpx are only needed for *serving*; this factory imports
    them lazily and raises a clear :class:`RuntimeError` when the ``server``
    extras are missing.
    """
    try:
        from fastapi import Body, FastAPI, Request
        from fastapi.exceptions import RequestValidationError
        from fastapi.responses import JSONResponse, PlainTextResponse
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise RuntimeError(SERVER_EXTRAS_HINT) from exc

    cfg = (config or RuntimeConfig.from_env()).validate()

    @asynccontextmanager
    async def lifespan(app):  # type: ignore[no-untyped-def]
        app.state.started_at = time.monotonic()
        app.state.ready = False
        app.state.startup_error = None
        try:
            analyzer = await asyncio.to_thread(cfg.analyzer)
        except Exception as exc:  # noqa: BLE001 - surfaced via /readyz + logs
            app.state.startup_error = f"{type(exc).__name__}: {exc}"
            logger.exception("failed to build the analyzer at startup")
        else:
            app.state.analyzer = analyzer
            if cfg.analyzer_warmup:
                try:
                    report = await asyncio.to_thread(analyzer.warmup)
                    logger.info(
                        "analyzer warmed up (score=%.3f level=%s)", report.score, report.level
                    )
                except Exception as exc:  # noqa: BLE001 - keep serving, report via /readyz
                    app.state.startup_error = f"warmup failed: {type(exc).__name__}: {exc}"
                    logger.exception("analyzer warmup failed")
            app.state.ready = True
            logger.info(
                "ready: backend=%s model=%s layers=%s guard_mode=%s",
                analyzer.backend.info.name,
                analyzer.backend.info.model,
                analyzer.layers,
                cfg.guard_mode,
            )
        yield
        analyzer = getattr(app.state, "analyzer", None)
        app.state.ready = False
        if analyzer is not None:
            try:
                await asyncio.to_thread(analyzer.close)
            except Exception:  # noqa: BLE001 - shutdown must not raise
                logger.exception("error while closing the analyzer")

    app = FastAPI(
        title="SheafScope guard server",
        version=__version__,
        description=(
            "Semantic-coherence guard for local LLMs. POST /v1/chat/completions is "
            "OpenAI-compatible; `stream: true` is not supported (no server-sent events)."
        ),
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.analyzer = None
    app.state.backend = None
    app.state.ready = False
    app.state.startup_error = None
    app.state.started_at = time.monotonic()
    app.state.metrics = _Metrics()
    app.state.semaphore = asyncio.Semaphore(max(1, int(cfg.max_concurrency)))

    # ------------------------------------------------------------- helpers
    def analyzer_or_503():
        analyzer = app.state.analyzer
        if analyzer is None:
            raise _ApiError(
                503,
                "service_unavailable",
                "the analyzer is not ready yet",
                detail=app.state.startup_error,
            )
        return analyzer

    async def run_blocking(
        fn: Callable[..., Any],
        *args: Any,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run a blocking call in a worker thread, bounded by a semaphore + timeout."""
        budget = float(timeout if timeout is not None else cfg.request_timeout_s)
        async with app.state.semaphore:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(fn, *args, **kwargs), timeout=budget
                )
            except asyncio.TimeoutError as exc:
                raise _ApiError(
                    504,
                    "timeout",
                    f"the operation exceeded the {budget:g}s request timeout",
                ) from exc

    async def run_async(coro: Awaitable[Any], *, timeout: float | None = None) -> Any:
        """Await a coroutine under the concurrency semaphore + request timeout."""
        budget = float(timeout if timeout is not None else cfg.request_timeout_s)
        async with app.state.semaphore:
            try:
                return await asyncio.wait_for(coro, timeout=budget)
            except asyncio.TimeoutError as exc:
                raise _ApiError(
                    504, "timeout", f"the operation exceeded the {budget:g}s request timeout"
                ) from exc

    def record(
        endpoint: str, started: float, *, score: float | None = None,
        incoherent: bool = False, repaired: bool = False,
    ) -> None:
        app.state.metrics.record_request(
            cfg.guard_mode,
            endpoint,
            time.perf_counter() - started,
            score=score,
            incoherent=incoherent,
            repaired=repaired,
        )

    def guard_block(report: Any) -> dict[str, Any]:
        return {
            "score": float(report.score),
            "level": report.level,
            "p_value": report.p_value,
            "failures": [failure.to_dict() for failure in report.failures],
            "timing_ms": dict(report.timing_ms),
            "total_ms": round(float(report.total_ms), 3),
        }

    def require_str(payload: Any, key: str, *, non_empty: bool = False) -> str:
        if not isinstance(payload, dict):
            raise _ApiError(400, "invalid_request_error", "the request body must be a JSON object")
        value = payload.get(key)
        if value is None:
            raise _ApiError(
                400, "invalid_request_error", f"missing required field {key!r}"
            )
        if not isinstance(value, str):
            raise _ApiError(
                400, "invalid_request_error", f"field {key!r} must be a string"
            )
        if non_empty and not value.strip():
            raise _ApiError(422, "validation_error", f"field {key!r} must not be empty")
        return value

    def optional_str(payload: Mapping[str, Any], key: str) -> str | None:
        value = payload.get(key)
        if value is None:
            return None
        if not isinstance(value, str):
            raise _ApiError(400, "invalid_request_error", f"field {key!r} must be a string or null")
        return value or None

    # ---------------------------------------------------- structured errors
    @app.exception_handler(_ApiError)
    async def _handle_api_error(request: Request, exc: _ApiError):  # type: ignore[no-untyped-def]
        return JSONResponse(status_code=exc.status_code, content=exc.payload())

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(request: Request, exc: RequestValidationError):  # type: ignore[no-untyped-def]
        details: list[str] = []
        try:
            for error in exc.errors()[:5]:
                location = ".".join(str(part) for part in error.get("loc", ()))
                details.append(f"{location}: {error.get('msg', 'invalid value')}")
        except Exception:  # noqa: BLE001 - never let error formatting fail
            details = ["invalid request body"]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "type": "validation_error",
                    "message": "invalid request body",
                    "detail": "; ".join(details) or "invalid request body",
                }
            },
        )

    @app.exception_handler(SheafScopeError)
    async def _handle_sheafscope_error(request: Request, exc: SheafScopeError):  # type: ignore[no-untyped-def]
        status = 503 if isinstance(exc, BackendError) else 422
        logger.warning("analysis error on %s (%s): %s", request.url.path, status, exc)
        return JSONResponse(
            status_code=status,
            content={
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            },
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception):  # type: ignore[no-untyped-def]
        logger.exception("unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "type": "internal_error",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            },
        )

    # ---------------------------------------------------------------- routes
    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "name": "sheafscope",
            "version": __version__,
            "description": "sheaf-theoretic semantic coherence guard",
            "guard_mode": cfg.guard_mode,
            "docs": "/docs",
            "endpoints": [
                "/healthz",
                "/readyz",
                "/metrics",
                "/v1/coherence",
                "/v1/repair",
                "/v1/chat/completions",
                "/v1/models",
            ],
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        analyzer = app.state.analyzer
        if analyzer is not None:
            model = analyzer.backend.info.model
            backend = analyzer.backend.info.name
        else:
            spec = cfg.backend or {}
            model = spec.get("model") or spec.get("name")
            backend = spec.get("name")
        return {
            "status": "ok",
            "model": model,
            "backend": backend,
            "uptime_s": round(time.monotonic() - float(app.state.started_at), 3),
            "guard_mode": cfg.guard_mode,
        }

    @app.get("/readyz")
    async def readyz():  # type: ignore[no-untyped-def]
        if app.state.analyzer is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "starting",
                    "detail": app.state.startup_error,
                },
            )
        return {"status": "ready", "analyzer": True}

    @app.get("/metrics")
    async def metrics():  # type: ignore[no-untyped-def]
        if not cfg.metrics_enabled:
            return PlainTextResponse(
                "# sheafscope metrics disabled (metrics_enabled=false)\n",
                media_type="text/plain; version=0.0.4",
            )
        return PlainTextResponse(
            app.state.metrics.render(), media_type="text/plain; version=0.0.4"
        )

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        analyzer = app.state.analyzer
        if cfg.upstream and cfg.upstream.get("model"):
            model_id = str(cfg.upstream["model"])
        elif analyzer is not None:
            model_id = analyzer.backend.info.model
        else:
            spec = cfg.backend or {}
            model_id = spec.get("model") or spec.get("name") or "sheafscope"
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "sheafscope",
                }
            ],
        }

    # ------------------------------------------------------ /v1/coherence
    @app.post("/v1/coherence")
    async def coherence(payload: dict = Body(...)) -> dict[str, Any]:  # type: ignore[assignment]
        prompt = require_str(payload, "prompt", non_empty=True)
        response = require_str(payload, "response")
        context = optional_str(payload, "context")
        analyzer = analyzer_or_503()
        started = time.perf_counter()
        report = await run_blocking(analyzer.analyze, prompt, response, context=context)
        record("/v1/coherence", started, score=report.score, incoherent=report.is_incoherent)
        return report.to_dict()

    # --------------------------------------------------------- /v1/repair
    @app.post("/v1/repair")
    async def repair(payload: dict = Body(...)) -> dict[str, Any]:  # type: ignore[assignment]
        prompt = require_str(payload, "prompt", non_empty=True)
        response = require_str(payload, "response")
        context = optional_str(payload, "context")
        rounds = payload.get("rounds", 2)
        candidates = payload.get("candidates", 3)
        strategy = payload.get("strategy", "targeted")
        if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 1:
            raise _ApiError(400, "invalid_request_error", "'rounds' must be an integer >= 1")
        if not isinstance(candidates, int) or isinstance(candidates, bool) or candidates < 1:
            raise _ApiError(400, "invalid_request_error", "'candidates' must be an integer >= 1")
        if strategy not in {"targeted", "regenerate", "best_of"}:
            raise _ApiError(
                400,
                "invalid_request_error",
                "'strategy' must be one of targeted, regenerate, best_of",
            )
        analyzer = analyzer_or_503()
        try:
            from sheafscope.analysis.repair import CoherenceRepairer, RepairConfig
        except ImportError as exc:  # pragma: no cover - defensive
            raise _ApiError(
                501, "not_implemented", f"repair is unavailable: {exc}"
            ) from exc
        repairer = CoherenceRepairer(
            analyzer,
            RepairConfig(rounds=int(rounds), candidates=int(candidates), strategy=strategy),
        )
        started = time.perf_counter()
        result = await run_blocking(repairer.repair, prompt, response, context=context)
        record(
            "/v1/repair",
            started,
            score=result.after.score,
            incoherent=result.before.is_incoherent,
            repaired=True,
        )
        return result.to_dict()

    # ------------------------------------------ /v1/chat/completions guard
    def local_completion(body: Mapping[str, Any]) -> dict[str, Any]:
        prompt, system = _extract_chat_messages(body)
        analyzer = analyzer_or_503()
        backend = analyzer.backend
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 256
        temperature = body.get("temperature", 0.0)
        n = body.get("n", 1)
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise _ApiError(400, "invalid_request_error", "'max_tokens' must be a positive integer")
        if not isinstance(n, int) or n < 1:
            raise _ApiError(400, "invalid_request_error", "'n' must be a positive integer")
        if temperature is None:
            temperature = 0.0
        if not isinstance(temperature, (int, float)):
            raise _ApiError(400, "invalid_request_error", "'temperature' must be a number")
        generations = backend.generate(
            prompt,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            n=int(n),
            system=system,
        )
        if not generations:
            raise _ApiError(500, "generation_error", "the backend returned no completions")
        model_id = str(body.get("model") or backend.info.model)
        prompt_tokens = int(generations[0].prompt_tokens)
        completion_tokens = int(sum(len(g.token_ids) for g in generations))
        return {
            "id": f"chatcmpl-sheafscope-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": index,
                    "message": {"role": "assistant", "content": generation.text},
                    "finish_reason": generation.finish_reason or "stop",
                }
                for index, generation in enumerate(generations)
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "system_fingerprint": f"sheafscope-{__version__}",
        }

    async def upstream_completion(body: Mapping[str, Any]) -> tuple[int, Any]:
        upstream = cfg.upstream or {}
        url = _chat_completions_url(upstream)
        timeout = float(upstream.get("timeout") or cfg.request_timeout_s)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        api_key = upstream.get("api_key")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        logger.debug("forwarding chat completion to %s", url)
        try:
            import httpx
        except ImportError:  # pragma: no cover - httpx is a server extra
            status, data = await asyncio.to_thread(
                _urllib_post_json, url, dict(body), headers, timeout
            )
            return status, data

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=dict(body), headers=headers)
        except httpx.HTTPError as exc:
            raise _ApiError(
                502, "upstream_error", f"upstream request to {url} failed: {exc}"
            ) from exc
        return int(response.status_code), _parse_upstream_payload(
            int(response.status_code), response.content
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: dict = Body(...)):  # type: ignore[assignment]
        if not isinstance(payload, dict):
            raise _ApiError(400, "invalid_request_error", "the request body must be a JSON object")
        if payload.get("stream"):
            raise _ApiError(
                400,
                "invalid_request_error",
                "'stream: true' is not supported by the SheafScope guard; "
                "use stream: false and read `x_sheafscope` from the response",
            )
        started = time.perf_counter()
        # Prompt extraction happens before forwarding so a bad request fails fast.
        prompt, _system = _extract_chat_messages(payload)

        if cfg.upstream:
            status, data = await run_async(upstream_completion(payload))
            if status >= 400:
                record("/v1/chat/completions", started)
                return JSONResponse(status_code=status, content=data)
            completion_text = _first_completion_text(data)
        else:
            data = await run_blocking(local_completion, payload)
            completion_text = _first_completion_text(data)

        if cfg.guard_mode == "off" or completion_text is None:
            record("/v1/chat/completions", started)
            return JSONResponse(status_code=200, content=data)

        analyzer = analyzer_or_503()
        report = await run_blocking(analyzer.analyze, prompt, completion_text)
        incoherent = report.is_incoherent
        guard: dict[str, Any] = guard_block(report)

        if cfg.guard_mode == "block" and incoherent:
            record("/v1/chat/completions", started, score=report.score, incoherent=True)
            return JSONResponse(
                status_code=422,
                content={
                    "error": {
                        "type": "semantic_incoherence",
                        "score": float(report.score),
                        "level": report.level,
                        "p_value": report.p_value,
                        "failures": [failure.to_dict() for failure in report.failures],
                        "message": "the completion was blocked: the guard judged it semantically incoherent",
                    }
                },
            )

        if cfg.guard_mode == "repair" and incoherent:
            try:
                from sheafscope.analysis.repair import CoherenceRepairer, RepairConfig
            except ImportError:  # pragma: no cover - defensive
                CoherenceRepairer = None  # type: ignore[assignment]
            if CoherenceRepairer is not None:
                repairer = CoherenceRepairer(analyzer, RepairConfig())
                result = await run_blocking(
                    repairer.repair, prompt, completion_text
                )
                guard.update(
                    {
                        "action": "repaired" if result.accepted else "unchanged",
                        "accepted": bool(result.accepted),
                        "before_score": float(result.before.score),
                        "after_score": float(result.after.score),
                        "after_level": result.after.level,
                        "repair_ms": round(float(result.elapsed_ms), 3),
                        "reason": result.reason,
                    }
                )
                if result.accepted and data.get("choices"):
                    data["choices"][0]["message"]["content"] = result.repaired
                    incoherent = result.after.is_incoherent
            else:
                guard["action"] = "repair_unavailable"
        else:
            guard["action"] = "none" if not incoherent else "flagged"

        data["x_sheafscope"] = guard
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            choices[0].setdefault("message", {})["x_sheafscope"] = guard
        record(
            "/v1/chat/completions",
            started,
            score=report.score,
            incoherent=incoherent,
            repaired=guard.get("action") == "repaired",
        )
        return JSONResponse(status_code=200, content=data)

    return app


__all__ = ["SERVER_EXTRAS_HINT", "create_app"]
