"""OpenAI-compatible HTTP backend (Ollama, vLLM, LM Studio, llama.cpp, TGI).

Only the Python standard library is used for transport (``urllib.request``); no
``httpx``/``requests`` dependency is added to SheafScope.  The endpoint contract
is the widely implemented subset of the OpenAI REST API:

* ``POST {base_url}/chat/completions`` -- generation, and next-token
  distributions via ``logprobs``;
* ``POST {base_url}/embeddings`` -- sentence embeddings.

Capabilities
------------
``generate``, ``distribution`` and ``embed`` are advertised; ``hidden_states``
is **not** (no local model), so :class:`~sheafscope.backends.base.Backend`
raises :class:`~sheafscope.core.errors.CapabilityError` for the linear layer and
the analyzer degrades gracefully to the statistical layer.

Token ids for distributions
---------------------------
OpenAI-style ``logprobs`` return *token strings*, not vocabulary ids.  The
backend therefore assigns each token a stable surrogate id::

    sha1(token.encode("utf-8"))[:8] as a big-endian int  %  2**31

This is collision-resistant enough for top-k supports (birthday bound at 2**15
tokens) and, crucially, *consistent across calls*: the same token always gets
the same id, so two distributions can be compared on their union support.
"""
from __future__ import annotations

import hashlib
import json
import logging
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

import numpy as np

from sheafscope.backends.base import Backend, BackendInfo
from sheafscope.core.errors import BackendError, CapabilityError
from sheafscope.core.types import Generation
from sheafscope.geometry.fisher import SparseDistribution

_log = logging.getLogger(__name__)

#: Bytes of an HTTP error body echoed into exception messages.
_MAX_BODY = 500
#: Surrogate ids live in the positive int32 range.
_ID_MODULUS = 2**31
#: Base retry delay in seconds: 0.5, 1, 2, 4, ... (capped).
_RETRY_BASE = 0.5
_RETRY_CAP = 8.0


def _stable_token_id(token: str) -> int:
    """Stable int32 surrogate id for a token string (see module docstring)."""
    digest = hashlib.sha1(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % _ID_MODULUS


def _truncate(text: str) -> str:
    text = str(text).strip().replace("\n", " ")
    return text if len(text) <= _MAX_BODY else text[: _MAX_BODY - 3] + "..."


class OpenAICompatBackend(Backend):
    """Any OpenAI-compatible chat-completions endpoint.

    Parameters
    ----------
    base_url:
        API root ending in ``/v1`` (e.g. Ollama's
        ``http://localhost:11434/v1``).
    model:
        Model name understood by the server.
    api_key:
        Optional bearer token.  Sent as ``Authorization: Bearer <key>``.
    timeout:
        Per-request socket timeout in seconds.
    max_retries:
        Extra attempts after the first one for 429/5xx/timeout failures.
        Backoff is exponential: 0.5s, 1s, 2s, 4s, ... (capped at 8s).
    use_logprobs:
        Allow :meth:`next_token_distribution`.  Set ``False`` for servers that
        reject ``logprobs`` parameters.
    seed:
        Default generation seed (recorded in :class:`Generation.meta`; sent to
        the server only when it is known to accept it).
    extra_headers:
        Additional HTTP headers (e.g. proxies, routing tags).
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5",
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        use_logprobs: bool = True,
        seed: int = 0,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        url = str(base_url).rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise BackendError(f"base_url must start with http:// or https://, got {base_url!r}")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        self.base_url = url
        self.model = str(model)
        self.api_key = api_key
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.use_logprobs = bool(use_logprobs)
        self.seed = int(seed)
        self.extra_headers = dict(extra_headers or {})
        self.info = BackendInfo(
            name="openai-compat",
            model=self.model,
            device="remote",
            dtype="unknown",
            hidden_dim=None,
            n_layers=None,
            vocab_size=None,
            max_context=None,
            capabilities=frozenset({"generate", "distribution", "embed"}),
            extra={
                "base_url": self.base_url,
                "use_logprobs": self.use_logprobs,
            },
        )

    # --------------------------------------------------------------- transport
    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "sheafscope/1.0 (openai-compat)",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)
        return headers

    def _post(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST JSON with retries on 429 / 5xx / timeouts; raise on failure."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        body = json.dumps(payload).encode("utf-8")
        attempts = self.max_retries + 1
        last_error: str | None = None
        for attempt in range(attempts):
            request = urllib.request.Request(
                url, data=body, headers=self._headers(), method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode("utf-8", "replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise BackendError(
                        f"endpoint {url} returned invalid JSON: {_truncate(raw)}"
                    ) from exc
                if not isinstance(data, dict):
                    raise BackendError(
                        f"endpoint {url} returned a non-object JSON payload: {_truncate(raw)}"
                    )
                return data
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", "replace") if exc.fp else ""
                last_error = f"HTTP {exc.code}: {_truncate(raw or exc.reason)}"
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable:
                    raise BackendError(f"POST {url} failed with {last_error}") from exc
                _log.warning(
                    "POST %s failed with %s (attempt %d/%d)", url, last_error, attempt + 1, attempts
                )
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as exc:
                reason = getattr(exc, "reason", exc)
                last_error = f"{type(exc).__name__}: {_truncate(reason)}"
                _log.warning(
                    "POST %s failed with %s (attempt %d/%d)",
                    url,
                    last_error,
                    attempt + 1,
                    attempts,
                )
            if attempt + 1 < attempts:
                delay = min(_RETRY_BASE * (2.0**attempt), _RETRY_CAP)
                time.sleep(delay)
        raise BackendError(
            f"POST {url} failed after {attempts} attempt(s); last error: {last_error}"
        )

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": str(system)})
        messages.append({"role": "user", "content": prompt})
        return messages

    @staticmethod
    def _strip_stop(text: str, stop: Sequence[str] | None) -> str:
        if not stop:
            return text
        earliest = len(text)
        for marker in stop:
            if not marker:
                continue
            index = text.find(marker)
            if index != -1 and index < earliest:
                earliest = index
        return text[:earliest]

    # ---------------------------------------------------------------- generate
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        n: int = 1,
        stop: Sequence[str] | None = None,
        seed: int | None = None,
        system: str | None = None,
    ) -> list[Generation]:
        """POST one chat-completion request and map the choices to Generations."""
        if n < 1:
            raise ValueError("n must be >= 1")
        if int(max_new_tokens) < 1:
            raise ValueError("max_new_tokens must be >= 1")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(prompt, system),
            "n": int(n),
            "temperature": float(temperature),
            "max_tokens": int(max_new_tokens),
        }
        if stop:
            payload["stop"] = [str(s) for s in stop]
        t0 = time.perf_counter()
        response = self._post("chat/completions", payload)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendError(
                f"endpoint {self.base_url} returned no choices: {_truncate(json.dumps(response))}"
            )
        usage = response.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        effective_seed = int(seed) if seed is not None else self.seed
        generations: list[Generation] = []
        for choice in choices:
            message = choice.get("message") or {}
            text = message.get("content")
            if text is None:
                text = ""
            text = self._strip_stop(str(text), stop)
            reason = choice.get("finish_reason")
            generations.append(
                Generation(
                    text=text,
                    token_ids=[],  # OpenAI-style APIs do not return generated ids
                    finish_reason="length" if reason == "length" else "stop",
                    prompt_tokens=prompt_tokens,
                    meta={
                        "latency_ms": latency_ms,
                        "temperature": float(temperature),
                        "seed": effective_seed,
                        "response_id": response.get("id"),
                    },
                )
            )
        return generations

    # ------------------------------------------------------------ distribution
    def next_token_distribution(
        self, prompt: str, *, top_k: int = 64, system: str | None = None
    ) -> SparseDistribution:
        """Distribution over the next token, built from chat-completion logprobs.

        The ids are stable SHA-1 surrogate ids of the returned token *strings*
        (see the module docstring); they are consistent across calls, which is
        all the Fisher--Rao sheaf needs.
        """
        if not self.use_logprobs:
            raise CapabilityError(
                "next_token_distribution requires use_logprobs=True; this backend "
                "was constructed with use_logprobs=False"
            )
        top_k = int(top_k)
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(prompt, system),
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": top_k,
        }
        response = self._post("chat/completions", payload)
        choices = response.get("choices") or []
        if not choices:
            raise CapabilityError(
                f"endpoint {self.base_url} returned no choices for the logprobs request"
            )
        logprobs = choices[0].get("logprobs") or {}
        content = logprobs.get("content") or []
        if not content:
            raise CapabilityError(
                f"endpoint {self.base_url} did not return token logprobs; next-token "
                "distributions are unavailable (set use_logprobs=False to silence this)"
            )
        top = content[0].get("top_logprobs") or []
        if not top:
            # Some servers return only the chosen token's logprob.
            chosen = content[0]
            if chosen.get("token") is not None and chosen.get("logprob") is not None:
                top = [{"token": chosen["token"], "logprob": chosen["logprob"]}]
        if not top:
            raise CapabilityError(
                f"endpoint {self.base_url} returned an empty top_logprobs list; "
                "cannot build a next-token distribution"
            )
        ids: list[int] = []
        probs: list[float] = []
        for entry in top[:top_k]:
            token = entry.get("token")
            logprob = entry.get("logprob")
            if token is None or logprob is None:
                continue
            try:
                value = float(np.exp(float(logprob)))
            except (TypeError, ValueError, OverflowError):  # pragma: no cover - defensive
                continue
            if not np.isfinite(value) or value <= 0:
                continue
            ids.append(_stable_token_id(str(token)))
            probs.append(value)
        if not probs:
            raise CapabilityError(
                f"endpoint {self.base_url} returned logprobs that cannot be converted "
                "to probabilities"
            )
        id_array = np.asarray(ids, dtype=np.int64)
        prob_array = np.asarray(probs, dtype=np.float64)
        order = np.argsort(prob_array)[::-1][:top_k]
        return SparseDistribution(id_array[order], prob_array[order])

    # ------------------------------------------------------------------- embed
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` via ``POST {base_url}/embeddings``."""
        items = [str(t) for t in texts]
        if not items:
            return np.zeros((0, 0), dtype=np.float32)
        response = self._post(
            "embeddings", {"model": self.model, "input": items}
        )
        data = response.get("data")
        if not isinstance(data, list) or not data:
            raise BackendError(
                f"endpoint {self.base_url} returned no embedding data: "
                f"{_truncate(json.dumps(response))}"
            )
        # Order by the response's `index` when present, else trust the order.
        if all(isinstance(row, dict) and "index" in row for row in data):
            data = sorted(data, key=lambda row: int(row["index"]))
        try:
            vectors = np.asarray(
                [row["embedding"] for row in data], dtype=np.float32
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BackendError(
                f"endpoint {self.base_url} returned malformed embedding data"
            ) from exc
        if vectors.ndim != 2:
            raise BackendError(
                f"endpoint {self.base_url} returned embeddings with shape {vectors.shape}; "
                "expected (n_texts, dim)"
            )
        if vectors.shape[0] != len(items):
            raise BackendError(
                f"endpoint {self.base_url} returned {vectors.shape[0]} embeddings for "
                f"{len(items)} inputs"
            )
        return vectors

    # ------------------------------------------------------------------- close
    def close(self) -> None:
        """HTTP backend holds no local resources; ``close`` is a no-op."""
