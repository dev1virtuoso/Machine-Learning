"""LLM backends for the TopoBind semantic compiler.

The pipeline is deliberately backend-agnostic: a backend is any object that can
turn a chat conversation into a string.  Four concrete transports are provided:

* :class:`OllamaBackend` — local Ollama server (``/api/chat``), the default Qwen
  transport for laptop deployments;
* :class:`OpenAICompatBackend` — any ``/v1/chat/completions`` endpoint (vLLM,
  DashScope, llama.cpp server, ...);
* :class:`HFBackend` — local ``transformers`` inference (CPU / CUDA / Apple MPS);
* :class:`MockBackend` — deterministic scripted responses for tests and CI.

There is also :class:`RuleBackend`, a **real deterministic offline compiler** for
the formal instance language.  It needs no network and no model, so the whole
natural-language -> DSL -> exact-algebra -> certificate pipeline runs out of the
box; the neural backend is an optional upgrade, never a hard dependency.

Transport failures raise :class:`~topobind.errors.BackendError`.  Semantic
failures (the model produced something unusable) are returned as an
``{"error": ...}`` JSON object by :class:`RuleBackend` and reported by the
verifier as compilation problems.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from ..config import Settings, default_settings
from ..errors import BackendError
from .prompts import (
    INSTANCE_BEGIN,
    INSTANCE_END,
)

__all__ = [
    "HFBackend",
    "LLMBackend",
    "MockBackend",
    "OllamaBackend",
    "OpenAICompatBackend",
    "RuleBackend",
    "default_backend",
    "make_backend",
    "strip_thinking",
]

Message = dict[str, str]

# --------------------------------------------------------------------------- protocol


@runtime_checkable
class LLMBackend(Protocol):
    """Minimal chat-completion interface implemented by every backend."""

    def name(self) -> str:
        """Stable backend identifier, e.g. ``ollama:qwen3.5:9b``."""

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        """Return the assistant's raw text for ``messages``."""

    def ping(self) -> bool:
        """Best-effort reachability probe; never raises."""


# --------------------------------------------------------------------------- helpers

_THINKING_BLOCK = re.compile(
    r"<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>",
    re.IGNORECASE | re.DOTALL,
)
_THINKING_OPEN = re.compile(r"^\s*<(?:think|thinking|reasoning)>", re.IGNORECASE)
_THINKING_CLOSE = re.compile(r"</(?:think|thinking|reasoning)>\s*$", re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove model "thinking" segments that some Ollama models inline.

    Newer Qwen models may return a separate ``thinking`` field (which we simply
    ignore); older templates embed ``...`` blocks inside ``content``.  Both
    are stripped so the JSON parser sees only the answer.
    """
    cleaned = _THINKING_BLOCK.sub("", text)
    cleaned = _THINKING_OPEN.sub("", cleaned)
    cleaned = _THINKING_CLOSE.sub("", cleaned)
    return cleaned.strip()


def _content_to_text(content: Any) -> str:
    """Normalise an API ``content`` field to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    raise BackendError(f"unsupported message content type: {type(content).__name__}")


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST a JSON body and decode a JSON response, raising ``BackendError``."""
    body = json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, data=body, headers=request_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
        except OSError:  # pragma: no cover - body already consumed
            detail = ""
        raise BackendError(f"HTTP {exc.code} from {url}: {detail or exc.reason}") from exc
    except OSError as exc:
        raise BackendError(f"cannot reach {url}: {exc}") from exc
    except ValueError as exc:
        raise BackendError(f"invalid URL {url!r}: {exc}") from exc
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BackendError(f"non-JSON response from {url}: {raw[:500]!r}") from exc
    if not isinstance(decoded, dict):
        raise BackendError(f"expected a JSON object from {url}, got {type(decoded).__name__}")
    return decoded


def _http_get_ok(url: str, *, timeout: float, headers: dict[str, str] | None = None) -> bool:
    """GET ``url`` and report reachability without raising."""
    request = urllib.request.Request(url, headers=headers or {}, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return int(getattr(response, "status", 200)) < 400
    except urllib.error.HTTPError as exc:
        return int(exc.code) < 500
    except (OSError, ValueError):
        return False


def _clean_messages(messages: list[Message]) -> list[Message]:
    """Validate the chat message structure before sending it over the wire."""
    cleaned: list[Message] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise BackendError(f"malformed chat message: {message!r}")
        cleaned.append({"role": role, "content": content})
    return cleaned


def _last_user_content(messages: list[Message]) -> str:
    """Return the content of the final user message."""
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
    raise BackendError("conversation contains no user message")


# --------------------------------------------------------------------------- Ollama


class OllamaBackend:
    """Local Ollama chat transport (``POST {url}/api/chat``).

    Parameters
    ----------
    url:
        Base URL of the Ollama server, e.g. ``http://127.0.0.1:11434``.
    model:
        Model tag, e.g. ``qwen3.5:9b``.
    timeout:
        Per-request timeout in seconds.  Local 9B models on CPU can be slow.
    """

    def __init__(self, url: str, model: str, timeout: float = 120.0) -> None:
        if not url:
            raise BackendError("OllamaBackend needs a non-empty url")
        if not model:
            raise BackendError("OllamaBackend needs a non-empty model name")
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = float(timeout)

    def name(self) -> str:
        """Backend identifier including the model tag."""
        return f"ollama:{self.model}"

    def ping(self) -> bool:
        """``GET /api/tags`` with a short timeout; ``False`` on any failure."""
        return _http_get_ok(f"{self.url}/api/tags", timeout=min(self.timeout, 2.0))

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        """Run one chat completion with JSON output format enforced by Ollama."""
        options: dict[str, Any] = {
            "temperature": float(temperature),
            "num_predict": int(max_tokens),
        }
        if stop:
            options["stop"] = list(stop)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _clean_messages(messages),
            "stream": False,
            "format": "json",
            "options": options,
        }
        data = _http_post_json(f"{self.url}/api/chat", payload, timeout=self.timeout)
        message = data.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise BackendError(f"Ollama response is missing message.content: {str(data)[:500]}")
        content = _content_to_text(message["content"])
        cleaned = strip_thinking(content)
        if not cleaned:
            raise BackendError("Ollama returned an empty assistant message")
        return cleaned


# --------------------------------------------------------------------------- OpenAI compatible


class OpenAICompatBackend:
    """Any OpenAI-compatible ``/v1/chat/completions`` server.

    Works with vLLM, DashScope's compatible mode, llama.cpp server and Ollama's
    own OpenAI compatibility layer.  ``base_url`` should include the version
    prefix (``http://host:port/v1``).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        if not base_url:
            raise BackendError("OpenAICompatBackend needs a non-empty base_url")
        if not model:
            raise BackendError("OpenAICompatBackend needs a non-empty model name")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or None
        self.timeout = float(timeout)

    def name(self) -> str:
        """Backend identifier including the model name."""
        return f"openai:{self.model}"

    def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def ping(self) -> bool:
        """Reachability probe against the ``/models`` endpoint."""
        return _http_get_ok(
            f"{self.base_url}/models",
            timeout=min(self.timeout, 3.0),
            headers=self._headers(),
        )

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        """Run one chat completion against the compatible endpoint."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _clean_messages(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if stop:
            payload["stop"] = list(stop)
        data = _http_post_json(
            f"{self.base_url}/chat/completions",
            payload,
            timeout=self.timeout,
            headers=self._headers(),
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendError(f"OpenAI-compatible response has no choices: {str(data)[:500]}")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict) or "content" not in message:
            raise BackendError("OpenAI-compatible response is missing choices[0].message.content")
        content = strip_thinking(_content_to_text(message["content"]))
        if not content:
            raise BackendError("OpenAI-compatible endpoint returned an empty message")
        return content


# --------------------------------------------------------------------------- Hugging Face


class HFBackend:
    """Local ``transformers`` inference backend (lazy imports, MPS aware).

    The model is loaded on the first :meth:`generate` call, never at import
    time.  If ``torch``/``transformers`` are not installed a clear
    :class:`BackendError` points at the ``topobind[hf]`` extra.
    """

    def __init__(self, model_name: str, device: str | None = None) -> None:
        if not model_name:
            raise BackendError("HFBackend needs a non-empty model name")
        self.model_name = model_name
        self.device = device or None
        self._torch: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._resolved_device: str | None = None

    def name(self) -> str:
        """Backend identifier including the model name."""
        return f"hf:{self.model_name}"

    def ping(self) -> bool:
        """Report whether the optional HF dependencies are importable."""
        try:
            import transformers  # noqa: F401
        except ImportError:
            return False
        return True

    def _load(self) -> None:
        """Import torch/transformers and load the model once."""
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise BackendError(
                "the HF backend requires torch and transformers; "
                "install them with `pip install 'topobind[hf]'`"
            ) from exc
        device = self.device
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        dtype = torch.float16 if device in {"mps", "cuda"} else torch.float32
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=dtype)
            model.to(device)
        except (OSError, ValueError) as exc:  # pragma: no cover - needs model download
            raise BackendError(
                f"could not load Hugging Face model {self.model_name!r}: {exc}"
            ) from exc
        model.eval()
        self._torch = torch
        self._model = model
        self._tokenizer = tokenizer
        self._resolved_device = device

    def _render_prompt(self, messages: list[Message]) -> str:
        """Apply the tokenizer chat template when available, else a plain prompt."""
        assert self._tokenizer is not None
        try:
            return self._tokenizer.apply_chat_template(
                _clean_messages(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
        except (AttributeError, ValueError):  # pragma: no cover - template-dependent
            return (
                "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"
            )

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        """Greedy (or sampled) generation with the loaded chat model."""
        self._load()
        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model
        prompt = self._render_prompt(messages)
        inputs = tokenizer(prompt, return_tensors="pt").to(self._resolved_device)
        generation: dict[str, Any] = {
            "max_new_tokens": int(max_tokens),
            "pad_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation.update({"do_sample": True, "temperature": float(temperature), "top_p": 0.95})
        else:
            generation.update({"do_sample": False})
        with torch.no_grad():
            output = model.generate(**inputs, **generation)
        new_tokens = output[0][inputs["input_ids"].shape[-1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        for marker in stop or ():
            if marker and marker in text:
                text = text.split(marker, 1)[0]
        return strip_thinking(text)


# --------------------------------------------------------------------------- Mock


class MockBackend:
    """Deterministic scripted backend: returns queued responses in order.

    Raises :class:`BackendError` when the queue is exhausted, so a test that
    accidentally triggers an extra repair round fails loudly instead of looping.
    """

    def __init__(self, responses: Sequence[str] | str) -> None:
        if isinstance(responses, str):
            self._queue: list[str] = [responses]
        else:
            self._queue = [str(item) for item in responses]
        self.calls: list[list[Message]] = []

    def name(self) -> str:
        """Constant identifier."""
        return "mock"

    def ping(self) -> bool:
        """Always reachable."""
        return True

    @property
    def remaining(self) -> int:
        """Number of scripted responses left."""
        return len(self._queue)

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        """Pop the next scripted response (messages are recorded, not used)."""
        self.calls.append([dict(message) for message in messages])
        if not self._queue:
            raise BackendError("MockBackend exhausted: no scripted responses left")
        return self._queue.pop(0)


# --------------------------------------------------------------------------- Rule backend

#: A deterministic parser for the formal binding language.  The language is the
#: one emitted by ``BindingInstance.render_text`` plus tolerant operator variants.
_METADATA_VARS = re.compile(r"^\s*VARIABLES\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_METADATA_VALUES = re.compile(r"^\s*VALUES\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_QUERY_LINE = re.compile(
    r"^\s*(?:the\s+)?(?:query|answer)\s*(?::|=|->|\bis\b)?\s*(?P<name>.+?)\s*$",
    re.IGNORECASE,
)
_OPERATOR = (
    r"(?P<op>:=|<-|->|=|\bis\b|\btakes\b|\bbecomes\b|\bgets\b|\bholds\b|\bcopies\b"
    r"|be\s+set\s+to|be\s+assigned\s+(?:the\s+)?value)"
)
_DISCOURSE_PREFIX = r"(?:(?:and\s+then|then|finally|next|also|now)\s*,?\s+)?"
_STATEMENT_LINE = re.compile(
    r"^\s*"
    + _DISCOURSE_PREFIX
    + r"(?:let\s+|set\s+)?(?P<target>[A-Za-z_][A-Za-z0-9_]*)\s*"
    + _OPERATOR
    + r"\s*(?P<rhs>.+?)\s*$",
    re.IGNORECASE,
)
#: Operator-like prose that indicates a statement we failed to parse; silently
#: dropping it could produce a plausible-but-wrong program, so we error out.
_UNPARSED_HINT = re.compile(
    r"\b(?:is|takes|copies|becomes|gets|holds|equals?|set|assign|overwrite)\b",
    re.IGNORECASE,
)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LEADING_STOPWORDS = frozenset({"the", "a", "an", "value", "variable", "of", "to"})
_CLAUSE_SPLIT = re.compile(r"[;]|(?<=[.!?])\s+(?=[A-Za-z(])")
_BULLET = re.compile(r"^[-*\u2022]\s+")


class _RuleParseError(ValueError):
    """Internal parse failure; converted into an error-JSON payload."""


def _extract_instance(text: str) -> str:
    """Recover the raw instance text from a compiled chat message."""
    begin = text.rfind(INSTANCE_BEGIN)
    if begin != -1:
        body = text[begin + len(INSTANCE_BEGIN) :]
        end = body.find(INSTANCE_END)
        if end != -1:
            body = body[:end]
        return body
    return text


def _clean_identifier(raw: str) -> str:
    """Normalise a token that should be a variable or value name."""
    token = raw.strip().strip("`'\"").strip()
    token = token.strip(".,;:!?()[]{}<>").strip()
    identifiers = _IDENTIFIER.findall(token)
    if not identifiers:
        raise _RuleParseError(f"expected an identifier, found {raw!r}")
    while len(identifiers) > 1 and identifiers[0].lower() in _LEADING_STOPWORDS:
        identifiers.pop(0)
    return identifiers[-1]


def _iter_clauses(instance: str) -> list[str]:
    """Split instance text into candidate statement clauses."""
    clauses: list[str] = []
    for line in instance.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        if stripped.startswith("```"):
            continue
        stripped = _BULLET.sub("", stripped)
        for part in _CLAUSE_SPLIT.split(stripped):
            candidate = part.strip()
            if candidate:
                clauses.append(candidate)
    return clauses


def _parse_name_list(raw: str) -> list[str]:
    """Parse a comma/space separated identifier list."""
    names = [piece.strip().strip("`'\"") for piece in re.split(r"[,;\s]+", raw) if piece.strip()]
    return [name for name in names if _IDENTIFIER.fullmatch(name)]


def _parse_formal_text(text: str) -> dict[str, Any]:
    """Parse the formal binding language into the statement-DSL payload.

    Raises :class:`_RuleParseError` when the input cannot be interpreted, which
    the backend converts into an ``{"error": ...}`` JSON string.
    """
    instance = _extract_instance(text)
    declared_variables = (
        _parse_name_list(match.group(1)) if (match := _METADATA_VARS.search(text)) else []
    )
    declared_values = (
        _parse_name_list(match.group(1)) if (match := _METADATA_VALUES.search(text)) else []
    )

    raw_statements: list[tuple[str, str]] = []
    query: str | None = None
    for clause in _iter_clauses(instance):
        query_match = _QUERY_LINE.match(clause)
        if query_match:
            query = _clean_identifier(query_match.group("name"))
            continue
        statement_match = _STATEMENT_LINE.match(clause)
        if statement_match:
            target = _clean_identifier(statement_match.group("target"))
            rhs = _clean_identifier(statement_match.group("rhs"))
            raw_statements.append((target, rhs))
            continue
        # Unrecognised clause: formal operators (or operator-like prose) mean it was
        # a malformed statement -- dropping it silently could yield a wrong program.
        if any(token in clause for token in ("=", "<-", "->")) or _UNPARSED_HINT.search(clause):
            raise _RuleParseError(f"could not parse statement {clause!r}")

    if query is None:
        raise _RuleParseError("instance has no `Query: <variable>` line")

    variable_pool: set[str] = set(declared_variables)
    if not variable_pool:
        variable_pool = {target for target, _ in raw_statements} | {query}

    statements: list[dict[str, str]] = []
    seen_targets: set[str] = set()
    for target, rhs in raw_statements:
        if declared_variables and target not in declared_variables:
            raise _RuleParseError(f"statement targets unknown variable {target!r}")
        if declared_values and rhs in declared_values:
            is_alias = False
        elif rhs in variable_pool:
            is_alias = True
        elif declared_values:
            raise _RuleParseError(f"{rhs!r} is neither a declared variable nor a declared value")
        else:
            # Offline heuristic without metadata: multi-letter names with digits are
            # treated as variables, single letters as values.
            is_alias = bool(_IDENTIFIER.fullmatch(rhs)) and any(ch.isdigit() for ch in rhs)
        if is_alias:
            statements.append({"kind": "alias", "target": target, "source": rhs})
        else:
            kind = "overwrite" if target in seen_targets else "assign"
            statements.append({"kind": kind, "target": target, "value": rhs})
        seen_targets.add(target)

    if declared_variables and query not in declared_variables:
        raise _RuleParseError(f"query names unknown variable {query!r}")
    return {"statements": statements, "query": query}


class RuleBackend:
    """Deterministic offline compiler for the formal binding language.

    It parses the instance text (``x0 = a``, ``x1 = x0``, ``Query: x1`` and the
    tolerant variants ``:=``, ``<-``, ``->``, ``is``, ``takes``, ``copies``,
    ``let ... be set to ...``) into the statement DSL.  No network, no model,
    no randomness — this is the default fallback so the pipeline always works.
    """

    def name(self) -> str:
        """Constant identifier."""
        return "rule"

    def ping(self) -> bool:
        """Always reachable (offline)."""
        return True

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        """Translate the last user message; error JSON on unparsable input."""
        content = _last_user_content(messages)
        try:
            payload = _parse_formal_text(content)
        except _RuleParseError as exc:
            return json.dumps({"error": str(exc)})
        return json.dumps(payload)


# --------------------------------------------------------------------------- factory


def make_backend(
    kind: str | None = None,
    *,
    model: str | None = None,
    settings: Settings | None = None,
) -> LLMBackend:
    """Build a backend from an explicit kind name (CLI ``--backend``).

    ``kind=None`` / ``"auto"`` performs autodetection: try the local Ollama
    server, fall back to the deterministic :class:`RuleBackend`.  An unknown
    kind raises :class:`BackendError` — never a silent fallback.
    """
    cfg = settings or default_settings()
    choice = (kind if kind is not None else cfg.llm_backend) or "auto"
    choice = choice.strip().lower()
    if choice in {"rule", "offline", "none"}:
        return RuleBackend()
    if choice == "mock":
        return MockBackend([])
    if choice in {"ollama", "qwen"}:
        return OllamaBackend(cfg.ollama_url, model or cfg.ollama_model)
    if choice in {"openai", "openai-compat", "vllm", "dashscope"}:
        return OpenAICompatBackend(
            cfg.openai_base or "http://127.0.0.1:8000/v1",
            model or cfg.openai_model or "qwen",
            cfg.openai_key or None,
        )
    if choice in {"hf", "transformers", "local"}:
        return HFBackend(model or cfg.hf_model, cfg.device or None)
    if choice == "auto":
        candidate = OllamaBackend(cfg.ollama_url, model or cfg.ollama_model)
        if candidate.ping():
            return candidate
        return RuleBackend()
    raise BackendError(f"unknown backend {choice!r}; choose one of auto|rule|ollama|openai|hf")


def default_backend(model: str | None = None) -> LLMBackend:
    """Environment-driven backend selection (``TOPOBIND_LLM_BACKEND``).

    Never raises at import time; a missing Ollama server degrades to the
    deterministic :class:`RuleBackend` only when the configured mode is ``auto``.
    """
    return make_backend(None, model=model)
