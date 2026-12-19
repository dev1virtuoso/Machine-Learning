#!/usr/bin/env python3
"""Client for a running SheafScope guard server.

This script starts nothing.  Start the server first (in another terminal, from
the repository root)::

    SHEAFSCOPE_BACKEND=synthetic .venv/bin/python -m sheafscope serve --port 8123

then run::

    .venv/bin/python examples/guard_proxy_client.py --port 8123

It exercises both direct-analysis and OpenAI-compatible endpoints:

* ``POST /v1/coherence`` -- full coherence report for a prompt/response pair;
* ``POST /v1/chat/completions`` -- OpenAI-compatible completion, annotated with
  an ``x_sheafscope`` block carrying the guard verdict (``monitor`` mode).

Only the Python standard library is used, so the script runs without the
``server`` extras installed.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any


class ServerUnavailable(RuntimeError):
    """Raised when the guard server cannot be reached."""


def post_json(base_url: str, path: str, payload: dict[str, Any], *, timeout: float = 60.0) -> tuple[int, Any]:
    """POST ``payload`` and return ``(status_code, decoded_json_or_text)``."""
    url = f"{base_url.rstrip('/')}{path}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), _decode(response.read())
    except urllib.error.HTTPError as exc:  # 4xx/5xx still carry a JSON body
        return int(exc.code), _decode(exc.read())
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise ServerUnavailable(str(getattr(exc, "reason", exc))) from exc


def _decode(raw: bytes) -> Any:
    text = raw.decode("utf-8", "replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def get_json(base_url: str, path: str, *, timeout: float = 5.0) -> Any:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return _decode(response.read())
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise ServerUnavailable(str(getattr(exc, "reason", exc))) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talk to a running SheafScope guard server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args(argv)
    base_url = f"http://{args.host}:{args.port}"

    try:
        health = get_json(base_url, "/healthz")
    except ServerUnavailable as exc:
        print(f"guard_proxy_client: cannot reach {base_url} ({exc})", file=sys.stderr)
        print(
            "start it first, e.g.:\n"
            "  SHEAFSCOPE_BACKEND=synthetic .venv/bin/python -m sheafscope serve --port 8123\n"
            f"  .venv/bin/python examples/guard_proxy_client.py --port {args.port}",
            file=sys.stderr,
        )
        return 2

    print(f"server: {json.dumps(health)}")
    prompt = "What is the capital of France?"
    response = "The capital of France is Paris."

    # ---------------------------------------------------------- /v1/coherence
    status, report = post_json(
        base_url, "/v1/coherence", {"prompt": prompt, "response": response}
    )
    print(f"\nPOST /v1/coherence -> HTTP {status}")
    if status == 200 and isinstance(report, dict):
        print(
            "  level={level} score={score:.4f} raw={raw_score:.4f} p={p} failures={n}".format(
                level=report.get("level"),
                score=float(report.get("score", 0.0)),
                raw_score=float(report.get("raw_score", 0.0)),
                p=report.get("p_value"),
                n=len(report.get("failures") or []),
            )
        )
    else:
        print(f"  {report}")

    # ---------------------------------------------------- /v1/chat/completions
    payload = {
        "model": "sheafscope",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
        "temperature": 0.0,
    }
    status, completion = post_json(base_url, "/v1/chat/completions", payload)
    print(f"\nPOST /v1/chat/completions -> HTTP {status}")
    if status == 200 and isinstance(completion, dict):
        text = completion["choices"][0]["message"].get("content", "")
        print(f"  completion: {text!r}")
        guard = completion.get("x_sheafscope")
        if guard:
            print(
                "  x_sheafscope: level={level} score={score:.4f} action={action}".format(
                    level=guard.get("level"),
                    score=float(guard.get("score", 0.0)),
                    action=guard.get("action"),
                )
            )
        else:
            print("  no x_sheafscope block (server guard_mode may be 'off')")
    else:
        print(f"  {completion}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
