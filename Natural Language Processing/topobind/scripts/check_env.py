#!/usr/bin/env python
"""Print a diagnosis of the local environment (no network calls except local Ollama)."""

from __future__ import annotations

import importlib
import json
import platform
import sys
import urllib.request


def check_import(name: str) -> str:
    """Return the module version or ``MISSING``."""
    try:
        module = importlib.import_module(name)
        return str(getattr(module, "__version__", "ok"))
    except Exception:
        return "MISSING"


def check_ollama(url: str = "http://127.0.0.1:11434") -> dict:
    """Query the local Ollama daemon for installed models."""
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return {"available": True, "models": [m["name"] for m in payload.get("models", [])]}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def main() -> int:
    """Entry point."""
    print("TopoBind environment check")
    print(f"  python      : {sys.version.split()[0]} ({sys.executable})")
    print(f"  platform    : {platform.platform()} / {platform.machine()}")
    print(f"  topobind    : {check_import('topobind')}")
    print(f"  numpy       : {check_import('numpy')}")
    print(f"  torch       : {check_import('torch')}")
    print(f"  transformers: {check_import('transformers')}")
    print(f"  fastapi     : {check_import('fastapi')}")
    print(f"  typer       : {check_import('typer')}")
    print(f"  matplotlib  : {check_import('matplotlib')}")
    try:
        import torch

        print(f"  mps         : {torch.backends.mps.is_available()}")
        print(f"  cuda        : {torch.cuda.is_available()}")
    except Exception:
        pass
    print(f"  ollama      : {check_ollama()}")
    print("\nReady. Try:  python -m topobind demo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
