"""Small, dependency-light utilities shared across the project."""

from __future__ import annotations

import contextlib
import json
import os
import random
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

# This module must stay importable without PyTorch: the deployment runtime,
# the MuJoCo simulator, and the calibration tools are NumPy-only.  Anything
# that needs Torch imports it lazily inside the function.
try:  # pragma: no cover - exercised implicitly by the test suite
    import torch as _torch  # type: ignore
except Exception:  # pragma: no cover
    _torch = None


def torch_available() -> bool:
    """True if PyTorch can be imported in this interpreter."""
    return _torch is not None


def _to_numpy(value) -> np.ndarray:
    """Convert a Torch tensor, NumPy array, or list to a NumPy array."""
    if _torch is not None and isinstance(value, _torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def set_seed(seed: int = 0) -> None:
    """Seed Python, NumPy and (when installed) Torch. Keeps runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    if _torch is None:
        return
    _torch.manual_seed(seed)
    if _torch.cuda.is_available():
        _torch.cuda.manual_seed_all(seed)


def resolve_device(name: str = "cpu"):
    """Resolve ``auto`` / ``cpu`` / ``cuda`` / ``mps`` into a Torch device."""
    if _torch is None:
        raise RuntimeError("PyTorch is required for resolve_device(); install the 'train' extra")
    name = name.lower()
    if name == "auto":
        if _torch.cuda.is_available():
            name = "cuda"
        elif _torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not _torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if name == "mps" and not _torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    return _torch.device(name)


@contextlib.contextmanager
def timer_ms() -> Iterator[callable]:
    """Context manager yielding a callable that returns elapsed milliseconds."""
    start = time.perf_counter()
    yield lambda: (time.perf_counter() - start) * 1000.0


def time_call(fn, *args, repeat: int = 1, warmup: int = 0, **kwargs) -> tuple[Any, float]:
    """Run ``fn`` and return ``(result, median_ms)`` over ``repeat`` timed calls."""
    result = None
    for _ in range(warmup):
        result = fn(*args, **kwargs)
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    mid = samples[len(samples) // 2]
    return result, mid


def peak_rss_mb() -> float:
    """Peak resident set size of the process in MiB (portable best effort)."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return value / (1024.0 * 1024.0)
    return value / 1024.0


def current_accelerator_mb() -> float:
    """Currently allocated accelerator memory in MiB, or 0 on CPU."""
    if _torch is None:
        return 0.0
    if _torch.cuda.is_available():
        return _torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    if _torch.backends.mps.is_available():
        try:
            return _torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def tensor_bytes(*tensors) -> int:
    """Total storage footprint of the given tensors/arrays, in bytes."""
    total = 0
    for t in tensors:
        if t is None:
            continue
        if hasattr(t, "nbytes"):
            total += int(t.nbytes)
        elif hasattr(t, "numel") and hasattr(t, "element_size"):
            total += int(t.numel()) * int(t.element_size())
        else:
            total += int(np.asarray(t).nbytes)
    return total


def count_parameters(module, trainable_only: bool = True) -> int:
    """Number of parameters in an ``nn.Module`` (duck-typed, Torch optional)."""
    params = module.parameters()
    return sum(p.numel() for p in params if (p.requires_grad or not trainable_only))


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def json_dump(obj: Any, path: str | os.PathLike) -> None:
    """Write JSON, converting NumPy/Torch scalars and arrays to plain Python."""
    def default(value: Any) -> Any:
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if _torch is not None and isinstance(value, _torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "type") and type(value).__module__.startswith("torch"):
            return str(value)
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=default)


def json_load(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def stable_rank(matrix, eps: float = 1e-9) -> float:
    """Stable rank ``||M||_F^2 / ||M||_2^2`` of a matrix (NumPy or Torch)."""
    array = _to_numpy(matrix).astype(np.float64)
    if array.size == 0:
        return 0.0
    fro2 = float(np.sum(array**2))
    spectral = float(np.linalg.norm(array, ord=2))
    if spectral <= eps:
        return 0.0
    return fro2 / (spectral**2)


def markdown_table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:
    """Render a small GitHub-flavoured Markdown table."""
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def configure_matplotlib() -> None:
    """Use a stable, writable Matplotlib cache dir and the headless Agg backend."""
    cache = Path(tempfile.gettempdir()) / "icl-lora-mpl"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib

    matplotlib.use("Agg")


def fmt(value: float, digits: int = 4) -> str:
    """Compact scientific formatting for reports."""
    if value != value:  # NaN
        return "nan"
    if value == 0:
        return "0"
    if abs(value) >= 1e-3:
        return f"{value:.{digits}f}"
    return f"{value:.2e}"


def flatten_dict(d: dict, prefix: str = "") -> dict:
    """Flatten nested dictionaries for CSV/JSON summaries."""
    out: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten_dict(value, name))
        else:
            out[name] = value
    return out


def chunks(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]
