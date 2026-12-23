"""Latency benchmarks separating model inference from geometric computation.

The deployment claim in the paper is precise and cheap to check: *geometry*
(association query, geodesic, holonomy) must fit an interactive budget once the
audio embedding exists.  Backend inference latency is reported separately and
honestly (CLAP ~tens of ms on CPU/MPS, Qwen ~seconds).
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from ..types import AudioClip
from ..utils import timer

__all__ = ["percentiles", "benchmark_geometry", "benchmark_inference"]


def percentiles(values: Sequence[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"n": 0}
    return {
        "n": int(array.size),
        "mean_ms": float(array.mean() * 1000.0),
        "p50_ms": float(np.percentile(array, 50) * 1000.0),
        "p95_ms": float(np.percentile(array, 95) * 1000.0),
        "p99_ms": float(np.percentile(array, 99) * 1000.0),
        "max_ms": float(array.max() * 1000.0),
    }


def benchmark_geometry(
    space,
    clip: AudioClip,
    concept_id: str | None = None,
    repeats: int = 100,
    warmup: int = 5,
) -> dict:
    """Time the geometric primitives on a warm q(a) (no model inference)."""
    q = space.q_one(clip)  # warm the distribution cache
    concept_id = concept_id or space.concept_ids[0]
    anchor = space.anchor_for(concept_id)

    def timeit(fn, n: int) -> list[float]:
        for _ in range(max(1, warmup)):
            fn()
        samples = []
        for _ in range(max(1, n)):
            start = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - start)
        return samples

    distance_samples = timeit(lambda: space.geometry.distance(q, anchor), repeats)
    matrix_samples = timeit(lambda: space.geometry.distance_matrix(q[None, :], space.anchors), repeats)
    geodesic_samples = timeit(
        lambda: space.geometry.geodesic(q, anchor, num_points=space.config.geometry.geodesic_points), repeats
    )
    holonomy_samples = timeit(
        lambda: space.geometry.holonomy_triangle(
            space.anchors[0], space.anchors[1], space.anchors[2], concept_ids=("a", "b", "c")
        ),
        max(10, repeats // 4),
    )
    with timer() as flow_time:
        space.flow.integrate(q, anchor, record=False)
    return {
        "distance": percentiles(distance_samples),
        "distance_to_all_concepts": percentiles(matrix_samples),
        "geodesic_path": percentiles(geodesic_samples),
        "holonomy_triangle": percentiles(holonomy_samples),
        "relaxation_flow_ms": flow_time.elapsed * 1000.0,
        "interactive_budget_ms": 50.0,
        "within_budget": {
            "distance": bool(np.percentile(distance_samples, 95) * 1000.0 < 50.0),
            "distance_to_all_concepts": bool(np.percentile(matrix_samples, 95) * 1000.0 < 50.0),
            "geodesic_path": bool(np.percentile(geodesic_samples, 95) * 1000.0 < 50.0),
        },
    }


def benchmark_inference(space, clips: Sequence[AudioClip], repeats: int = 5) -> dict:
    """Time raw model inference (uncached) for the loaded backend."""
    if not clips:
        return {"n": 0}
    sample = list(clips)[: max(1, min(len(clips), repeats))]
    times = []
    for clip in sample:
        # Bypass every cache layer: the model-level logit/q caches *and* the
        # backend-level embedding caches.  Otherwise this measures dictionary
        # lookup speed instead of inference speed.
        space.model.clear_caches()
        space.model.backend.clear_cache()
        start = time.perf_counter()
        space.model.raw_logits([clip])
        times.append(time.perf_counter() - start)
    payload = percentiles(times)
    payload["backend"] = space.model.backend.name
    payload["device"] = space.model.backend.device
    return payload
