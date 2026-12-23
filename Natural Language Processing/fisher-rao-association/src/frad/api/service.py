"""Deployment service: one loaded manifold shared by all HTTP handlers."""

from __future__ import annotations

import io
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import AppConfig
from ..errors import DataError, FradError
from ..logging_utils import get_logger
from ..types import AudioClip
from ..utils import timer

__all__ = ["AssociationService"]

logger = get_logger("api.service")


def _decode_audio_bytes(payload: bytes, filename: str = "upload.wav") -> AudioClip:
    import soundfile as sf

    try:
        waveform, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
    except Exception as exc:  # pragma: no cover - decoder dependent
        raise DataError(f"could not decode uploaded audio {filename!r}: {exc}") from exc
    return AudioClip.from_array(waveform, int(sample_rate), id=Path(filename).stem)


class AssociationService:
    """Thread-safe facade over a loaded :class:`AssociationSpace`."""

    def __init__(self, config: AppConfig, state: str | None = None) -> None:
        from ..manifold.space import AssociationSpace

        self.config = config
        with timer() as elapsed:
            self.space = AssociationSpace.from_config(config, prepare=True)
            if state:
                self.space.load_state(state)
            else:
                self.space.prepare_for_inference()
        self.load_seconds = elapsed.elapsed
        self._lock = threading.Lock()
        self._stats = {
            "requests": 0,
            "errors": 0,
            "latency_ms": [],
            "started_at": time.time(),
        }
        logger.info(
            "service ready: backend=%s concepts=%d load=%.2fs",
            self.space.model.backend.name,
            self.space.n_concepts,
            self.load_seconds,
        )

    # ------------------------------------------------------------------ utils
    def _record(self, latency_s: float, error: bool = False) -> None:
        self._stats["requests"] += 1
        if error:
            self._stats["errors"] += 1
        self._stats["latency_ms"].append(latency_s * 1000.0)
        if len(self._stats["latency_ms"]) > 2000:
            self._stats["latency_ms"] = self._stats["latency_ms"][-2000:]

    @staticmethod
    def _clip_from_path(path: str | Path) -> AudioClip:
        path = Path(path)
        if not path.exists():
            raise DataError(f"audio file not found: {path}")
        return AudioClip.from_file(path)

    def _load_clip(self, audio_path: str | None, upload: bytes | None, filename: str = "upload.wav") -> AudioClip:
        if upload is not None:
            return _decode_audio_bytes(upload, filename)
        if audio_path:
            return self._clip_from_path(audio_path)
        raise DataError("either audio_path or an uploaded audio file is required")

    def _prepare(self, clip: AudioClip) -> AudioClip:
        clip = clip.pad_or_trim(self.config.backend.max_audio_seconds)
        return clip

    # ------------------------------------------------------------------- info
    def health(self) -> dict:
        return {
            "status": "ok",
            "ready": True,
            "backend": self.space.model.backend.name,
            "device": self.space.model.backend.device,
            "concepts": self.space.n_concepts,
            "load_seconds": round(self.load_seconds, 3),
            "uptime_seconds": round(time.time() - self._stats["started_at"], 1),
        }

    def info(self) -> dict:
        return {
            **self.space.info(),
            "service": {
                "load_seconds": round(self.load_seconds, 3),
                "requests": self._stats["requests"],
                "errors": self._stats["errors"],
            },
        }

    def concepts(self) -> list[dict]:
        return [concept.to_dict() for concept in self.space.concepts]

    # --------------------------------------------------------------- analysis
    def analyze(
        self,
        audio_path: str | None = None,
        upload: bytes | None = None,
        filename: str = "upload.wav",
        top_k: int = 10,
        metric: str = "fisher",
    ) -> dict:
        start = time.perf_counter()
        try:
            clip = self._prepare(self._load_clip(audio_path, upload, filename))
            with self._lock:
                q = self.space.q_one(clip)
                ranking = self.space.associate(clip, top_k=top_k, metric=metric)
            payload = {
                "clip": clip.to_dict(),
                "backend": self.space.model.backend.name,
                "entropy_bits": float(self.space.geometry.entropy(q)),
                "temperature": float(self.space.temperature),
                "top_concepts": [item.to_dict() for item in ranking],
            }
            return payload
        finally:
            self._record(time.perf_counter() - start)

    def associate(
        self,
        audio_path: str | None = None,
        upload: bytes | None = None,
        filename: str = "upload.wav",
        top_k: int = 10,
        metric: str = "fisher",
        target_concept: str | None = None,
        method: str = "geodesic",
    ) -> dict:
        start = time.perf_counter()
        try:
            clip = self._prepare(self._load_clip(audio_path, upload, filename))
            with self._lock:
                ranking = self.space.associate(clip, top_k=top_k, metric=metric)
                payload: dict[str, Any] = {
                    "clip": clip.to_dict(),
                    "metric": metric,
                    "top_concepts": [item.to_dict() for item in ranking],
                }
                if target_concept:
                    path = self.space.association_path(clip, target_concept, method=method)
                    payload["path"] = path.to_dict(include_points=False)
                    payload["path"]["points"] = path.points.round(6).tolist()
                    payload["directionality"] = self.space.directionality(clip, target_concept).to_dict()
                    payload["drift_angle"] = self.space.drift_angle(clip, target_concept)
            return payload
        finally:
            self._record(time.perf_counter() - start)

    def geodesic(self, audio_path: str, concept_id: str, method: str = "geodesic", num_points: int = 17) -> dict:
        start = time.perf_counter()
        try:
            clip = self._prepare(self._clip_from_path(audio_path))
            with self._lock:
                path = self.space.association_path(clip, concept_id, method=method, num_points=num_points)
                direction = self.space.directionality(clip, concept_id)
            return {
                "clip_id": clip.id,
                "concept_id": concept_id,
                "method": method,
                "length": path.length,
                "baseline_length": path.baseline_length,
                "points": path.points.round(6).tolist(),
                "directionality": direction.to_dict(),
                "metadata": path.metadata,
            }
        finally:
            self._record(time.perf_counter() - start)

    def holonomy(self, concepts: list[str], stability_samples: int = 0) -> dict:
        start = time.perf_counter()
        try:
            if len(concepts) != 3:
                raise DataError("holonomy requires exactly three concepts")
            with self._lock:
                report = self.space.holonomy(concepts)
                payload = {
                    "holonomy": report.to_dict(),
                    "gauss_bonnet_consistent": report.gauss_bonnet_relative_error < 1e-6,
                    "geometry": self.space.geometry_report(),
                }
                if stability_samples:
                    payload["stability"] = self.space.holonomy_stability(
                        concepts, n_samples=stability_samples
                    )
            return payload
        finally:
            self._record(time.perf_counter() - start)

    def metrics(self) -> dict:
        latencies = self._stats["latency_ms"]
        return {
            "requests": self._stats["requests"],
            "errors": self._stats["errors"],
            "latency_ms": {
                "p50": round(statistics.median(latencies), 2) if latencies else 0.0,
                "p95": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
                "max": round(max(latencies), 2) if latencies else 0.0,
            },
            "uptime_seconds": round(time.time() - self._stats["started_at"], 1),
        }
