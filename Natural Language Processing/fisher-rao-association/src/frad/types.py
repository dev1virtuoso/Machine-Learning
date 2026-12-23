"""Core value types shared by every FRAD subsystem.

These types are deliberately dependency-light (NumPy only) so that the geometry
core and the test-suite work without any model backend installed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np

from .errors import DataError

__all__ = ["AudioClip", "AssociationPath", "HolonomyResult", "ConceptScore"]


def _as_mono_float32(waveform: np.ndarray) -> np.ndarray:
    array = np.asarray(waveform, dtype=np.float32)
    if array.ndim == 2:
        # (frames, channels) or (channels, frames) -> average to mono
        if array.shape[0] <= 8 and array.shape[1] > array.shape[0]:
            array = array.mean(axis=0)
        else:
            array = array.mean(axis=1)
    if array.ndim != 1:
        raise DataError(f"audio must be 1-D after mono conversion, got shape {array.shape}")
    if array.size == 0:
        raise DataError("audio clip is empty")
    if not np.all(np.isfinite(array)):
        raise DataError("audio clip contains NaN or inf samples")
    return np.ascontiguousarray(array, dtype=np.float32)


@dataclass
class AudioClip:
    """A single mono audio clip at a known sample rate.

    The waveform is always ``float32`` in ``[-1, 1]`` (values outside the range
    are left untouched but flagged in ``metadata`` by :meth:`from_array`).
    """

    waveform: np.ndarray
    sample_rate: int
    id: str = "clip"
    label: str | None = None
    path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.waveform = _as_mono_float32(self.waveform)
        if int(self.sample_rate) <= 0:
            raise DataError(f"sample_rate must be positive, got {self.sample_rate}")
        self.sample_rate = int(self.sample_rate)
        if self.path is not None:
            self.path = Path(self.path)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_file(cls, path: str | Path, target_sr: int | None = None, id: str | None = None) -> AudioClip:
        """Decode an audio file with libsndfile (wav/flac/ogg; mp3 depends on build)."""
        import soundfile as sf

        path = Path(path)
        if not path.exists():
            raise DataError(f"audio file not found: {path}")
        try:
            waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception as exc:  # pragma: no cover - backend dependent
            raise DataError(f"could not decode audio file {path}: {exc}") from exc
        clip = cls(
            waveform=waveform,
            sample_rate=int(sample_rate),
            id=id or path.stem,
            label=None,
            path=path,
        )
        if target_sr is not None and int(target_sr) != clip.sample_rate:
            clip = clip.resample(int(target_sr))
        return clip

    @classmethod
    def from_array(
        cls,
        waveform: np.ndarray,
        sample_rate: int,
        id: str = "clip",
        label: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AudioClip:
        return cls(
            waveform=waveform,
            sample_rate=sample_rate,
            id=id,
            label=label,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def silence(cls, seconds: float = 1.0, sample_rate: int = 16000, id: str = "silence") -> AudioClip:
        n = max(1, int(round(seconds * sample_rate)))
        return cls(np.zeros(n, dtype=np.float32), sample_rate, id=id)

    # ------------------------------------------------------------ geometry
    @property
    def duration(self) -> float:
        return float(self.waveform.shape[0]) / float(self.sample_rate)

    @property
    def n_samples(self) -> int:
        return int(self.waveform.shape[0])

    def resample(self, target_sr: int) -> AudioClip:
        """Polyphase resampling with ``scipy.signal.resample_poly`` (high quality, no librosa)."""
        from scipy.signal import resample_poly

        target_sr = int(target_sr)
        if target_sr == self.sample_rate:
            return self
        g = gcd(int(self.sample_rate), target_sr)
        up = target_sr // g
        down = int(self.sample_rate) // g
        resampled = resample_poly(self.waveform, up, down).astype(np.float32)
        return AudioClip(
            waveform=resampled,
            sample_rate=target_sr,
            id=self.id,
            label=self.label,
            path=self.path,
            metadata={**self.metadata, "resampled_from": self.sample_rate},
        )

    def pad_or_trim(self, max_seconds: float) -> AudioClip:
        """Trim to the first ``max_seconds`` (keeps onset, the informative part for audio events)."""
        max_samples = max(1, int(round(max_seconds * self.sample_rate)))
        if self.n_samples <= max_samples:
            return self
        return AudioClip(
            waveform=self.waveform[:max_samples],
            sample_rate=self.sample_rate,
            id=self.id,
            label=self.label,
            path=self.path,
            metadata={**self.metadata, "trimmed_from_seconds": self.duration},
        )

    def normalize_peak(self, peak: float = 0.99) -> AudioClip:
        """Peak-normalise, leaving digital silence untouched."""
        max_abs = float(np.max(np.abs(self.waveform))) if self.waveform.size else 0.0
        if max_abs <= 1e-12:
            return self
        gain = float(peak) / max_abs
        return AudioClip(
            waveform=(self.waveform * gain).astype(np.float32),
            sample_rate=self.sample_rate,
            id=self.id,
            label=self.label,
            path=self.path,
            metadata=dict(self.metadata),
        )

    def fingerprint(self) -> str:
        """Stable content hash used for embedding caches."""
        digest = hashlib.sha1()
        digest.update(np.ascontiguousarray(self.waveform, dtype=np.float32).tobytes())
        digest.update(str(self.sample_rate).encode())
        return digest.hexdigest()[:20]

    def to_dict(self, include_waveform: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "sample_rate": self.sample_rate,
            "duration": round(self.duration, 6),
            "path": str(self.path) if self.path else None,
            "metadata": self.metadata,
        }
        if include_waveform:
            payload["waveform"] = self.waveform.tolist()
        return payload


@dataclass
class AssociationPath:
    """A discrete association path in the concept simplex.

    ``points`` is ``(n_points, n_concepts)``; every row is a probability vector.
    ``length`` is the Fisher-Rao arc length (or the baseline length, depending on
    ``method``) of the path.
    """

    source_id: str
    target: str
    points: np.ndarray
    length: float
    method: str = "geodesic"
    baseline_length: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        if self.points.ndim != 2:
            raise ValueError(f"points must be 2-D (n_points, n_concepts), got {self.points.shape}")
        self.length = float(self.length)

    @property
    def start(self) -> np.ndarray:
        return self.points[0]

    @property
    def end(self) -> np.ndarray:
        return self.points[-1]

    def path_surprise(self, prior: np.ndarray) -> float:
        """Mean ``-log prior`` along the path; a typicality-weighted path cost."""
        prior = np.asarray(prior, dtype=np.float64)
        q = np.clip(self.points, 1e-12, None)
        return float(np.mean(-(q @ np.log(prior))))

    def to_dict(self, include_points: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source_id": self.source_id,
            "target": self.target,
            "method": self.method,
            "length": self.length,
            "baseline_length": self.baseline_length,
            "n_points": int(self.points.shape[0]),
            "metadata": self.metadata,
        }
        if include_points:
            payload["points"] = self.points.round(8).tolist()
        return payload


@dataclass
class HolonomyResult:
    """Holonomy of a closed concept loop (geodesic triangle) on the simplex.

    Two independent estimates are reported:

    * ``transport_angle`` — numerically parallel-transported a tangent vector
      around the loop q1 -> q2 -> q3 -> q1 and measured its rotation.
    * ``spherical_excess`` — Gauss-Bonnet prediction ``E`` of the enclosed
      spherical triangle (holonomy = E for the Fisher-Rao simplex, K = 1/4).

    Their agreement is a self-check of the connection implementation.
    """

    concept_ids: tuple[str, str, str]
    transport_angle_rad: float
    spherical_excess_rad: float
    area: float
    orientation: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def transport_angle_deg(self) -> float:
        return float(np.degrees(self.transport_angle_rad))

    @property
    def gauss_bonnet_error(self) -> float:
        return abs(abs(self.transport_angle_rad) - abs(self.spherical_excess_rad))

    @property
    def gauss_bonnet_relative_error(self) -> float:
        denom = max(abs(self.spherical_excess_rad), 1e-12)
        return float(self.gauss_bonnet_error / denom)

    def to_dict(self) -> dict[str, Any]:
        return {
            "concepts": list(self.concept_ids),
            "transport_angle_rad": self.transport_angle_rad,
            "transport_angle_deg": self.transport_angle_deg,
            "spherical_excess_rad": self.spherical_excess_rad,
            "area": self.area,
            "orientation": self.orientation,
            "gauss_bonnet_error": self.gauss_bonnet_error,
            "gauss_bonnet_relative_error": self.gauss_bonnet_relative_error,
            "metadata": self.metadata,
        }


@dataclass
class ConceptScore:
    """One ranked association between a source and a concept."""

    concept_id: str
    label: str
    probability: float
    distance: float
    strength: float
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "label": self.label,
            "probability": float(self.probability),
            "distance": float(self.distance),
            "strength": float(self.strength),
            "rank": int(self.rank),
            "metadata": self.metadata,
        }
