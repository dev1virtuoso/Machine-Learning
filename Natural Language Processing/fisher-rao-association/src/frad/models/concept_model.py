"""ConceptModel: the bridge from a frozen backend to the statistical manifold.

One object owns every modelling decision between raw audio and a point on the
simplex:

1. backend logits  -> temperature-calibrated softmax -> ``q(a) in Delta^{C-1}``;
2. concept anchors -> ``q_c`` (text prompt, train-set prototype, or one-hot);
3. empirical concept prior ``pi`` -> the semantic potential used by the
   directionality observable.

Everything downstream (geometry, dynamics, experiments) consumes only
``q(a)``, ``q_c`` and ``pi``; that keeps the theory layer independent of which
model produced the distributions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..config import GeometryConfig
from ..errors import CalibrationError, ConfigError
from ..geometry.simplex import SimplexGeometry
from ..types import AudioClip
from ..logging_utils import get_logger
from ..utils import softmax, timer
from .backends.base import AudioConceptBackend
from .calibration import CalibrationReport, TemperatureCalibrator
from .concepts import ConceptSet

__all__ = ["ConceptModel", "FitReport"]

logger = get_logger("concept_model")


@dataclass
class FitReport:
    """Auditable summary of one calibration/anchor fitting run."""

    backend: str
    n_concepts: int
    n_train: int
    anchor_mode: str
    temperature: float
    calibration: CalibrationReport | None
    mean_anchor_entropy: float
    prior: np.ndarray
    notes: list[str] = field(default_factory=list)

    @property
    def calibration_usable(self) -> bool:
        return self.calibration is None or self.calibration.usable

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "n_concepts": self.n_concepts,
            "n_train": self.n_train,
            "anchor_mode": self.anchor_mode,
            "temperature": self.temperature,
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "mean_anchor_entropy_nats": self.mean_anchor_entropy,
            "prior": self.prior.round(8).tolist(),
            "notes": self.notes,
        }


class ConceptModel:
    """Frozen audio-text model + calibration + concept anchors."""

    def __init__(
        self,
        backend: AudioConceptBackend,
        concepts: ConceptSet,
        geometry: GeometryConfig | None = None,
        cache_size: int = 4096,
    ) -> None:
        self.backend = backend
        self.concepts = concepts
        self.config = geometry or GeometryConfig()
        self.simplex = SimplexGeometry(floor=self.config.floor, geodesic_points=self.config.geodesic_points)
        self._cache_size = int(cache_size)
        self._q_cache: dict[str, np.ndarray] = {}
        self._logit_cache: dict[str, np.ndarray] = {}
        self._temperature: float | None = None
        self._calibration: CalibrationReport | None = None
        self._anchors: np.ndarray | None = None
        self._prior: np.ndarray | None = None
        self._logger = logger

    # ------------------------------------------------------------ lifecycle
    def prepare(self) -> None:
        with timer() as elapsed:
            self.backend.load()
            self.backend.prepare_concepts(self.concepts)
        self._logger.info(
            "prepared %s backend with %d concepts in %.2fs", self.backend.name, len(self.concepts), elapsed.elapsed
        )

    @property
    def n_concepts(self) -> int:
        return len(self.concepts)

    @property
    def concept_ids(self) -> list[str]:
        return self.concepts.ids

    @property
    def index(self) -> dict[str, int]:
        return self.concepts.index

    @property
    def temperature(self) -> float:
        if self._temperature is not None:
            return self._temperature
        return float(self.backend.default_temperature)

    @property
    def calibration(self) -> CalibrationReport | None:
        return self._calibration

    @property
    def prepared(self) -> bool:
        return bool(self.backend.is_loaded and self._anchors is not None)

    # --------------------------------------------------------------- logits
    def raw_logits(self, clips: Sequence[AudioClip]) -> np.ndarray:
        self.backend.ensure_concepts(self.concepts)
        if not clips:
            return np.zeros((0, self.n_concepts))
        keys = [self._cache_key(clip) for clip in clips]
        missing = [(clip, key) for clip, key in zip(clips, keys, strict=True) if key not in self._logit_cache]
        if missing:
            logits = self.backend.concept_logits([clip for clip, _ in missing])
            if logits.shape != (len(missing), self.n_concepts):
                raise CalibrationError(
                    f"backend returned logits of shape {logits.shape}, expected {(len(missing), self.n_concepts)}"
                )
            for (clip, key), row in zip(missing, logits, strict=True):
                if len(self._logit_cache) >= self._cache_size:
                    self._logit_cache.pop(next(iter(self._logit_cache)))
                self._logit_cache[key] = np.asarray(row, dtype=np.float64)
        return np.stack([self._logit_cache[key] for key in keys], axis=0)

    def clear_caches(self) -> None:
        self._q_cache.clear()
        self._logit_cache.clear()

    def raw_anchor_logits(self) -> np.ndarray:
        self.backend.ensure_concepts(self.concepts)
        logits = np.asarray(self.backend.anchor_logits(), dtype=np.float64)
        if logits.shape != (self.n_concepts, self.n_concepts):
            raise CalibrationError(
                f"backend returned anchor logits of shape {logits.shape}, expected {(self.n_concepts,) * 2}"
            )
        return logits

    # ---------------------------------------------------------- calibration
    def set_temperature(self, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self._temperature = float(temperature)
        self._q_cache.clear()
        self._anchors = None
        self._prior = None

    def calibrate(self, clips: Sequence[AudioClip], labels: Sequence[str]) -> CalibrationReport:
        logits = self.raw_logits(clips)
        label_indices = self._label_indices(labels)
        calibrator = TemperatureCalibrator()
        report = calibrator.fit(logits, label_indices)
        previous_temperature = self._temperature
        self._calibration = report
        self._temperature = report.temperature
        # q(a) depends on the temperature; keep the cache when the fit is
        # unchanged (e.g. re-running the "hard" protocol on the same split).
        if previous_temperature is None or abs(previous_temperature - report.temperature) > 1e-12:
            self._q_cache.clear()
        self._anchors = None
        self._prior = None
        for note in report.notes:
            self._logger.warning("calibration: %s", note)
        return report

    # -------------------------------------------------------------- simplex
    def q_from_logits(self, logits: np.ndarray) -> np.ndarray:
        probabilities = softmax(np.asarray(logits), temperature=self.temperature)
        smoothing = float(self.config.smoothing)
        if smoothing > 0.0:
            probabilities = (1.0 - smoothing) * probabilities + smoothing / probabilities.shape[1]
        return np.stack([self.simplex.q(row) for row in probabilities], axis=0)

    @staticmethod
    def _cache_key(clip: AudioClip) -> str:
        """Cache key including every field a backend may condition on.

        A waveform-only hash is insufficient: metadata can carry the simulated
        concept id (synthetic backend) or an explicit embedding, so two clips
        with identical samples can legitimately produce different distributions.
        """
        parts = [clip.fingerprint(), str(clip.label), str(clip.metadata.get("concept_id"))]
        embedding = clip.metadata.get("synthetic_embedding")
        if embedding is not None:
            import hashlib

            array = np.asarray(embedding, dtype=np.float64)
            parts.append(hashlib.sha1(array.tobytes()).hexdigest())
        return "|".join(parts)

    def q_audio(self, clips: Sequence[AudioClip]) -> np.ndarray:
        self.backend.ensure_concepts(self.concepts)
        if not clips:
            return np.zeros((0, self.n_concepts))
        keys = [self._cache_key(clip) for clip in clips]
        missing = [(clip, key) for clip, key in zip(clips, keys, strict=True) if key not in self._q_cache]
        if missing:
            logits = self.raw_logits([clip for clip, _ in missing])
            probabilities = self.q_from_logits(logits)
            for (clip, key), row in zip(missing, probabilities, strict=True):
                if len(self._q_cache) >= self._cache_size:
                    self._q_cache.pop(next(iter(self._q_cache)))
                self._q_cache[key] = row
        return np.stack([self._q_cache[key] for key in keys], axis=0)

    def q_audio_one(self, clip: AudioClip) -> np.ndarray:
        return self.q_audio([clip])[0]

    # --------------------------------------------------------------- anchors
    def text_anchors(self) -> np.ndarray:
        logits = self.raw_anchor_logits()
        return self.q_from_logits(logits)

    def onehot_anchors(self) -> np.ndarray:
        smoothing = float(self.config.onehot_smoothing)
        anchors = np.full((self.n_concepts, self.n_concepts), smoothing / self.n_concepts)
        anchors[np.arange(self.n_concepts), np.arange(self.n_concepts)] += 1.0 - smoothing
        return anchors / anchors.sum(axis=1, keepdims=True)

    def build_anchors(
        self,
        train_clips: Sequence[AudioClip] | None = None,
        train_labels: Sequence[str] | None = None,
        min_train_per_concept: int = 1,
    ) -> np.ndarray:
        """Anchor distributions ``q_c`` according to ``config.anchor_mode``."""
        mode = self.config.anchor_mode
        if mode == "onehot":
            self._anchors = self.onehot_anchors()
            return self._anchors
        if mode == "text":
            self._anchors = self.text_anchors()
            return self._anchors
        if mode != "prototype":
            raise ConfigError(f"unknown anchor_mode {mode!r}")
        if not train_clips:
            self._logger.warning("anchor_mode=prototype without training clips; falling back to text anchors")
            self._anchors = self.text_anchors()
            return self._anchors
        q_train = self.q_audio(train_clips)
        label_indices = self._label_indices(train_labels or [])
        text = self.text_anchors()
        anchors = np.zeros_like(text)
        counts = np.zeros(self.n_concepts, dtype=int)
        for concept_index in range(self.n_concepts):
            rows = q_train[label_indices == concept_index]
            counts[concept_index] = rows.shape[0]
            if counts[concept_index] >= max(1, int(min_train_per_concept)):
                anchors[concept_index] = self.simplex.mean_point(rows)
            else:
                anchors[concept_index] = text[concept_index]
        missing = np.where(counts == 0)[0]
        if missing.size:
            self._logger.warning(
                "%d concepts have no training clips; their anchors fall back to text prompts", len(missing)
            )
        self._anchors = anchors
        return anchors

    def fit(
        self,
        train_clips: Sequence[AudioClip],
        train_labels: Sequence[str],
        calibrate: bool | None = None,
        min_train_per_concept: int = 1,
    ) -> FitReport:
        """Calibrate the head, build anchors and estimate the concept prior."""
        if len(train_clips) != len(train_labels):
            raise CalibrationError("train clips and labels have different lengths")
        self.backend.ensure_concepts(self.concepts)
        notes: list[str] = []
        do_calibrate = (self.config.calibration == "temperature") if calibrate is None else calibrate
        if self.config.temperature is not None:
            self.set_temperature(float(self.config.temperature))
            notes.append(f"manual temperature override T={self.config.temperature:.4f}")
        elif do_calibrate:
            report = self.calibrate(train_clips, train_labels)
            if not report.usable:
                notes.append("calibration report flagged the head as not usable; geometry results are diagnostic only")
        else:
            self._temperature = float(self.backend.default_temperature)
            notes.append(f"calibration disabled; using backend native temperature {self._temperature:.4f}")
        anchors = self.build_anchors(
            train_clips, train_labels, min_train_per_concept=min_train_per_concept
        )
        q_train = self.q_audio(train_clips)
        prior = np.clip(q_train.mean(axis=0), 1e-12, None)
        self._prior = prior / prior.sum()
        anchor_entropy = float(np.mean([self.simplex.entropy(row) for row in anchors]))
        return FitReport(
            backend=self.backend.name,
            n_concepts=self.n_concepts,
            n_train=len(train_clips),
            anchor_mode=self.config.anchor_mode,
            temperature=self.temperature,
            calibration=self._calibration,
            mean_anchor_entropy=anchor_entropy,
            prior=self._prior,
            notes=notes,
        )

    @property
    def anchors(self) -> np.ndarray:
        if self._anchors is None:
            self.build_anchors()
        assert self._anchors is not None
        return self._anchors

    @property
    def prior(self) -> np.ndarray:
        if self._prior is None:
            self._prior = self.anchors.mean(axis=0)
            self._prior = self._prior / self._prior.sum()
        return self._prior

    # --------------------------------------------------------------- helpers
    def _label_indices(self, labels: Sequence[str]) -> np.ndarray:
        index = self.index
        missing = sorted({label for label in labels if label not in index})
        if missing:
            raise ConfigError(f"labels not in concept set: {missing}")
        return np.asarray([index[label] for label in labels], dtype=np.int64)

    def embed_audio(self, clips: Sequence[AudioClip]) -> np.ndarray:
        self.backend.ensure_concepts(self.concepts)
        return np.asarray(self.backend.embed_audio(list(clips)), dtype=np.float64)

    def info(self) -> dict:
        return {
            "backend": self.backend.info().to_dict(),
            "concepts": {
                "name": self.concepts.name,
                "n_concepts": len(self.concepts),
                "fingerprint": self.concepts.fingerprint(),
                "categories": sorted({c.category for c in self.concepts}),
            },
            "geometry": {
                "temperature": self.temperature,
                "anchor_mode": self.config.anchor_mode,
                "floor": self.config.floor,
                "calibrated": self._calibration is not None,
                "anchors_ready": self._anchors is not None,
            },
        }

    def close(self) -> None:
        self.backend.close()
        self._q_cache.clear()
