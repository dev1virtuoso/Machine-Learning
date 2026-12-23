"""AssociationSpace: the executable form of the theory.

An :class:`AssociationSpace` owns a fitted :class:`ConceptModel` (frozen backend
+ calibration + anchors) and exposes the association observables:

* ``q(a)``                  audio -> point on the Fisher-Rao simplex
* ``d_FR`` / ``d_chordal``  association distance and its flat baseline
* ``associate``            geodesic / chordal / relaxation paths
* ``holonomy``             curvature-induced twist of a concept loop
* ``directionality``       typicality drift of an association

It is the single object used by the CLI, the HTTP service and experiment 1, so
all three compute *identical* numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import AppConfig, GeometryConfig
from ..dynamics import NaturalGradientFlow
from ..errors import ConfigError, GeometryError
from ..geometry.simplex import SimplexGeometry
from ..models.backends.registry import create_backend
from ..models.concept_model import ConceptModel, FitReport
from ..models.concepts import ConceptSet
from ..types import AudioClip, AssociationPath, ConceptScore, HolonomyResult
from ..logging_utils import get_logger
from . import observables

__all__ = ["AssociationSpace"]

logger = get_logger("manifold.space")


class AssociationSpace:
    """Fitted statistical manifold + association geometry."""

    def __init__(
        self,
        model: ConceptModel,
        config: AppConfig | None = None,
        flow: NaturalGradientFlow | None = None,
    ) -> None:
        self.model = model
        self.config = config or AppConfig()
        self.geometry = model.simplex
        self.concepts = model.concepts
        self.flow = flow or NaturalGradientFlow(geometry=self.geometry)

    # ---------------------------------------------------------------- factory
    @classmethod
    def from_config(cls, config: AppConfig, prepare: bool = True) -> AssociationSpace:
        concept_path = config.resolve_path(config.concepts.path)
        concepts = ConceptSet.from_yaml(
            concept_path,
            include=config.concepts.include,
            exclude=config.concepts.exclude,
            prompt_templates=config.concepts.prompt_templates,
        )
        return cls.from_parts(config, concepts, prepare=prepare)

    @classmethod
    def from_parts(
        cls, config: AppConfig, concepts: ConceptSet, prepare: bool = True
    ) -> AssociationSpace:
        backend = create_backend(config, load=False)
        model = ConceptModel(backend, concepts, config.geometry)
        space = cls(model, config)
        if prepare:
            space.prepare()
        if config.geometry.temperature is not None:
            model.set_temperature(config.geometry.temperature)
        return space

    # -------------------------------------------------------------- lifecycle
    def prepare(self) -> None:
        self.model.prepare()

    def prepare_for_inference(self) -> AssociationSpace:
        """Build anchors without labels (text/one-hot modes) for serving."""
        self.model.build_anchors()
        return self

    def fit(
        self,
        train_clips: Sequence[AudioClip],
        train_labels: Sequence[str],
        min_train_per_concept: int = 1,
    ) -> FitReport:
        return self.model.fit(
            train_clips, train_labels, min_train_per_concept=min_train_per_concept
        )

    def close(self) -> None:
        self.model.close()

    # ------------------------------------------------------------- properties
    @property
    def n_concepts(self) -> int:
        return self.model.n_concepts

    @property
    def concept_ids(self) -> list[str]:
        return self.model.concept_ids

    @property
    def anchors(self) -> np.ndarray:
        return self.model.anchors

    @property
    def prior(self) -> np.ndarray:
        return self.model.prior

    @property
    def temperature(self) -> float:
        return self.model.temperature

    @property
    def config_geometry(self) -> GeometryConfig:
        return self.config.geometry

    # ------------------------------------------------------------- manifold
    def q(self, clips: Sequence[AudioClip]) -> np.ndarray:
        return self.model.q_audio(clips)

    def q_one(self, clip: AudioClip) -> np.ndarray:
        return self.model.q_audio_one(clip)

    def anchor_for(self, concept_id: str) -> np.ndarray:
        index = self.model.index
        if concept_id not in index:
            raise ConfigError(f"unknown concept {concept_id!r}")
        return self.anchors[index[concept_id]]

    def distances(self, clips: Sequence[AudioClip], metric: str = "fisher") -> np.ndarray:
        """Distance from each clip to every concept anchor, shape ``(N, C)``."""
        if metric == "fisher":
            return self.geometry.distance_matrix(self.q(clips), self.anchors)
        if metric == "chordal":
            return self.geometry.chordal_distance_matrix(self.q(clips), self.anchors)
        if metric == "euclidean":
            return self.geometry.euclidean_distance_matrix(self.q(clips), self.anchors)
        if metric == "embedding":
            return self._embedding_distances(clips)
        raise ConfigError(f"unknown distance metric {metric!r}")

    def _embedding_distances(self, clips: Sequence[AudioClip]) -> np.ndarray:
        concept_embeddings = self.model.backend.concept_embeddings()
        if concept_embeddings is None:
            raise GeometryError(
                "embedding baseline is unavailable for this backend (no shared concept embedding space); "
                "use metric='chordal' or 'fisher'"
            )
        audio = self.model.embed_audio(clips)
        audio_norm = audio / np.clip(np.linalg.norm(audio, axis=1, keepdims=True), 1e-12, None)
        concept_norm = concept_embeddings / np.clip(
            np.linalg.norm(concept_embeddings, axis=1, keepdims=True), 1e-12, None
        )
        return 1.0 - audio_norm @ concept_norm.T

    # -------------------------------------------------------------- ranking
    def associate(
        self,
        clip: AudioClip,
        top_k: int = 10,
        metric: str = "fisher",
        exclude: Sequence[str] = (),
    ) -> list[ConceptScore]:
        """Rank concepts for one clip by association strength."""
        q = self.q_one(clip)
        distances = self.distances([clip], metric=metric)[0]
        prior = self.prior
        excluded = set(exclude)
        order = np.argsort(distances)
        results: list[ConceptScore] = []
        for rank, index in enumerate(order):
            concept = self.concepts[int(index)]
            if concept.id in excluded:
                continue
            distance = float(distances[index])
            results.append(
                ConceptScore(
                    concept_id=concept.id,
                    label=concept.label,
                    probability=float(q[index]),
                    distance=distance,
                    strength=observables.association_strength(distance, self.config.geometry.strength_temperature),
                    rank=rank,
                    metadata={
                        "category": concept.category,
                        "prior": float(prior[index]),
                        "metric": metric,
                    },
                )
            )
            if len(results) >= top_k:
                break
        return results

    # ------------------------------------------------------------- paths
    def association_path(
        self,
        clip: AudioClip,
        concept_id: str,
        method: str = "geodesic",
        num_points: int | None = None,
    ) -> AssociationPath:
        """Compute one association path from an audio clip to a concept anchor."""
        q_start = self.q_one(clip)
        q_target = self.anchor_for(concept_id)
        n = int(num_points or self.config.geometry.geodesic_points)
        if method == "geodesic":
            points = self.geometry.geodesic(q_start, q_target, num_points=n)
            length = self.geometry.distance(q_start, q_target)
            baseline = self.geometry.chordal_distance(q_start, q_target)
            metadata = {"curvature": self.geometry.curvature, "baseline": "chordal"}
        elif method == "chordal":
            points = self.geometry.chordal_path(q_start, q_target, num_points=n)
            length = float(
                sum(self.geometry.chordal_distance(points[i], points[i + 1]) for i in range(points.shape[0] - 1))
            )
            baseline = self.geometry.distance(q_start, q_target)
            metadata = {"curvature": 0.0, "baseline": "fisher"}
        elif method == "euclidean":
            points = self.geometry.euclidean_path(q_start, q_target, num_points=n)
            length = float(self.geometry.euclidean_distance(q_start, q_target))
            baseline = self.geometry.distance(q_start, q_target)
            metadata = {"curvature": 0.0, "baseline": "fisher"}
        elif method == "relaxation":
            result = self.flow.integrate(q_start, q_target, record=True)
            points = result.points
            if points.shape[0] < 2:
                points = np.vstack([q_start, q_target])
            length = float(
                sum(self.geometry.distance(points[i], points[i + 1]) for i in range(points.shape[0] - 1))
            )
            baseline = self.geometry.distance(q_start, q_target)
            metadata = {
                "curvature": self.geometry.curvature,
                "hit_time": result.hit_time,
                "converged": result.converged,
                "final_kl": result.final_kl,
                "drift_angle": self.flow.drift_angle(q_start, q_target)["angle_rad"],
            }
        else:
            raise ConfigError(f"unknown association method {method!r}")
        return AssociationPath(
            source_id=clip.id,
            target=concept_id,
            points=points,
            length=float(length),
            method=method,
            baseline_length=float(baseline),
            metadata={
                **metadata,
                "concept_label": self.concepts.label_of(concept_id),
                "temperature": self.temperature,
                "anchor_mode": self.config.geometry.anchor_mode,
            },
        )

    # ---------------------------------------------------------- holonomy
    def holonomy(self, concept_ids: Sequence[str]) -> HolonomyResult:
        if len(concept_ids) != 3:
            raise ConfigError("holonomy requires exactly three concept ids")
        points = [self.anchor_for(cid) for cid in concept_ids]
        report = self.geometry.holonomy_triangle(*points, concept_ids=tuple(concept_ids))
        report.metadata.update(
            {
                "curvature_estimate": report.spherical_excess_rad / max(report.area, 1e-12),
                "theory_curvature": self.geometry.curvature,
                "temperature": self.temperature,
                "anchor_mode": self.config.geometry.anchor_mode,
            }
        )
        return report

    def holonomy_stability(self, concept_ids: Sequence[str], noise_concentration: float = 500.0, n_samples: int = 64) -> dict:
        points = [self.anchor_for(cid) for cid in concept_ids]
        return observables.holonomy_stability(
            *points, geometry=self.geometry, concentration=noise_concentration, n_samples=n_samples
        )

    # ------------------------------------------------------- directionality
    def directionality(self, clip: AudioClip, concept_id: str) -> observables.DirectionalityResult:
        q_source = self.q_one(clip)
        q_target = self.anchor_for(concept_id)
        return observables.directionality(q_source, q_target, self.prior, geometry=self.geometry)

    def path_surprise(self, path: AssociationPath) -> float:
        return observables.path_surprise(path.points, self.prior)

    def drift_angle(self, clip: AudioClip, concept_id: str) -> dict:
        return self.flow.drift_angle(self.q_one(clip), self.anchor_for(concept_id))

    # ------------------------------------------------------------- reporting
    def geometry_report(self) -> dict:
        mean_entropy = float(np.mean([self.geometry.entropy(row) for row in self.anchors]))
        report = {
            "metric": "fisher_rao",
            "manifold": "probability simplex over concepts",
            "n_concepts": self.n_concepts,
            "dimension": self.n_concepts - 1,
            "curvature": self.geometry.curvature,
            "curvature_note": "constant positive curvature K=1/4 (radius-2 sphere); a prediction, not a parameter",
            "temperature": self.temperature,
            "anchor_mode": self.config.geometry.anchor_mode,
            "mean_anchor_entropy_bits": mean_entropy,
            "prior_entropy_bits": self.geometry.entropy(self.prior),
            "calibration": None if self.model.calibration is None else self.model.calibration.to_dict(),
        }
        return report

    def info(self) -> dict:
        payload = self.model.info()
        payload["space"] = self.geometry_report()
        return payload

    # --------------------------------------------------------------- state
    def save_state(self, path: str | Path) -> Path:
        """Persist calibration + anchors so a server can start without refitting."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "format": 1,
            "backend": self.model.backend.name,
            "anchor_mode": self.config.geometry.anchor_mode,
            "temperature": self.temperature,
            "concept_ids": self.concept_ids,
            "concept_fingerprint": self.concepts.fingerprint(),
            "calibration": None if self.model.calibration is None else self.model.calibration.to_dict(),
        }
        np.savez_compressed(
            path,
            anchors=self.anchors.astype(np.float64),
            prior=self.prior.astype(np.float64),
            metadata=np.asarray(json.dumps(metadata)),
        )
        logger.info("saved association state to %s", path)
        return path

    def load_state(self, path: str | Path, validate: bool = True) -> AssociationSpace:
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"state file not found: {path}")
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata"]))
            anchors = np.asarray(payload["anchors"], dtype=np.float64)
            prior = np.asarray(payload["prior"], dtype=np.float64)
        if validate:
            if metadata.get("concept_ids") != self.concept_ids:
                raise ConfigError("state file was fitted on a different concept vocabulary")
            stored_fingerprint = metadata.get("concept_fingerprint")
            if stored_fingerprint and stored_fingerprint != self.concepts.fingerprint():
                raise ConfigError(
                    "state file was fitted on a different concept fingerprint "
                    "(concept labels or prompt templates changed); refit the state"
                )
            if int(anchors.shape[0]) != self.n_concepts:
                raise ConfigError("state file anchor count does not match the concept set")
        self.model._anchors = anchors
        self.model._prior = prior / prior.sum()
        self.model._temperature = float(metadata.get("temperature", self.model.temperature))
        logger.info("loaded association state from %s (T=%.4f)", path, self.model._temperature)
        return self
