"""Typed configuration with YAML loading and explicit override semantics.

Configuration is split into four blocks (backend, concepts, geometry,
experiment) plus run-level paths.  Every unknown key is rejected so that a typo
in a YAML file fails loudly instead of silently changing a scientific default.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .errors import ConfigError

__all__ = [
    "AppConfig",
    "BackendConfig",
    "ConceptsConfig",
    "GeometryConfig",
    "ExperimentConfig",
    "load_config",
    "default_config",
    "PROJECT_ROOT",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: Data/config files shipped inside the wheel (see pyproject force-include).
PACKAGE_DATA = Path(__file__).resolve().parent / "_data"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class BackendConfig(_Model):
    """Audio-text backend selection and inference settings."""

    name: Literal["synthetic", "clap", "qwen_audio"] = "synthetic"
    model_id: str | None = None
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    target_sample_rate: int = 48000
    max_audio_seconds: float = 10.0
    batch_size: int = 8
    #: Cap on the number of concepts used by a single model forward pass.
    max_concepts: int = 64
    #: Qwen only: score concepts by full token sequence instead of first token.
    concept_scoring: Literal["first_token", "sequence"] = "first_token"
    #: Qwen only: prompt template appended after the audio chat turn.
    decision_prompt: str = "The sound most strongly evokes the concept"
    #: Synthetic backend only: embedding dimension.
    synthetic_dim: int = 32
    #: Synthetic backend only: per-dimension embedding noise.
    synthetic_noise: float = 1.5
    #: Synthetic backend only: spread of concept centroids.
    synthetic_separation: float = 1.0
    #: Synthetic backend only: RBF concept-head width (larger = softer head).
    synthetic_sigma: float = 3.0

    @field_validator("target_sample_rate")
    @classmethod
    def _positive_sr(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("target_sample_rate must be positive")
        return value


class ConceptsConfig(_Model):
    """Concept vocabulary definition."""

    path: str = "data/concepts/core50.yaml"
    prompt_templates: list[str] = Field(
        default_factory=lambda: [
            "the sound of {label}",
            "a recording of {label}",
            "{label}",
        ]
    )
    #: Optional subset selection (concept ids); empty means "all".
    include: list[str] = Field(default_factory=list)
    #: Optional exclusion list applied after inclusion.
    exclude: list[str] = Field(default_factory=list)

    @field_validator("prompt_templates")
    @classmethod
    def _templates_contain_label(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one prompt template is required")
        for template in value:
            if "{label}" not in template:
                raise ValueError(f"prompt template must contain '{{label}}': {template!r}")
        return value


class GeometryConfig(_Model):
    """Fisher-Rao geometry and calibration settings."""

    #: Probability floor applied before every geometric operation.
    floor: float = 1e-8
    #: Epistemic smoothing: q <- (1-s) q + s/C.  Zero for well-calibrated heads;
    #: small positive values keep near-deterministic heads (e.g. Qwen) on a
    #: non-degenerate statistical manifold.
    smoothing: float = 0.0
    #: Number of points sampled on a geodesic path.
    geodesic_points: int = 17
    #: ``none`` disables calibration; ``temperature`` fits a single temperature.
    calibration: Literal["none", "temperature"] = "temperature"
    #: Manual temperature override (skips fitting when set).
    temperature: float | None = None
    #: How concept targets are represented on the manifold.
    anchor_mode: Literal["prototype", "text", "onehot"] = "prototype"
    onehot_smoothing: float = 0.02
    #: Flat baseline used for the experiment: ``euclidean`` (L2 in probability
    #: coordinates), ``embedding`` (cosine in the audio-text embedding space) or
    #: ``chordal`` (sqrt-probability chord; monotone in Fisher-Rao and therefore
    #: ranking-equivalent -- kept as a diagnostic only).
    baseline: Literal["euclidean", "embedding", "chordal"] = "euclidean"
    #: Temperature used to convert distance to association strength.
    strength_temperature: float = 0.25
    #: Curvature of the Fisher-Rao simplex, K = 1/4 (radius 2 sphere).
    curvature: float = 0.25
    #: Numerical pullback-geometry settings.
    pullback_dims: int = 8
    pullback_points: int = 11

    @field_validator("floor")
    @classmethod
    def _floor(cls, value: float) -> float:
        if not (0.0 < value < 0.5):
            raise ValueError("floor must lie in (0, 0.5)")
        return value

    @field_validator("smoothing")
    @classmethod
    def _smoothing(cls, value: float) -> float:
        if not (0.0 <= value < 1.0):
            raise ValueError("smoothing must lie in [0, 1)")
        return value

    @field_validator("geodesic_points")
    @classmethod
    def _points(cls, value: int) -> int:
        if value < 3:
            raise ValueError("geodesic_points must be >= 3")
        return value

    @field_validator("strength_temperature")
    @classmethod
    def _strength_temperature(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("strength_temperature must be positive")
        return value


class ExperimentConfig(_Model):
    """Experiment-1 protocol and statistics settings."""

    n_trials: int = 200
    n_distractors: int = 1
    bootstrap_samples: int = 2000
    alpha: float = 0.05
    seed: int = 0
    latency_repeats: int = 100
    #: Fraction of labelled clips used to estimate concept prototype anchors.
    train_fraction: float = 0.5
    #: Minimum number of training clips per concept for prototype anchors.
    min_train_per_concept: int = 1

    @field_validator("n_trials", "bootstrap_samples", "latency_repeats")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be positive")
        return value

    @field_validator("train_fraction")
    @classmethod
    def _fraction(cls, value: float) -> float:
        if not (0.0 < value < 1.0):
            raise ValueError("train_fraction must lie in (0, 1)")
        return value


class AppConfig(_Model):
    """Root configuration object."""

    backend: BackendConfig = Field(default_factory=BackendConfig)
    concepts: ConceptsConfig = Field(default_factory=ConceptsConfig)
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    output_dir: str = "results"
    cache_dir: str = ".cache"
    log_level: str = "INFO"
    seed: int = 0

    # ------------------------------------------------------------- paths
    def resolve_path(self, value: str | Path) -> Path:
        """Resolve a config path against CWD, then the checkout, then the wheel.

        Resolution order matters for deployment: a service can override bundled
        assets from its working directory without reinstalling the package.
        """
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        if path.exists():
            return path.resolve()
        if path.parts and path.parts[0] == "configs":
            packaged = PACKAGE_DATA.joinpath(*path.parts)
            if packaged.exists():
                return packaged
        if path.parts and path.parts[0] == "data":
            # force-include maps ``data/<x>`` to ``frad/_data/<x>``.
            packaged = PACKAGE_DATA.joinpath(*path.parts[1:])
            if packaged.exists():
                return packaged
        return (PROJECT_ROOT / path).resolve()

    def ensure_dirs(self) -> None:
        self.resolve_path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cache_dir).expanduser().mkdir(parents=True, exist_ok=True)


def default_config() -> AppConfig:
    """Return the built-in defaults (the spec of a reproducible run)."""
    return AppConfig()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _env_overrides() -> dict[str, Any]:
    """Minimal, explicit env-var overrides: ``FRAD_BACKEND``, ``FRAD_DEVICE``, ``FRAD_OUTPUT_DIR``."""
    mapping = {
        "FRAD_BACKEND": ("backend", "name"),
        "FRAD_DEVICE": ("backend", "device"),
        "FRAD_MODEL_ID": ("backend", "model_id"),
        "FRAD_OUTPUT_DIR": ("output_dir",),
        "FRAD_CACHE_DIR": ("cache_dir",),
        "FRAD_LOG_LEVEL": ("log_level",),
    }
    overrides: dict[str, Any] = {}
    for env_name, keys in mapping.items():
        raw = os.environ.get(env_name)
        if raw is None or raw == "":
            continue
        node = overrides
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = raw
    return overrides


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> AppConfig:
    """Load configuration from YAML, then environment, then explicit overrides.

    Precedence (low to high): built-in defaults, YAML file, ``FRAD_*`` env vars,
    ``overrides`` dictionary.
    """
    payload: dict[str, Any] = {}
    if path is not None:
        config_path = Path(path).expanduser()
        if not config_path.exists():
            raise ConfigError(f"config file not found: {config_path}")
        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"config root must be a mapping, got {type(loaded).__name__}")
        payload = loaded
    merged = _deep_merge(payload, _env_overrides())
    if overrides:
        merged = _deep_merge(merged, overrides)
    try:
        return AppConfig.model_validate(merged)
    except Exception as exc:  # pydantic.ValidationError
        raise ConfigError(f"invalid configuration: {exc}") from exc
