"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

__all__ = [
    "AnalyzeRequest",
    "AssociateRequest",
    "GeodesicRequest",
    "HolonomyRequest",
    "ConceptScoreModel",
    "ConceptModel",
]


class ConceptModel(BaseModel):
    id: str
    label: str
    category: str
    token: str


class ConceptScoreModel(BaseModel):
    concept_id: str
    label: str
    probability: float
    distance: float
    strength: float
    rank: int


class AnalyzeRequest(BaseModel):
    audio_path: str = Field(..., description="Path to an audio file readable by libsndfile")
    top_k: int = Field(10, ge=1, le=200)
    metric: Literal["fisher", "chordal", "euclidean", "embedding"] = "fisher"


class AssociateRequest(AnalyzeRequest):
    target_concept: str | None = Field(None, description="Optional concept whose association path is traced")
    method: Literal["geodesic", "chordal", "euclidean", "relaxation"] = "geodesic"


class GeodesicRequest(BaseModel):
    audio_path: str
    concept_id: str
    method: Literal["geodesic", "chordal", "euclidean", "relaxation"] = "geodesic"
    num_points: int = Field(17, ge=3, le=256)


class HolonomyRequest(BaseModel):
    concepts: list[str] = Field(..., min_length=3, max_length=3)
    stability_samples: int = Field(0, ge=0, le=1024)
