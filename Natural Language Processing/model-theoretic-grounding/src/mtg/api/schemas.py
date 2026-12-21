"""Request/response schemas for the HTTP API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ParseRequest(BaseModel):
    text: str = Field(..., description="Sentence to parse.", examples=["Every man who runs sleeps."])
    max_parses: int = Field(8, ge=1, le=64)


class GroundRequest(BaseModel):
    text: str = Field(..., description="Claim to ground.")
    world_id: Optional[str] = Field(None, description="World to ground against.")
    use_probes: Optional[bool] = Field(
        None, description="Override probe usage (default: whatever the server is configured with)."
    )


class VerifyRequest(BaseModel):
    claim: str = Field(..., description="Claim to verify.")
    facts: List[str] = Field(
        default_factory=list,
        description="Atomic facts, one sentence each. A finite model is induced from them.",
    )
    world_id: str = Field("induced", description="Identifier for the induced model.")


class WorldCreateRequest(BaseModel):
    seed: Optional[int] = Field(None, description="Generate a random world with this seed.")
    world_id: Optional[str] = Field(None, description="Identifier to store the world under.")
    n_entities: int = Field(3, ge=1, le=8)
    n_nouns: int = Field(2, ge=1, le=6)
    n_attributes: int = Field(2, ge=0, le=6)
    n_transitive: int = Field(2, ge=0, le=6)
    model: Optional[Dict[str, Any]] = Field(
        None, description="Explicit model JSON (see GET /v1/worlds/{id})."
    )


class GenerateRequest(BaseModel):
    prompt: str = Field(..., description="Generation prompt.")
    world_id: Optional[str] = Field(None)
    max_new_tokens: int = Field(64, ge=1, le=512)
    verify: bool = Field(True, description="Ground every generated sentence.")


class GroundResponse(BaseModel):
    text: str
    world_id: str
    status: str
    reason: str
    confidence: float
    lf: Optional[str] = None
    symbolic: Dict[str, Any]
    probe: Dict[str, Any]
    scores: Dict[str, float]
    spans: List[Dict[str, Any]]
    n_parses: int
    explanation: List[str]


class HealthResponse(BaseModel):
    status: str
    version: str
    backend: str
    probes: bool
    worlds: int
