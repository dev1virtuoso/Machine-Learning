"""FastAPI service exposing the grounding layer.

Run it with::

    mtg serve --port 8000
    # or
    uvicorn mtg.api.main:app --host 0.0.0.0 --port 8000

Environment variables
---------------------
``MTG_CONFIG``
    Path to a YAML config file.
``MTG_BACKEND``
    ``qwen``, ``hash`` or ``auto`` (default ``auto``).
``MTG_MODEL_ID``
    Hugging Face model id (default ``Qwen/Qwen2.5-0.5B-Instruct``).
``MTG_CACHE_DIR``
    Hugging Face cache directory (default ``.cache/hf`` inside the repo).
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .. import __version__
from ..app import GroundingSystem
from ..config import Config
from ..worlds import World, generate_world
from .schemas import (
    GenerateRequest,
    GroundRequest,
    GroundResponse,
    HealthResponse,
    ParseRequest,
    VerifyRequest,
    WorldCreateRequest,
)

logger = logging.getLogger("mtg.api")

STATE: Dict[str, Any] = {"system": None, "error": None}


def build_system(config: Optional[Config] = None) -> GroundingSystem:
    return GroundingSystem.create(config or Config.load(os.environ.get("MTG_CONFIG") or None))


def create_app(
    config: Optional[Config] = None,
    system: Optional[GroundingSystem] = None,
) -> FastAPI:
    """Application factory (also used by the tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if system is None:
            try:
                STATE["system"] = build_system(config)
                STATE["error"] = None
            except Exception as exc:  # pragma: no cover - startup failure
                logger.exception("failed to initialise grounding system")
                STATE["system"] = None
                STATE["error"] = str(exc)
        else:
            STATE["system"] = system
        yield
        STATE["system"] = None

    api = FastAPI(
        title="Model-Theoretic Grounding",
        version=__version__,
        description=(
            "Semantic grounding for language models: categorial parsing to typed "
            "lambda terms, exact model checking against a finite world, and lightweight "
            "probes over frozen hidden states that predict semantic types and claim "
            "verity. Returns a supported / contradicted / unverifiable verdict."
        ),
        lifespan=lifespan,
    )

    def get_system() -> GroundingSystem:
        current = STATE.get("system")
        if current is None:
            raise HTTPException(
                status_code=503,
                detail=f"grounding system unavailable: {STATE.get('error')}",
            )
        return current

    @api.get("/healthz", response_model=HealthResponse)
    def healthz() -> HealthResponse:
        current = STATE.get("system")
        return HealthResponse(
            status="ok" if current else "degraded",
            version=__version__,
            backend=current.backend.name if current and current.backend else "none",
            probes=bool(current and current.has_probes),
            worlds=len(current.worlds) if current else 0,
        )

    @api.get("/v1/info")
    def info() -> Dict[str, Any]:
        return get_system().status().to_json()

    @api.post("/v1/parse")
    def parse(request: ParseRequest) -> Dict[str, Any]:
        system = get_system()
        result = system.parse(request.text)
        payload = result.to_json()
        payload["parses"] = payload["parses"][: request.max_parses]
        return payload

    @api.post("/v1/ground", response_model=GroundResponse)
    def ground(request: GroundRequest) -> Dict[str, Any]:
        system = get_system()
        try:
            result = system.ground(
                request.text, world_id=request.world_id, use_probes=request.use_probes
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return result.to_json()

    @api.post("/v1/verify", response_model=GroundResponse)
    def verify(request: VerifyRequest) -> Dict[str, Any]:
        system = get_system()
        result = system.verify(request.facts, request.claim, world_id=request.world_id)
        return result.to_json()

    @api.get("/v1/worlds")
    def list_worlds() -> Dict[str, Any]:
        system = get_system()
        return {
            "worlds": [
                {
                    "id": world.world_id,
                    "entities": list(world.entities),
                    "facts": len(world.facts),
                    "nouns": list(world.nouns),
                    "transitives": list(world.transitives),
                }
                for world in system.worlds.values()
            ]
        }

    @api.get("/v1/worlds/{world_id}")
    def get_world(world_id: str) -> Dict[str, Any]:
        system = get_system()
        if world_id not in system.worlds:
            raise HTTPException(status_code=404, detail=f"unknown world {world_id!r}")
        world = system.worlds[world_id]
        return {**world.to_json(), "context": world.context_text()}

    @api.post("/v1/worlds")
    def create_world(request: WorldCreateRequest) -> Dict[str, Any]:
        system = get_system()
        if request.model:
            world = World.from_json(request.model)
        else:
            world = generate_world(
                seed=request.seed if request.seed is not None else 0,
                lexicon=system.lexicon,
                n_entities=request.n_entities,
                n_nouns=request.n_nouns,
                n_attributes=request.n_attributes,
                n_transitive=request.n_transitive,
                world_id=request.world_id,
            )
        if request.world_id:
            world.world_id = request.world_id
            world.model.name = request.world_id
        system.add_world(world)
        return {**world.to_json(), "context": world.context_text()}

    @api.post("/v1/generate")
    def generate(request: GenerateRequest) -> Dict[str, Any]:
        system = get_system()
        world = system.require_world(request.world_id)
        try:
            return system.generate(
                request.prompt,
                world,
                max_new_tokens=request.max_new_tokens,
                verify=request.verify,
            )
        except Exception as exc:  # generation unavailable on the hash backend
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.exception_handler(KeyError)
    async def key_error_handler(request, exc):  # pragma: no cover - defensive
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    return api


app = create_app()
