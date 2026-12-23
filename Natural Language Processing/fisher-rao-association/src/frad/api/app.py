"""FastAPI application factory and endpoints.

Run locally::

    frad serve --config configs/clap.yaml --state state/clap.npz

Run with uvicorn directly::

    FRAD_CONFIG=configs/clap.yaml uvicorn "frad.api.app:app_factory" --factory --port 8000

The service is designed for a single process with one loaded model.  Model
inference is serialised by a lock; geometry after inference is sub-millisecond.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..config import AppConfig, load_config
from ..errors import FradError
from ..logging_utils import get_logger
from ..version import __version__
from .schemas import AnalyzeRequest, AssociateRequest, GeodesicRequest, HolonomyRequest
from .service import AssociationService

__all__ = ["create_app", "app_factory"]

logger = get_logger("api.app")


def create_app(config: AppConfig | None = None, state: str | None = None) -> FastAPI:
    """Build a FastAPI app with a loaded association service."""
    config = config or load_config()
    service = AssociationService(config, state=state)
    app = FastAPI(
        title="FRAD — Fisher-Rao Association Dynamics",
        version=__version__,
        description=(
            "Computable information geometry of audio-to-concept association. "
            "The manifold is the simplex of predictive concept distributions with the "
            "Fisher-Rao metric (curvature K = 1/4); association strength is geodesic "
            "length, directionality is surprisal drift, and holonomy is the twist of a "
            "concept loop."
        ),
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.service = service
    app.state.config = config
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.environ.get("FRAD_CORS_ORIGINS", "*").split(","),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response

    @app.exception_handler(FradError)
    async def frad_error_handler(request: Request, exc: FradError):
        return JSONResponse(status_code=400, content={"error": type(exc).__name__, "detail": str(exc)})

    # ------------------------------------------------------------------ meta
    @app.get("/health", tags=["meta"])
    def health() -> dict:
        return service.health()

    @app.get("/info", tags=["meta"])
    def info() -> dict:
        return service.info()

    @app.get("/concepts", tags=["meta"])
    def concepts() -> dict:
        return {"concepts": service.concepts(), "n_concepts": len(service.concepts())}

    @app.get("/metrics", tags=["meta"])
    def metrics() -> dict:
        return service.metrics()

    # -------------------------------------------------------------- analyze
    @app.post("/analyze", tags=["association"])
    def analyze(request: AnalyzeRequest) -> dict:
        return service.analyze(audio_path=request.audio_path, top_k=request.top_k, metric=request.metric)

    @app.post("/analyze/upload", tags=["association"])
    async def analyze_upload(
        file: UploadFile = File(...),
        top_k: int = Form(10),
        metric: str = Form("fisher"),
    ) -> dict:
        payload = await file.read()
        return service.analyze(upload=payload, filename=file.filename or "upload.wav", top_k=top_k, metric=metric)

    @app.post("/associate", tags=["association"])
    def associate(request: AssociateRequest) -> dict:
        return service.associate(
            audio_path=request.audio_path,
            top_k=request.top_k,
            metric=request.metric,
            target_concept=request.target_concept,
            method=request.method,
        )

    @app.post("/associate/upload", tags=["association"])
    async def associate_upload(
        file: UploadFile = File(...),
        top_k: int = Form(10),
        metric: str = Form("fisher"),
        target_concept: str | None = Form(None),
        method: str = Form("geodesic"),
    ) -> dict:
        payload = await file.read()
        return service.associate(
            upload=payload,
            filename=file.filename or "upload.wav",
            top_k=top_k,
            metric=metric,
            target_concept=target_concept or None,
            method=method,
        )

    # ------------------------------------------------------------- geometry
    @app.post("/geometry/geodesic", tags=["geometry"])
    def geodesic(request: GeodesicRequest) -> dict:
        return service.geodesic(request.audio_path, request.concept_id, request.method, request.num_points)

    @app.post("/geometry/holonomy", tags=["geometry"])
    def holonomy(request: HolonomyRequest) -> dict:
        if len(request.concepts) != 3:
            raise FradError("holonomy requires exactly three concepts")
        return service.holonomy(request.concepts, request.stability_samples)

    return app


def app_factory() -> FastAPI:
    """Uvicorn factory entry point, configured through environment variables."""
    config = load_config(os.environ.get("FRAD_CONFIG") or None)
    state = os.environ.get("FRAD_STATE") or None
    return create_app(config, state=state)
