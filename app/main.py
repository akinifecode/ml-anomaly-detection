"""FastAPI service exposing the anomaly detector.

Endpoints
---------
* ``GET  /health``     — liveness + whether a model is loaded.
* ``GET  /model/info`` — model hyperparameters and feature list.
* ``POST /train``      — (re)train on synthetic data and persist; returns metrics.
* ``POST /detect``     — score one or more metric readings.
* ``GET  /evaluate``   — evaluate the current model on a fresh labelled set.

A model is trained automatically on first use, so the API is ready immediately.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import __version__
from .config import get_settings
from .schemas import (
    DetectRequest,
    DetectResponse,
    HealthResponse,
    Metrics,
    ModelInfo,
    TrainResponse,
)
from .service import AnomalyService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = AnomalyService(get_settings())
    service.ensure_model()  # train or load on startup
    app.state.service = service
    yield


app = FastAPI(
    title="ML Anomaly Detection",
    version=__version__,
    description=(
        "Unsupervised anomaly detection for system metrics (CPU, memory, latency, "
        "error rate) using IsolationForest with a z-score explainability baseline."
    ),
    lifespan=lifespan,
)


def _service() -> AnomalyService:
    return app.state.service


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Liveness probe."""
    svc = _service()
    return HealthResponse(version=__version__, detector_fitted=svc.detector is not None)


@app.get("/model/info", response_model=ModelInfo, tags=["system"])
def model_info() -> ModelInfo:
    """Model hyperparameters and the features it scores."""
    return ModelInfo(**_service().info())


@app.post("/train", response_model=TrainResponse, tags=["model"])
def train() -> TrainResponse:
    """Retrain the detector on freshly generated data and persist it."""
    svc = _service()
    metrics = svc.train_and_persist()
    return TrainResponse(
        status="trained", train_samples=svc.settings.train_samples, metrics=Metrics(**metrics)
    )


@app.post("/detect", response_model=DetectResponse, tags=["detect"])
def detect(req: DetectRequest) -> DetectResponse:
    """Score one or more readings as normal or anomalous."""
    readings = [r.model_dump() for r in req.readings]
    results = _service().detect(readings)
    return DetectResponse(results=[r.__dict__ for r in results])


@app.get("/evaluate", response_model=Metrics, tags=["model"])
def evaluate() -> Metrics:
    """Evaluate the current model on a fresh labelled test stream."""
    return Metrics(**_service().evaluate())
