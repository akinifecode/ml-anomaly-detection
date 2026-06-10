"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MetricReading(BaseModel):
    """A single point-in-time system telemetry reading."""

    cpu: float = Field(..., ge=0, le=100, description="CPU utilisation (%).", examples=[42.0])
    memory: float = Field(..., ge=0, le=100, description="Memory utilisation (%).", examples=[58.0])
    latency_ms: float = Field(..., ge=0, description="Request latency (ms).", examples=[135.0])
    error_rate: float = Field(..., ge=0, le=1, description="Error rate (0-1).", examples=[0.01])


class DetectRequest(BaseModel):
    readings: list[MetricReading] = Field(..., min_length=1)


class DetectionResult(BaseModel):
    is_anomaly: bool
    anomaly_score: float
    zscores: dict[str, float]
    contributing_features: list[str]


class DetectResponse(BaseModel):
    method: str = "isolation_forest"
    results: list[DetectionResult]


class Metrics(BaseModel):
    precision: float
    recall: float
    f1: float
    roc_auc: float
    support_anomalies: int
    support_total: int


class TrainResponse(BaseModel):
    status: str
    train_samples: int
    metrics: Metrics


class ModelInfo(BaseModel):
    fitted: bool
    features: list[str]
    contamination: float
    n_estimators: int
    z_threshold: float


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    detector_fitted: bool
