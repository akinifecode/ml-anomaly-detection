"""Orchestration: train, evaluate, persist, and serve the anomaly detector."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from . import data
from .config import FEATURES, Settings
from .detector import AnomalyDetector, Detection

logger = logging.getLogger(__name__)


def _evaluate(detector: AnomalyDetector, X: np.ndarray, y: np.ndarray) -> dict:
    """Score a held-out, labelled set."""
    preds = detector.predict(X)
    scores = detector.anomaly_scores(X)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, preds, average="binary", zero_division=0
    )
    try:
        roc_auc = float(roc_auc_score(y, scores))
    except ValueError:  # only one class present
        roc_auc = float("nan")
    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(roc_auc, 4),
        "support_anomalies": int(y.sum()),
        "support_total": int(len(y)),
    }


def train(settings: Settings) -> tuple[AnomalyDetector, dict]:
    """Train on a fresh synthetic set and evaluate on a disjoint test set."""
    train_ds = data.generate(
        settings.train_samples, settings.anomaly_fraction, seed=settings.random_state
    )
    test_ds = data.generate(
        max(settings.train_samples // 3, 600),
        settings.anomaly_fraction,
        seed=settings.random_state + 1,  # disjoint stream
    )

    detector = AnomalyDetector(
        contamination=settings.contamination,
        n_estimators=settings.n_estimators,
        random_state=settings.random_state,
        z_threshold=settings.z_threshold,
    )
    detector.fit(train_ds.X)
    metrics = _evaluate(detector, test_ds.X, test_ds.y)
    logger.info("Trained detector — test metrics: %s", metrics)
    return detector, metrics


class AnomalyService:
    """Holds a fitted detector and answers detection/evaluation requests."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.detector: AnomalyDetector | None = None
        self.last_metrics: dict | None = None

    def ensure_model(self) -> None:
        """Load a persisted model, else train one and persist it."""
        if self.detector is not None:
            return
        if self.settings.model_path.exists():
            try:
                self.detector = AnomalyDetector.load(self.settings.model_path)
                logger.info("Loaded model from %s", self.settings.model_path)
                return
            except Exception as exc:  # pragma: no cover - corrupt artifact edge case
                logger.warning("Could not load model (%s); retraining.", exc)
        self.train_and_persist()

    def train_and_persist(self) -> dict:
        detector, metrics = train(self.settings)
        detector.save(self.settings.model_path)
        self.detector = detector
        self.last_metrics = metrics
        return metrics

    def detect(self, readings: list[dict]) -> list[Detection]:
        self.ensure_model()
        assert self.detector is not None
        X = np.array([[r[f] for f in FEATURES] for r in readings], dtype=np.float64)
        return self.detector.detect(X)

    def evaluate(self) -> dict:
        """Evaluate the current model on a fresh labelled test stream."""
        self.ensure_model()
        assert self.detector is not None
        test_ds = data.generate(
            900, self.settings.anomaly_fraction, seed=self.settings.random_state + 7
        )
        metrics = _evaluate(self.detector, test_ds.X, test_ds.y)
        self.last_metrics = metrics
        return metrics

    def info(self) -> dict:
        return {
            "fitted": self.detector is not None and self.detector.is_fitted,
            "features": list(FEATURES),
            "contamination": self.settings.contamination,
            "n_estimators": self.settings.n_estimators,
            "z_threshold": self.settings.z_threshold,
        }
