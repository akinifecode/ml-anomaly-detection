"""Anomaly detection models.

Two complementary detectors:

* :class:`IsolationForestDetector` — an unsupervised ensemble (scikit-learn
  ``IsolationForest`` behind a ``StandardScaler``) that isolates outliers in the
  joint feature space. This is the primary detector.
* :class:`ZScoreDetector` — a transparent statistical baseline that flags any
  reading whose per-feature z-score exceeds a threshold. It is cheap, explains
  *which* feature drove the anomaly, and provides a sanity check on the ensemble.

:class:`AnomalyDetector` composes both: the IsolationForest makes the call, while
the z-scores explain it. The model persists to a single joblib artifact.
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FEATURES


class ZScoreDetector:
    """Per-feature standard-score outlier detector."""

    def __init__(self, threshold: float = 3.5) -> None:
        self.threshold = threshold
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ZScoreDetector":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0  # avoid divide-by-zero on constant features
        return self

    def zscores(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ZScoreDetector is not fitted")
        return (X - self.mean_) / self.std_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return 1 for anomaly, 0 for normal."""
        max_abs_z = np.abs(self.zscores(X)).max(axis=1)
        return (max_abs_z > self.threshold).astype(int)


@dataclass
class Detection:
    """A single scored reading."""

    is_anomaly: bool
    anomaly_score: float  # higher = more anomalous
    zscores: dict[str, float]
    contributing_features: list[str]


class AnomalyDetector:
    """IsolationForest decision + z-score explanation."""

    def __init__(self, contamination: float = 0.10, n_estimators: int = 200,
                 random_state: int = 42, z_threshold: float = 3.5) -> None:
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.z_threshold = z_threshold
        self._pipeline: Pipeline | None = None
        self._zscore = ZScoreDetector(z_threshold)

    @property
    def is_fitted(self) -> bool:
        return self._pipeline is not None

    def fit(self, X: np.ndarray) -> "AnomalyDetector":
        self._pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "forest",
                    IsolationForest(
                        n_estimators=self.n_estimators,
                        contamination=self.contamination,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self._pipeline.fit(X)
        self._zscore.fit(X)
        return self

    def _check(self) -> Pipeline:
        if self._pipeline is None:
            raise RuntimeError("AnomalyDetector is not fitted")
        return self._pipeline

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Continuous anomaly scores (higher = more anomalous)."""
        pipeline = self._check()
        # decision_function: positive = inlier; negate so higher = more anomalous.
        return -pipeline.decision_function(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return 1 for anomaly, 0 for normal."""
        pipeline = self._check()
        return (pipeline.predict(X) == -1).astype(int)

    def detect(self, X: np.ndarray) -> list[Detection]:
        """Score each row, returning the decision plus a z-score explanation."""
        self._check()
        labels = self.predict(X)
        scores = self.anomaly_scores(X)
        zmatrix = self._zscore.zscores(X)
        results: list[Detection] = []
        for i in range(len(X)):
            z = {f: round(float(zmatrix[i, j]), 3) for j, f in enumerate(FEATURES)}
            contributing = [f for f, v in z.items() if abs(v) > self.z_threshold]
            results.append(
                Detection(
                    is_anomaly=bool(labels[i]),
                    anomaly_score=round(float(scores[i]), 4),
                    zscores=z,
                    contributing_features=contributing,
                )
            )
        return results

    # --- persistence ---------------------------------------------------------
    def save(self, path) -> None:
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self._check(),
                "zscore_mean": self._zscore.mean_,
                "zscore_std": self._zscore.std_,
                "params": {
                    "contamination": self.contamination,
                    "n_estimators": self.n_estimators,
                    "random_state": self.random_state,
                    "z_threshold": self.z_threshold,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path) -> "AnomalyDetector":
        blob = joblib.load(path)
        det = cls(**blob["params"])
        det._pipeline = blob["pipeline"]
        det._zscore.mean_ = blob["zscore_mean"]
        det._zscore.std_ = blob["zscore_std"]
        return det
