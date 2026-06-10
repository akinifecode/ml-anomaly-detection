"""Runtime configuration, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# The metric features the model is trained on, in a fixed, canonical order.
FEATURES: tuple[str, ...] = ("cpu", "memory", "latency_ms", "error_rate")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Model + data hyperparameters."""

    # IsolationForest
    contamination: float = field(default_factory=lambda: _env_float("CONTAMINATION", 0.10))
    n_estimators: int = field(default_factory=lambda: _env_int("N_ESTIMATORS", 200))
    random_state: int = field(default_factory=lambda: _env_int("RANDOM_STATE", 42))

    # Z-score baseline
    z_threshold: float = field(default_factory=lambda: _env_float("Z_THRESHOLD", 3.5))

    # Synthetic training data
    train_samples: int = field(default_factory=lambda: _env_int("TRAIN_SAMPLES", 3000))
    anomaly_fraction: float = field(default_factory=lambda: _env_float("ANOMALY_FRACTION", 0.10))

    # Persistence
    data_dir: str = field(default_factory=lambda: os.environ.get("DATA_DIR", ".data"))

    @property
    def model_path(self) -> Path:
        return Path(self.data_dir) / "model.joblib"


@lru_cache
def get_settings() -> Settings:
    return Settings()
