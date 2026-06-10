"""Synthetic system-metrics generator with injected anomalies.

Produces deterministic, labelled operational telemetry — CPU %, memory %,
request latency (ms), and error rate — so the detectors can be trained and
evaluated without a live metrics pipeline. Normal samples are drawn from
realistic per-feature distributions; anomalies are injected as one of four
incident archetypes (CPU spike, memory leak, latency spike, error burst).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FEATURES

ANOMALY_TYPES = ("cpu_spike", "memory_leak", "latency_spike", "error_burst")


@dataclass
class Dataset:
    """A labelled metrics dataset."""

    frame: pd.DataFrame  # columns: FEATURES + "label" (+ "anomaly_type")

    @property
    def X(self) -> np.ndarray:
        return self.frame[list(FEATURES)].to_numpy(dtype=np.float64)

    @property
    def y(self) -> np.ndarray:
        return self.frame["label"].to_numpy(dtype=int)


def _normal_block(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Baseline 'healthy' operating metrics."""
    return {
        "cpu": np.clip(rng.normal(40, 10, n), 0, 100),
        "memory": np.clip(rng.normal(55, 12, n), 0, 100),
        "latency_ms": np.clip(rng.normal(130, 30, n), 5, None),
        "error_rate": np.clip(rng.normal(0.01, 0.005, n), 0, 1),
    }


def generate(n_samples: int = 3000, anomaly_fraction: float = 0.10, seed: int = 42) -> Dataset:
    """Generate a labelled metrics dataset.

    Args:
        n_samples: Total number of rows.
        anomaly_fraction: Fraction of rows that are anomalies.
        seed: RNG seed for full reproducibility.

    Returns:
        A :class:`Dataset` with feature columns, a binary ``label`` (1 =
        anomaly), and an ``anomaly_type`` column ("normal" for healthy rows).
    """
    if not 0 <= anomaly_fraction < 1:
        raise ValueError("anomaly_fraction must be in [0, 1)")
    rng = np.random.default_rng(seed)

    n_anomaly = int(round(n_samples * anomaly_fraction))
    n_normal = n_samples - n_anomaly

    cols = _normal_block(rng, n_normal)
    labels = np.zeros(n_normal, dtype=int)
    types = np.array(["normal"] * n_normal, dtype=object)

    if n_anomaly:
        anom = _normal_block(rng, n_anomaly)  # start from a healthy baseline
        kinds = rng.integers(0, len(ANOMALY_TYPES), n_anomaly)
        anom["cpu"][kinds == 0] = np.clip(rng.normal(96, 3, (kinds == 0).sum()), 0, 100)
        anom["memory"][kinds == 1] = np.clip(rng.normal(94, 3, (kinds == 1).sum()), 0, 100)
        anom["latency_ms"][kinds == 2] = np.clip(rng.normal(950, 150, (kinds == 2).sum()), 5, None)
        anom["error_rate"][kinds == 3] = np.clip(rng.normal(0.30, 0.06, (kinds == 3).sum()), 0, 1)

        for key in FEATURES:
            cols[key] = np.concatenate([cols[key], anom[key]])
        labels = np.concatenate([labels, np.ones(n_anomaly, dtype=int)])
        types = np.concatenate([types, np.array([ANOMALY_TYPES[k] for k in kinds], dtype=object)])

    frame = pd.DataFrame(cols)
    frame["label"] = labels
    frame["anomaly_type"] = types

    # Shuffle so anomalies are interleaved with normal traffic.
    order = rng.permutation(len(frame))
    frame = frame.iloc[order].reset_index(drop=True)
    return Dataset(frame=frame)
