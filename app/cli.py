"""Command-line interface: train and evaluate the detector offline.

Usage::

    python -m app.cli train       # train, persist, print test metrics
    python -m app.cli evaluate     # evaluate the persisted model
    python -m app.cli demo         # score a few hand-crafted readings
"""

from __future__ import annotations

import argparse
import json

from .config import FEATURES, get_settings
from .service import AnomalyService

_DEMO_READINGS = [
    {"cpu": 41, "memory": 57, "latency_ms": 128, "error_rate": 0.01},   # healthy
    {"cpu": 98, "memory": 60, "latency_ms": 140, "error_rate": 0.01},   # CPU spike
    {"cpu": 44, "memory": 59, "latency_ms": 980, "error_rate": 0.02},   # latency spike
    {"cpu": 40, "memory": 55, "latency_ms": 130, "error_rate": 0.33},   # error burst
]


def _print_metrics(title: str, metrics: dict) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    for key, value in metrics.items():
        print(f"  {key:<18} {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ML anomaly detection CLI")
    parser.add_argument("command", choices=["train", "evaluate", "demo"])
    args = parser.parse_args()

    service = AnomalyService(get_settings())

    if args.command == "train":
        metrics = service.train_and_persist()
        _print_metrics("Test metrics", metrics)
    elif args.command == "evaluate":
        _print_metrics("Evaluation metrics", service.evaluate())
    elif args.command == "demo":
        results = service.detect(_DEMO_READINGS)
        print(f"\nScoring {len(_DEMO_READINGS)} readings (features: {', '.join(FEATURES)}):\n")
        for reading, res in zip(_DEMO_READINGS, results, strict=True):
            flag = "ANOMALY" if res.is_anomaly else "normal "
            drivers = ", ".join(res.contributing_features) or "-"
            print(
                f"  [{flag}] score={res.anomaly_score:+.3f} "
                f"drivers={drivers}  {json.dumps(reading)}"
            )


if __name__ == "__main__":
    main()
