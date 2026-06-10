"""ML-powered anomaly detection for system/infrastructure metrics.

Trains an unsupervised IsolationForest (with a statistical z-score baseline) on
synthetic operational metrics and serves real-time anomaly scoring over a
FastAPI REST API. Designed to run fully offline with no external services.
"""

__version__ = "0.1.0"
