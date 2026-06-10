# ML Anomaly Detection

> Real-time anomaly detection for system/infrastructure metrics — an unsupervised **IsolationForest**
> with a **z-score** explainability baseline, served over a FastAPI REST API.

Detects abnormal behaviour in operational telemetry (CPU, memory, request latency, error rate) and
explains *which* feature drove each anomaly — the kind of signal that powers proactive incident
detection and reduces time-to-detect for production issues.

[![CI](https://github.com/akinifecode/ml-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/akinifecode/ml-anomaly-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## What this demonstrates

An end-to-end **ML-driven anomaly detection** service for system-health monitoring and proactive
incident management. It showcases:

- An unsupervised **scikit-learn** pipeline (`StandardScaler` → `IsolationForest`) for outlier
  detection in multivariate telemetry.
- A transparent **statistical baseline** (per-feature z-scores) that both sanity-checks the ensemble
  and explains anomalies (*"latency_ms drove this alert"*).
- Proper **offline evaluation** (precision / recall / F1 / ROC-AUC) on labelled synthetic incidents.
- A documented, tested **FastAPI** service with model persistence, a CLI, Docker, and CI.

---

## Architecture

```
                       synthetic metrics (CPU, memory, latency, error_rate)
                                          │
            ┌─────────────────────────────┴─────────────────────────────┐
            ▼                                                            ▼
   StandardScaler → IsolationForest                            ZScoreDetector
   (decision: normal / anomaly)                       (explanation: per-feature z)
            └───────────────────────────┬─────────────────────────────┘
                                        ▼
                       Detection { is_anomaly, anomaly_score,
                                   zscores, contributing_features }
                                        ▼
                          FastAPI  ·  CLI  ·  joblib-persisted model
```

The IsolationForest makes the call; the z-scores explain it. Both are persisted in one joblib
artifact and loaded on startup.

---

## Tech stack

**Python 3.10+** · **scikit-learn** · **NumPy** · **pandas** · **FastAPI** · **Pydantic v2** ·
**joblib** · **pytest** · **Docker** · **GitHub Actions**

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train + evaluate from the CLI (prints test metrics)
python -m app.cli train

# Score a few hand-crafted readings
python -m app.cli demo

# Or run the API (trains a model on startup)
uvicorn app.main:app --reload --port 8000     # http://localhost:8000/docs
```

### Example: detect anomalies

```bash
curl -s localhost:8000/detect -H 'content-type: application/json' -d '{
  "readings": [
    {"cpu": 41, "memory": 57, "latency_ms": 128, "error_rate": 0.01},
    {"cpu": 98, "memory": 60, "latency_ms": 140, "error_rate": 0.01},
    {"cpu": 44, "memory": 59, "latency_ms": 980, "error_rate": 0.02}
  ]
}' | jq
```

```json
{
  "method": "isolation_forest",
  "results": [
    {"is_anomaly": false, "anomaly_score": -0.147, "zscores": {"cpu": -0.1, "memory": 0.2, "latency_ms": -0.1, "error_rate": -0.0}, "contributing_features": []},
    {"is_anomaly": true,  "anomaly_score": 0.050,  "zscores": {"cpu": 5.4, "memory": 0.4, "latency_ms": 0.1, "error_rate": -0.1}, "contributing_features": ["cpu"]},
    {"is_anomaly": true,  "anomaly_score": 0.129,  "zscores": {"cpu": 0.2, "memory": 0.3, "latency_ms": 6.9, "error_rate": 0.1}, "contributing_features": ["latency_ms"]}
  ]
}
```

---

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Liveness + whether a model is loaded |
| `GET`  | `/model/info` | Hyperparameters + feature list |
| `POST` | `/train` | Retrain on synthetic data, persist, return metrics |
| `POST` | `/detect` | Score one or more `{cpu, memory, latency_ms, error_rate}` readings |
| `GET`  | `/evaluate` | Evaluate the current model on a fresh labelled set |

Interactive OpenAPI docs at `/docs`.

---

## How it works

1. **Synthetic telemetry** (`app/data.py`) — deterministic, labelled metrics. Healthy samples come
   from realistic per-feature distributions; anomalies are injected as one of four incident
   archetypes: **CPU spike**, **memory leak**, **latency spike**, **error burst**.
2. **Detection** (`app/detector.py`) — features are standardised, then an `IsolationForest`
   isolates outliers. Continuous anomaly scores come from `-decision_function` (higher = more
   anomalous). A parallel `ZScoreDetector` reports each feature's standard score so alerts are
   explainable.
3. **Service** (`app/service.py`) — trains on a fresh stream and evaluates on a **disjoint** test
   stream (no leakage), persisting the model to joblib.

### Evaluation

On a held-out, labelled test stream (3,000-sample train / 1,000-sample test, seed-fixed), a typical
run scores:

| Metric | Score |
|--------|------:|
| Precision | ~0.86 |
| Recall | ~0.88 |
| F1 | ~0.87 |
| ROC-AUC | ~0.99 |

Reproduce with `python -m app.cli train` (numbers are deterministic for the default seed).

---

## Project structure

```
ml-anomaly-detection/
├── app/
│   ├── config.py        # hyperparameters (env-overridable), feature list
│   ├── data.py          # synthetic labelled metric generator
│   ├── detector.py      # IsolationForest + ZScore detectors, persistence
│   ├── service.py       # train / detect / evaluate orchestration
│   ├── schemas.py       # Pydantic request/response models
│   ├── cli.py           # train / evaluate / demo CLI
│   └── main.py          # FastAPI app
├── tests/               # pytest suite (offline)
├── Dockerfile · docker-compose.yml · Makefile
└── .github/workflows/ci.yml
```

---

## Testing

```bash
pytest        # or: make test
```

CI runs the suite on Python 3.10 / 3.11 / 3.12 plus a `ruff` lint on every push and PR.

---

## Run with Docker

```bash
docker compose up --build        # API on http://localhost:8000
```

---

## Future work

- Ingest a real metrics source (Prometheus / CloudWatch) instead of synthetic data.
- Streaming/online detection with concept-drift handling and per-metric seasonality.
- Alert routing (PagerDuty / Slack) and a feedback loop to tune `contamination`.
- Compare against autoencoder / LOF / one-class SVM detectors.

---

## License

MIT © 2026 Ifeoluwa Jeffrey Akinluyi
