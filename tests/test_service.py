from app.service import AnomalyService, train


def test_train_produces_strong_metrics(settings):
    _, metrics = train(settings)
    # Injected anomalies are well-separated; IsolationForest should recover most.
    assert metrics["recall"] >= 0.7
    assert metrics["precision"] >= 0.6
    assert metrics["roc_auc"] >= 0.9


def test_service_detects_obvious_anomaly_and_normal(settings):
    svc = AnomalyService(settings)
    results = svc.detect(
        [
            {"cpu": 41, "memory": 56, "latency_ms": 128, "error_rate": 0.01},   # normal
            {"cpu": 99, "memory": 60, "latency_ms": 135, "error_rate": 0.01},   # cpu spike
            {"cpu": 43, "memory": 58, "latency_ms": 990, "error_rate": 0.02},   # latency spike
        ]
    )
    assert results[0].is_anomaly is False
    assert results[1].is_anomaly is True
    assert results[2].is_anomaly is True
    # The latency spike should be the dominant z-score driver.
    assert "latency_ms" in results[2].contributing_features


def test_persistence_and_reload(settings):
    svc = AnomalyService(settings)
    svc.train_and_persist()
    assert settings.model_path.exists()

    reloaded = AnomalyService(settings)
    reloaded.ensure_model()  # loads from disk, does not retrain
    assert reloaded.detector is not None


def test_evaluate_returns_metrics(settings):
    svc = AnomalyService(settings)
    metrics = svc.evaluate()
    assert 0.0 <= metrics["recall"] <= 1.0
    assert metrics["support_total"] > 0
