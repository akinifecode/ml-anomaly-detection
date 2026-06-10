def test_health(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["detector_fitted"] is True  # trained on startup


def test_model_info(api_client):
    resp = api_client.get("/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["fitted"] is True
    assert body["features"] == ["cpu", "memory", "latency_ms", "error_rate"]


def test_detect_normal_and_anomalous(api_client):
    resp = api_client.post(
        "/detect",
        json={
            "readings": [
                {"cpu": 40, "memory": 55, "latency_ms": 125, "error_rate": 0.01},
                {"cpu": 99, "memory": 61, "latency_ms": 140, "error_rate": 0.01},
            ]
        },
    )
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert results[0]["is_anomaly"] is False
    assert results[1]["is_anomaly"] is True


def test_train_and_evaluate_endpoints(api_client):
    train = api_client.post("/train")
    assert train.status_code == 200
    assert train.json()["metrics"]["recall"] >= 0.6

    ev = api_client.get("/evaluate")
    assert ev.status_code == 200
    assert 0.0 <= ev.json()["f1"] <= 1.0


def test_detect_validation_rejects_bad_input(api_client):
    resp = api_client.post(
        "/detect",
        json={"readings": [{"cpu": 150, "memory": 55, "latency_ms": 125, "error_rate": 0.01}]},
    )
    assert resp.status_code == 422  # cpu > 100 fails validation
