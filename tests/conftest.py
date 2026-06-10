"""Shared fixtures. Tests use an isolated temp data dir and small sample sizes."""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRAIN_SAMPLES", "1500")
    import app.config as config

    config.get_settings.cache_clear()
    return config.get_settings()


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "api-data"))
    monkeypatch.setenv("TRAIN_SAMPLES", "1500")
    import app.config as config

    config.get_settings.cache_clear()

    from fastapi.testclient import TestClient

    main = importlib.import_module("app.main")
    with TestClient(main.app) as client:
        yield client
