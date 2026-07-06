"""FastAPI 서빙 엔드포인트 테스트."""
from __future__ import annotations

import json
import os
import joblib
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest


def test_serve_imports_short_term_module_for_lambda_deserialization():
    import serve

    assert "ais_traffic.models.short_term" in sys.modules


@pytest.fixture
def mock_model():
    """TF 모델 없이 테스트하기 위한 mock 모델."""
    model = MagicMock()
    model.predict.return_value = np.random.randn(1, 66, 66, 2).astype("float32")
    return model


@pytest.fixture
def test_client(tmp_path, mock_model):
    """FastAPI TestClient with mocked model."""
    from sklearn.preprocessing import StandardScaler

    # 더미 아티팩트 설정
    v1_dir = tmp_path / "artifacts" / "v1"
    v1_dir.mkdir(parents=True)

    scaler = StandardScaler()
    scaler.fit(np.random.randn(100, 1))

    joblib.dump(scaler, v1_dir / "scaler_inflow.pkl")
    joblib.dump(scaler, v1_dir / "scaler_outflow.pkl")

    metadata = {"version": 1, "model_variant": "test", "parameters": 100}
    with open(v1_dir / "metadata.json", "w") as f:
        json.dump(metadata, f)

    os.symlink("v1", str(tmp_path / "artifacts" / "production"))

    # serve 모듈을 동적으로 로드하면서 아티팩트 경로를 패치
    import serve
    serve.MODEL = mock_model
    serve.SCALER_INFLOW = scaler
    serve.SCALER_OUTFLOW = scaler
    serve.CURRENT_VERSION = 1
    serve.CURRENT_METADATA = metadata

    from fastapi.testclient import TestClient
    client = TestClient(serve.app)
    return client


class TestHealthEndpoint:
    def test_health_returns_200(self, test_client):
        resp = test_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["model_version"] == 1


class TestPredictEndpoint:
    def test_predict_returns_200(self, test_client):
        payload = {"data": np.random.randn(12, 66, 66, 2).tolist()}
        resp = test_client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction" in data
        assert "model_version" in data

    def test_predict_missing_data_returns_400(self, test_client):
        resp = test_client.post("/predict", json={"wrong_key": []})
        assert resp.status_code == 400

    def test_predict_no_model_returns_503(self, test_client):
        import serve
        original = serve.MODEL
        serve.MODEL = None
        try:
            resp = test_client.post("/predict", json={"data": []})
            assert resp.status_code == 503
        finally:
            serve.MODEL = original


class TestModelInfoEndpoint:
    def test_model_info_returns_metadata(self, test_client):
        resp = test_client.get("/model/info")
        assert resp.status_code == 200
        data = resp.json()
        assert data["version"] == 1
        assert data["variant"] == "test"
