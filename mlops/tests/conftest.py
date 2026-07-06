"""공통 테스트 fixture."""
from __future__ import annotations

import os
import json
import joblib
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

import sys

MLOPS_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = MLOPS_ROOT.parent
for path in (MLOPS_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@pytest.fixture
def tmp_artifacts(tmp_path):
    """임시 아티팩트 디렉토리 + 더미 모델 번들을 생성합니다."""
    artifacts_dir = tmp_path / "artifacts"
    v1_dir = artifacts_dir / "v1"
    v1_dir.mkdir(parents=True)

    # 더미 Scaler 생성
    inflow_scaler = StandardScaler()
    inflow_scaler.fit(np.random.randn(100, 1))
    outflow_scaler = StandardScaler()
    outflow_scaler.fit(np.random.randn(100, 1))

    joblib.dump(inflow_scaler, v1_dir / "scaler_inflow.pkl")
    joblib.dump(outflow_scaler, v1_dir / "scaler_outflow.pkl")

    # 더미 metadata.json
    metadata = {
        "version": 1,
        "model_variant": "context_last_frame_decoder",
        "parameters": 8003,
        "final_metrics": {
            "train_loss": 2.34,
            "train_mae": 0.228,
            "val_loss": 1.119,
            "val_mae": 0.141,
            "epochs_trained": 50,
        },
    }
    with open(v1_dir / "metadata.json", "w") as f:
        json.dump(metadata, f)

    # production 심링크
    os.symlink("v1", str(artifacts_dir / "production"))

    # 레지스트리
    registry = {
        "versions": {"1": {"model_variant": "context_last_frame_decoder", "stage": "production"}},
        "production_version": 1,
    }
    with open(artifacts_dir / "registry.json", "w") as f:
        json.dump(registry, f)

    return artifacts_dir


@pytest.fixture
def dummy_input_data():
    """추론용 더미 입력 데이터 (12, 66, 66, 2)를 생성합니다."""
    return np.random.randn(12, 66, 66, 2).astype("float32")


@pytest.fixture
def dummy_train_data():
    """학습용 더미 데이터를 생성합니다."""
    X_train = np.random.randn(24, 12, 66, 66, 2).astype("float32")
    y_train = np.random.randn(24, 66, 66, 2).astype("float32")
    X_val = np.random.randn(8, 12, 66, 66, 2).astype("float32")
    y_val = np.random.randn(8, 66, 66, 2).astype("float32")
    return X_train, y_train, X_val, y_val
