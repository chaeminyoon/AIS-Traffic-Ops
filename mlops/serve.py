#!/usr/bin/env python3
"""AIS Traffic Model Serving API (MLOps 버전 관리 통합).

주요 변경:
- production 심링크에서 모델 + Scaler 번들 로드
- /admin/reload-model 핫 리로드 엔드포인트 (무중단 모델 교체)
- /health 헬스체크 엔드포인트 (Cloud Run 호환)
- model_version Prometheus Gauge (현재 서빙 모델 버전 추적)
"""
from __future__ import annotations

import json
import os
import time
import joblib
import sqlite3
import sys
import threading
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가하여 src 패키지 임포트 가능하게 함 (Lambda 레이어 로딩용)
project_root = Path(__file__).resolve().parent.parent
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))

import ais_traffic.models.short_term  # noqa: F401  (Keras Lambda deserialization)
import numpy as np
from fastapi import FastAPI, HTTPException
from prometheus_client import Gauge, Info
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(
    title="AIS Traffic Model Serving API",
    description="AIS 해상교통 단기 예측 모델 서빙 API (MLOps 버전 관리 통합)",
    version="2.0.0",
)

# === Database ===

def init_db():
    conn = sqlite3.connect("inference_logs.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            model_version INTEGER,
            mean_inflow REAL,
            mean_outflow REAL,
            pred_inflow REAL,
            pred_outflow REAL,
            latency_ms REAL,
            nonzero_cells INTEGER,
            max_inflow REAL,
            max_outflow REAL
        )
    """)
    # 기존 DB에 누락된 컬럼이 있는 경우 마이그레이션
    cursor.execute("PRAGMA table_info(requests)")
    columns = {row[1] for row in cursor.fetchall()}
    migrations = {
        "model_version": "INTEGER",
        "latency_ms": "REAL",
        "nonzero_cells": "INTEGER",
        "max_inflow": "REAL",
        "max_outflow": "REAL",
    }
    for col, col_type in migrations.items():
        if col not in columns:
            cursor.execute(f"ALTER TABLE requests ADD COLUMN {col} {col_type}")
    conn.commit()
    conn.close()


init_db()

# === Prometheus Metrics ===

MEAN_INFLOW_GAUGE = Gauge("model_mean_inflow", "Mean inflow of the input request data")
MEAN_OUTFLOW_GAUGE = Gauge("model_mean_outflow", "Mean outflow of the input request data")
PRED_INFLOW_GAUGE = Gauge("model_pred_inflow_mean", "Mean of the predicted inflow")
PRED_OUTFLOW_GAUGE = Gauge("model_pred_outflow_mean", "Mean of the predicted outflow")
INFERENCE_LATENCY_GAUGE = Gauge("model_inference_latency_ms", "Last inference latency in milliseconds")
NONZERO_CELLS_GAUGE = Gauge("model_pred_nonzero_cells", "Number of non-zero predicted grid cells")
MODEL_VERSION_GAUGE = Gauge("model_version", "Currently serving model version number")
MODEL_INFO = Info("model", "Currently serving model information")

Instrumentator().instrument(app).expose(app)

# === Model State (Thread-safe) ===

_model_lock = threading.Lock()
MODEL = None
SCALER_INFLOW = None
SCALER_OUTFLOW = None
CURRENT_VERSION = None
CURRENT_METADATA = None


def _get_artifacts_dir() -> Path:
    """artifacts 디렉토리 경로를 반환합니다."""
    return Path(__file__).resolve().parent / "artifacts"


def _resolve_production_dir() -> Path:
    """production 심링크를 따라가서 실제 버전 디렉토리를 반환합니다."""
    artifacts_dir = _get_artifacts_dir()
    production_link = artifacts_dir / "production"

    if production_link.is_symlink() or production_link.is_dir():
        # 심링크가 상대 경로일 수 있으므로 resolve
        return production_link.resolve()

    # 폴백: artifacts/ 루트에서 직접 로드 (레거시 호환)
    return artifacts_dir


def _extract_version(production_dir: Path) -> int | None:
    """버전 디렉토리 이름에서 버전 번호를 추출합니다."""
    try:
        return int(production_dir.name.replace("v", ""))
    except (ValueError, AttributeError):
        return None


def load_model_bundle(production_dir: Path | None = None) -> dict:
    """모델 + Scaler 번들을 로드합니다."""
    global MODEL, SCALER_INFLOW, SCALER_OUTFLOW, CURRENT_VERSION, CURRENT_METADATA

    if production_dir is None:
        production_dir = _resolve_production_dir()

    model_path = production_dir / "model.keras"
    scaler_inflow_path = production_dir / "scaler_inflow.pkl"
    scaler_outflow_path = production_dir / "scaler_outflow.pkl"
    metadata_path = production_dir / "metadata.json"

    # 필수 파일 검증
    if not model_path.exists():
        raise RuntimeError(f"모델 파일을 찾을 수 없습니다: {model_path}")
    if not scaler_inflow_path.exists() or not scaler_outflow_path.exists():
        raise RuntimeError(f"Scaler 파일을 찾을 수 없습니다: {production_dir}")

    import tensorflow as tf

    new_model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)

    new_scaler_inflow = joblib.load(scaler_inflow_path)
    new_scaler_outflow = joblib.load(scaler_outflow_path)

    # 메타데이터 로드
    new_metadata = None
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            new_metadata = json.load(f)

    version = _extract_version(production_dir)

    # Thread-safe 교체
    with _model_lock:
        MODEL = new_model
        SCALER_INFLOW = new_scaler_inflow
        SCALER_OUTFLOW = new_scaler_outflow
        CURRENT_VERSION = version
        CURRENT_METADATA = new_metadata

    # Prometheus 메트릭 업데이트
    if version is not None:
        MODEL_VERSION_GAUGE.set(version)
    MODEL_INFO.info({
        "version": str(version or "unknown"),
        "variant": (new_metadata or {}).get("model_variant", "unknown"),
        "parameters": str((new_metadata or {}).get("parameters", "unknown")),
    })

    return {
        "version": version,
        "variant": (new_metadata or {}).get("model_variant", "unknown"),
        "parameters": (new_metadata or {}).get("parameters", "unknown"),
        "model_path": str(model_path),
    }


# === Startup ===

@app.on_event("startup")
def startup_load():
    try:
        result = load_model_bundle()
        print(f"모델 로드 완료: v{result['version']} ({result['variant']}, {result['parameters']} params)")
    except Exception as e:
        print(f"WARNING: 시작 시 모델 로드 실패: {e}", file=sys.stderr)
        print("서버는 시작되지만, /predict는 모델이 로드될 때까지 503을 반환합니다.")


# === Preprocessing Functions ===

def scale_input(x: np.ndarray, inflow_scaler, outflow_scaler) -> np.ndarray:
    x_scaled = np.empty_like(x, dtype="float32")
    x_scaled[..., 0] = inflow_scaler.transform(x[..., 0].reshape(-1, 1)).reshape(x[..., 0].shape)
    x_scaled[..., 1] = outflow_scaler.transform(x[..., 1].reshape(-1, 1)).reshape(x[..., 1].shape)
    return x_scaled


def inverse_transform_y(y: np.ndarray, inflow_scaler, outflow_scaler) -> np.ndarray:
    y_inverse = np.empty_like(y, dtype="float32")
    y_inverse[..., 0] = inflow_scaler.inverse_transform(y[..., 0].reshape(-1, 1)).reshape(y[..., 0].shape)
    y_inverse[..., 1] = outflow_scaler.inverse_transform(y[..., 1].reshape(-1, 1)).reshape(y[..., 1].shape)
    return y_inverse


def format_and_scale(raw_input: np.ndarray, inflow_scaler, outflow_scaler) -> np.ndarray:
    # payload로부터 (12, 66, 66, 2) 원본 데이터 수신
    if raw_input.ndim == 4:
        x = np.expand_dims(raw_input, axis=0)  # (1, 12, 66, 66, 2)
    elif raw_input.ndim == 5:
        x = raw_input
    else:
        raise ValueError(f"Expected input with 4 or 5 dimensions, got shape {raw_input.shape}")

    # 스케일링 수행
    x_scaled = scale_input(x, inflow_scaler, outflow_scaler)
    return x_scaled


# === API Endpoints ===

@app.get("/health")
def health():
    """헬스체크 엔드포인트 (Cloud Run 호환)."""
    with _model_lock:
        model_loaded = MODEL is not None
        version = CURRENT_VERSION

    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_version": version,
    }


@app.post("/admin/reload-model")
def reload_model():
    """무중단 모델 교체: production 심링크의 최신 모델을 리로드합니다."""
    try:
        old_version = CURRENT_VERSION
        result = load_model_bundle()
        new_version = result["version"]

        return {
            "status": "success",
            "previous_version": old_version,
            "current_version": new_version,
            "variant": result["variant"],
            "parameters": result["parameters"],
            "message": f"모델 교체 완료: v{old_version} → v{new_version}" if old_version != new_version
                       else f"모델 리로드 완료: v{new_version}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"모델 리로드 실패: {str(e)}")


@app.get("/model/info")
def model_info():
    """현재 서빙 중인 모델 정보를 반환합니다."""
    with _model_lock:
        if CURRENT_METADATA is None:
            return {"version": CURRENT_VERSION, "metadata": None}

        return {
            "version": CURRENT_VERSION,
            "variant": CURRENT_METADATA.get("model_variant"),
            "parameters": CURRENT_METADATA.get("parameters"),
            "created_at": CURRENT_METADATA.get("created_at"),
            "final_metrics": CURRENT_METADATA.get("final_metrics"),
        }


@app.get("/admin/inference-logs")
def get_inference_logs(limit: int = 50):
    """최근 추론 로그를 조회합니다."""
    try:
        conn = sqlite3.connect("inference_logs.db")
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM requests ORDER BY id DESC LIMIT ?", (min(limit, 500),)
        )
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()

        # 요약 통계
        if rows:
            latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
            summary = {
                "total_records": len(rows),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
                "max_latency_ms": round(max(latencies), 2) if latencies else None,
                "min_latency_ms": round(min(latencies), 2) if latencies else None,
            }
        else:
            summary = {"total_records": 0}

        return {"summary": summary, "logs": rows}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"로그 조회 실패: {str(e)}")


@app.post("/predict")
def predict(payload: dict):
    """추론 엔드포인트."""
    with _model_lock:
        model = MODEL
        scaler_inflow = SCALER_INFLOW
        scaler_outflow = SCALER_OUTFLOW
        version = CURRENT_VERSION

    if model is None or scaler_inflow is None or scaler_outflow is None:
        raise HTTPException(status_code=503, detail="모델이 로드되지 않았습니다.")

    if "data" not in payload:
        raise HTTPException(status_code=400, detail="'data' 필드가 누락되었습니다.")

    try:
        t_start = time.monotonic()
        raw_input = np.array(payload["data"], dtype="float32")

        # 입력 포맷팅 및 스케일링
        input_scaled = format_and_scale(raw_input, scaler_inflow, scaler_outflow)

        # 추론
        pred_scaled = model.predict(input_scaled)  # (1, 66, 66, 2)

        # 역변환 (원래 스케일로 복원)
        pred = inverse_transform_y(pred_scaled, scaler_inflow, scaler_outflow)

        # 후처리: Sparse Grid용 Thresholding
        final_output = np.where(pred < 0.05, 0.0, pred)

        latency_ms = (time.monotonic() - t_start) * 1000

        # 추론 로깅
        mean_inflow = float(np.mean(raw_input[..., 0]))
        mean_outflow = float(np.mean(raw_input[..., 1]))
        pred_inflow_mean = float(np.mean(final_output[..., 0]))
        pred_outflow_mean = float(np.mean(final_output[..., 1]))
        nonzero_cells = int(np.count_nonzero(final_output))
        max_inflow = float(np.max(final_output[..., 0]))
        max_outflow = float(np.max(final_output[..., 1]))

        # SQLite 기록
        try:
            conn = sqlite3.connect("inference_logs.db")
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO requests "
                "(model_version, mean_inflow, mean_outflow, pred_inflow, pred_outflow, "
                "latency_ms, nonzero_cells, max_inflow, max_outflow) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (version, mean_inflow, mean_outflow, pred_inflow_mean, pred_outflow_mean,
                 latency_ms, nonzero_cells, max_inflow, max_outflow),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass  # 로깅 실패는 추론을 차단하지 않음

        # Prometheus 메트릭 업데이트
        MEAN_INFLOW_GAUGE.set(mean_inflow)
        MEAN_OUTFLOW_GAUGE.set(mean_outflow)
        PRED_INFLOW_GAUGE.set(pred_inflow_mean)
        PRED_OUTFLOW_GAUGE.set(pred_outflow_mean)
        INFERENCE_LATENCY_GAUGE.set(latency_ms)
        NONZERO_CELLS_GAUGE.set(nonzero_cells)

        return {
            "prediction": final_output.tolist(),
            "model_version": version,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"추론 오류: {str(e)}")
