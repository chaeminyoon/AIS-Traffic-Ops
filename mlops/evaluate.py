#!/usr/bin/env python3
"""AIS Traffic Model Evaluation Script.

지정된 버전의 모델을 로드하여 전처리된 검증 데이터셋에 대해 모델 성능(Original/Scaled space 모두)을 측정하고 요약합니다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np

# 프로젝트 루트를 sys.path에 추가하여 src 패키지 임포트 가능하게 함 (Lambda 레이어 로딩용)
project_root = Path(__file__).resolve().parent.parent
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the short-term AIS traffic model.")
    parser.add_argument(
        "--version",
        type=str,
        default="production",
        help="평가할 모델 버전 (기본: production, 혹은 1, 2 등의 버전 번호)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed/train_val_data.npz",
        help="평가에 사용할 전처리 데이터 파일 경로",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mlops_root = Path(__file__).resolve().parent

    # 1. 평가 대상 모델 디렉토리 결정
    artifacts_dir = mlops_root / "artifacts"
    if args.version == "production":
        model_dir = artifacts_dir / "production"
    else:
        # v1, v2 형태로 입력된 경우 대처
        v_name = args.version if args.version.startswith("v") else f"v{args.version}"
        model_dir = artifacts_dir / v_name

    if not model_dir.exists():
        print(f"ERROR: 모델 디렉토리를 찾을 수 없습니다: {model_dir}", file=sys.stderr)
        sys.exit(1)

    # 심링크인 경우 실제 타겟 위치를 나타내도록 resolve
    resolved_dir = model_dir.resolve()
    print(f"평가 대상 모델 경로: {resolved_dir}")

    # 2. 모델, 스케일러 및 메타데이터 경로 설정
    model_path = resolved_dir / "model.keras"
    scaler_inflow_path = resolved_dir / "scaler_inflow.pkl"
    scaler_outflow_path = resolved_dir / "scaler_outflow.pkl"
    metadata_path = resolved_dir / "metadata.json"

    # 존재 여부 검증
    if not model_path.exists():
        print(f"ERROR: 모델 파일이 존재하지 않습니다: {model_path}", file=sys.stderr)
        sys.exit(1)
    if not scaler_inflow_path.exists() or not scaler_outflow_path.exists():
        print(f"ERROR: 스케일러 파일이 존재하지 않습니다: {resolved_dir}", file=sys.stderr)
        sys.exit(1)

    # 3. TensorFlow 임포트 및 모델 로드
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        print("TensorFlow is required for model evaluation.", file=sys.stderr)
        raise SystemExit(2) from exc

    print("모델 및 스케일러 로딩 중...")
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
    scaler_inflow = joblib.load(scaler_inflow_path)
    scaler_outflow = joblib.load(scaler_outflow_path)

    metadata = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    # 4. 데이터셋 로드
    npz_path = mlops_root / args.data
    if not npz_path.exists():
        print(f"ERROR: 평가 데이터를 찾을 수 없습니다: {npz_path}", file=sys.stderr)
        sys.exit(1)

    data = np.load(npz_path)
    X_val, y_val = data["X_val"], data["y_val"]
    print(f"평가 데이터 로드 완료: X_val {X_val.shape}, y_val {y_val.shape}")

    # 5. 추론 실행
    print("모델 추론 실행 중...")
    preds_scaled = model.predict(X_val, batch_size=8, verbose=1)

    # 6. 스케일 역변환 (Original Space 복원)
    # y_val, preds_scaled shape: (N, H, W, 2)
    y_val_inflow = y_val[..., 0]
    y_val_outflow = y_val[..., 1]
    pred_inflow = preds_scaled[..., 0]
    pred_outflow = preds_scaled[..., 1]

    # Inverse Scaling
    y_val_inflow_orig = scaler_inflow.inverse_transform(y_val_inflow.reshape(-1, 1)).reshape(y_val_inflow.shape)
    y_val_outflow_orig = scaler_outflow.inverse_transform(y_val_outflow.reshape(-1, 1)).reshape(y_val_outflow.shape)
    pred_inflow_orig = scaler_inflow.inverse_transform(pred_inflow.reshape(-1, 1)).reshape(pred_inflow.shape)
    pred_outflow_orig = scaler_outflow.inverse_transform(pred_outflow.reshape(-1, 1)).reshape(pred_outflow.shape)

    # 임계값 처리 (serve.py와 동일하게 0.05 미만은 0으로 클리핑하여 노이즈 제거)
    pred_inflow_orig = np.where(pred_inflow_orig < 0.05, 0.0, pred_inflow_orig)
    pred_outflow_orig = np.where(pred_outflow_orig < 0.05, 0.0, pred_outflow_orig)

    # 7. 메트릭 연산
    # 전처리 스케일(Scaled) 공간의 성능
    mae_scaled = np.mean(np.abs(y_val - preds_scaled))
    mse_scaled = np.mean((y_val - preds_scaled) ** 2)

    # 원본 스케일(Original) 공간의 성능
    mae_inflow = np.mean(np.abs(y_val_inflow_orig - pred_inflow_orig))
    mae_outflow = np.mean(np.abs(y_val_outflow_orig - pred_outflow_orig))
    mse_inflow = np.mean((y_val_inflow_orig - pred_inflow_orig) ** 2)
    mse_outflow = np.mean((y_val_outflow_orig - pred_outflow_orig) ** 2)

    # 8. 리포트 출력
    version_label = metadata.get("version", args.version)
    print("\n==========================================")
    print(f"📊 모델 평가 보고서 ({metadata.get('model_variant', 'unknown')}, Version: {version_label})")
    print("==========================================")
    print(f"학습 생성일자: {metadata.get('created_at', 'unknown')}")
    print(f"학습 이력 메트릭 (Metadata 기준):")
    if "final_metrics" in metadata:
        fm = metadata["final_metrics"]
        print(f"  - Train Loss: {fm.get('train_loss', 0.0):.6f}")
        print(f"  - Val Loss  : {fm.get('val_loss', 0.0):.6f}")
        print(f"  - Val MAE   : {fm.get('val_mae', 0.0):.6f}")
    print("------------------------------------------")
    print(f"검증용 데이터 평가 성능 (Scaled Space):")
    print(f"  - Evaluation MSE: {mse_scaled:.6f}")
    print(f"  - Evaluation MAE: {mae_scaled:.6f}")
    print("------------------------------------------")
    print(f"검증용 데이터 평가 성능 (Original Space):")
    print(f"  - Inflow  MAE: {mae_inflow:.4f} (MSE: {mse_inflow:.4f})")
    print(f"  - Outflow MAE: {mae_outflow:.4f} (MSE: {mse_outflow:.4f})")
    print("==========================================\n")


if __name__ == "__main__":
    main()
