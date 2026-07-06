#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import joblib
from pathlib import Path
import numpy as np
import yaml
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess short-term AIS traffic data.")
    parser.add_argument("--config", default="config/short_term_medium_baseline.yaml")
    parser.add_argument("--use-sample", action="store_true", help="Read from data.sample_dir instead of data.input_dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    # 1. YAML 로드
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    data_root = Path(data_cfg["data_root"])
    source_key = "sample_dir" if args.use_sample else "input_dir"
    input_dir = data_root / data_cfg[source_key]
    
    # 2. .npy 파일 매칭
    inflow_files = sorted(input_dir.glob("inflow_3d_*.npy"))
    outflow_files = sorted(input_dir.glob("outflow_3d_*.npy"))
    
    inflow_dates = {p.stem.replace("inflow_3d_", ""): p for p in inflow_files}
    outflow_dates = {p.stem.replace("outflow_3d_", ""): p for p in outflow_files}
    common_dates = sorted(set(inflow_dates) & set(outflow_dates))
    
    configured_limit = data_cfg.get("file_limit")
    if configured_limit is not None:
        common_dates = common_dates[:int(configured_limit)]
        
    inflow_matched = [inflow_dates[d] for d in common_dates]
    outflow_matched = [outflow_dates[d] for d in common_dates]

    # 3. Train / Val 파일 단위 분리
    val_split = float(train_cfg["validation_split"])
    val_count = max(1, int(len(common_dates) * val_split))
    train_count = len(common_dates) - val_count
    
    train_inflow = inflow_matched[:train_count]
    train_outflow = outflow_matched[:train_count]
    val_inflow = inflow_matched[train_count:]
    val_outflow = outflow_matched[train_count:]

    sequence_length = int(model_cfg["sequence_length"])
    prediction_step = int(model_cfg["prediction_step"])
    max_timesteps = data_cfg.get("max_timesteps_per_file")

    # 4. Train 데이터로만 Scaler 학습 및 저장 (partial_fit 사용)
    inflow_scaler = StandardScaler()
    outflow_scaler = StandardScaler()

    for inf_path, out_path in zip(train_inflow, train_outflow):
        inf = np.load(inf_path)
        out = np.load(out_path)
        if max_timesteps is not None:
            inf = inf[:max_timesteps]
            out = out[:max_timesteps]
        inflow_scaler.partial_fit(inf.reshape(-1, 1))
        outflow_scaler.partial_fit(out.reshape(-1, 1))
    
    # Scaler 저장
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(inflow_scaler, "artifacts/scaler_inflow.pkl")
    joblib.dump(outflow_scaler, "artifacts/scaler_outflow.pkl")
    print("Scalers fitted and saved successfully.")

    # 5. Sliding Window 생성 + Scaling 통합 수행 함수 (ConvLSTM용 5D 유지)
    def create_preprocessed_dataset(inflow_paths: list[Path], outflow_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        x_list, y_list = [], []
        for inf_path, out_path in zip(inflow_paths, outflow_paths):
            inf = np.load(inf_path)
            out = np.load(out_path)
            if max_timesteps is not None:
                inf = inf[:max_timesteps]
                out = out[:max_timesteps]
            
            # Scaler 변환 적용
            inf_scaled = inflow_scaler.transform(inf.reshape(-1, 1)).reshape(inf.shape)
            out_scaled = outflow_scaler.transform(out.reshape(-1, 1)).reshape(out.shape)
            
            # (Time, Height, Width, 2) 형태로 Stack
            data = np.stack([inf_scaled, out_scaled], axis=-1).astype("float32")
            
            # 윈도우 슬라이싱
            sample_count = len(data) - sequence_length - prediction_step + 1
            if sample_count <= 0:
                continue
            for i in range(sample_count):
                x_list.append(data[i : i + sequence_length])
                y_list.append(data[i + sequence_length + prediction_step - 1])
                
        X = np.array(x_list, dtype="float32")
        y = np.array(y_list, dtype="float32")
        return X, y

    # ConvLSTM 모델용 5D 형태 그대로 저장: (Batch, Time, Height, Width, Channels)
    X_train, y_train = create_preprocessed_dataset(train_inflow, train_outflow)
    X_val, y_val = create_preprocessed_dataset(val_inflow, val_outflow)

    # 7. 전처리가 끝난 numpy 배열을 .npz로 가볍게 저장
    os.makedirs("data/processed", exist_ok=True)
    np.savez(
        "data/processed/train_val_data.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print("전처리 완료 및 data.npz 저장 성공!")


if __name__ == "__main__":
    main()