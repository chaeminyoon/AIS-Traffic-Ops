from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from ais_traffic.data.timeseries import load_windows_from_pairs


def fit_channel_scalers(x: np.ndarray, y: np.ndarray) -> tuple[StandardScaler, StandardScaler]:
    inflow_scaler = StandardScaler()
    outflow_scaler = StandardScaler()

    inflow_values = np.concatenate([x[..., 0].reshape(-1, 1), y[..., 0].reshape(-1, 1)], axis=0)
    outflow_values = np.concatenate([x[..., 1].reshape(-1, 1), y[..., 1].reshape(-1, 1)], axis=0)
    inflow_scaler.fit(inflow_values)
    outflow_scaler.fit(outflow_values)
    return inflow_scaler, outflow_scaler


def fit_channel_scalers_from_files(
    inflow_files: list[Path],
    outflow_files: list[Path],
    sequence_length: int,
    prediction_step: int,
    max_timesteps_per_file: int | None = None,
) -> tuple[StandardScaler, StandardScaler]:
    inflow_scaler = StandardScaler()
    outflow_scaler = StandardScaler()

    for inflow_file, outflow_file in zip(inflow_files, outflow_files):
        x, y = load_windows_from_pairs(
            [inflow_file],
            [outflow_file],
            sequence_length=sequence_length,
            prediction_step=prediction_step,
            max_timesteps_per_file=max_timesteps_per_file,
        )
        inflow_values = np.concatenate([x[..., 0].reshape(-1, 1), y[..., 0].reshape(-1, 1)], axis=0)
        outflow_values = np.concatenate([x[..., 1].reshape(-1, 1), y[..., 1].reshape(-1, 1)], axis=0)
        inflow_scaler.partial_fit(inflow_values)
        outflow_scaler.partial_fit(outflow_values)
    return inflow_scaler, outflow_scaler


def transform_xy(
    x: np.ndarray,
    y: np.ndarray,
    inflow_scaler: StandardScaler,
    outflow_scaler: StandardScaler,
) -> tuple[np.ndarray, np.ndarray]:
    x_scaled = np.empty_like(x, dtype="float32")
    y_scaled = np.empty_like(y, dtype="float32")

    x_scaled[..., 0] = inflow_scaler.transform(x[..., 0].reshape(-1, 1)).reshape(x[..., 0].shape)
    x_scaled[..., 1] = outflow_scaler.transform(x[..., 1].reshape(-1, 1)).reshape(x[..., 1].shape)
    y_scaled[..., 0] = inflow_scaler.transform(y[..., 0].reshape(-1, 1)).reshape(y[..., 0].shape)
    y_scaled[..., 1] = outflow_scaler.transform(y[..., 1].reshape(-1, 1)).reshape(y[..., 1].shape)
    return x_scaled, y_scaled


def save_scalers(inflow_scaler: StandardScaler, outflow_scaler: StandardScaler, output_dir: str | Path) -> None:
    scaler_dir = Path(output_dir)
    scaler_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(inflow_scaler, scaler_dir / "scaler_inflow.pkl")
    joblib.dump(outflow_scaler, scaler_dir / "scaler_outflow.pkl")


def load_scalers(input_dir: str | Path) -> tuple[StandardScaler, StandardScaler]:
    scaler_dir = Path(input_dir)
    return joblib.load(scaler_dir / "scaler_inflow.pkl"), joblib.load(scaler_dir / "scaler_outflow.pkl")


def inverse_transform_y(
    y: np.ndarray,
    inflow_scaler: StandardScaler,
    outflow_scaler: StandardScaler,
) -> np.ndarray:
    y_inverse = np.empty_like(y, dtype="float32")
    y_inverse[..., 0] = inflow_scaler.inverse_transform(y[..., 0].reshape(-1, 1)).reshape(y[..., 0].shape)
    y_inverse[..., 1] = outflow_scaler.inverse_transform(y[..., 1].reshape(-1, 1)).reshape(y[..., 1].shape)
    return y_inverse
