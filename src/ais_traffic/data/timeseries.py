from __future__ import annotations

import numpy as np


def stack_channels(inflow: np.ndarray, outflow: np.ndarray) -> np.ndarray:
    if inflow.shape != outflow.shape:
        raise ValueError(f"Inflow/outflow shape mismatch: {inflow.shape} != {outflow.shape}")
    return np.stack([inflow, outflow], axis=-1).astype("float32")


def make_windows(data: np.ndarray, sequence_length: int, prediction_step: int) -> tuple[np.ndarray, np.ndarray]:
    if data.ndim != 4:
        raise ValueError(f"Expected data shape (time, height, width, channels), got {data.shape}")
    if sequence_length < 1:
        raise ValueError("sequence_length must be >= 1")
    if prediction_step < 1:
        raise ValueError("prediction_step must be >= 1")

    sample_count = len(data) - sequence_length - prediction_step + 1
    if sample_count <= 0:
        raise ValueError(
            "Not enough timesteps for windows: "
            f"timesteps={len(data)}, sequence_length={sequence_length}, prediction_step={prediction_step}"
        )

    x = np.empty((sample_count, sequence_length, *data.shape[1:]), dtype="float32")
    y = np.empty((sample_count, *data.shape[1:]), dtype="float32")
    for i in range(sample_count):
        x[i] = data[i : i + sequence_length]
        y[i] = data[i + sequence_length + prediction_step - 1]
    return x, y


def load_windows_from_pairs(
    inflow_files: list,
    outflow_files: list,
    sequence_length: int,
    prediction_step: int,
    max_timesteps_per_file: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    x_parts = []
    y_parts = []
    for inflow_file, outflow_file in zip(inflow_files, outflow_files):
        inflow = np.load(inflow_file)
        outflow = np.load(outflow_file)
        if max_timesteps_per_file is not None:
            inflow = inflow[:max_timesteps_per_file]
            outflow = outflow[:max_timesteps_per_file]
        data = stack_channels(inflow, outflow)
        x, y = make_windows(data, sequence_length, prediction_step)
        x_parts.append(x)
        y_parts.append(y)
    return np.concatenate(x_parts, axis=0), np.concatenate(y_parts, axis=0)


def split_train_val(
    x: np.ndarray,
    y: np.ndarray,
    validation_split: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    val_count = max(1, int(len(x) * validation_split))
    train_count = len(x) - val_count
    if train_count <= 0:
        raise ValueError(f"Not enough samples for validation_split={validation_split}: samples={len(x)}")
    return x[:train_count], y[:train_count], x[train_count:], y[train_count:]
