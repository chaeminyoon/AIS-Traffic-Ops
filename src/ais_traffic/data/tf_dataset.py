from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from ais_traffic.data.scalers import transform_xy
from ais_traffic.data.timeseries import load_windows_from_pairs


def count_windows_per_file(timesteps: int, sequence_length: int, prediction_step: int) -> int:
    return max(0, timesteps - sequence_length - prediction_step + 1)


def count_windows(
    inflow_files: list[Path],
    sequence_length: int,
    prediction_step: int,
    max_timesteps_per_file: int | None = None,
) -> int:
    total = 0
    for file_path in inflow_files:
        data = np.load(file_path, mmap_mode="r")
        timesteps = len(data)
        if max_timesteps_per_file is not None:
            timesteps = min(timesteps, max_timesteps_per_file)
        total += count_windows_per_file(timesteps, sequence_length, prediction_step)
    return total


def batch_generator(
    inflow_files: list[Path],
    outflow_files: list[Path],
    sequence_length: int,
    prediction_step: int,
    batch_size: int,
    inflow_scaler,
    outflow_scaler,
    max_timesteps_per_file: int | None = None,
    shuffle_files: bool = False,
    seed: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(inflow_files))
    if shuffle_files:
        rng.shuffle(indices)

    for idx in indices:
        x, y = load_windows_from_pairs(
            [inflow_files[idx]],
            [outflow_files[idx]],
            sequence_length=sequence_length,
            prediction_step=prediction_step,
            max_timesteps_per_file=max_timesteps_per_file,
        )
        x, y = transform_xy(x, y, inflow_scaler, outflow_scaler)
        for start in range(0, len(x), batch_size):
            yield x[start : start + batch_size], y[start : start + batch_size]


def make_tf_dataset(
    inflow_files: list[Path],
    outflow_files: list[Path],
    sequence_length: int,
    prediction_step: int,
    batch_size: int,
    grid_height: int,
    grid_width: int,
    channels: int,
    inflow_scaler,
    outflow_scaler,
    max_timesteps_per_file: int | None = None,
    shuffle_files: bool = False,
    seed: int | None = None,
    repeat: bool = False,
):
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        raise RuntimeError("TensorFlow is required for tf.data datasets.") from exc

    output_signature = (
        tf.TensorSpec(shape=(None, sequence_length, grid_height, grid_width, channels), dtype=tf.float32),
        tf.TensorSpec(shape=(None, grid_height, grid_width, channels), dtype=tf.float32),
    )
    dataset = tf.data.Dataset.from_generator(
        lambda: batch_generator(
            inflow_files=inflow_files,
            outflow_files=outflow_files,
            sequence_length=sequence_length,
            prediction_step=prediction_step,
            batch_size=batch_size,
            inflow_scaler=inflow_scaler,
            outflow_scaler=outflow_scaler,
            max_timesteps_per_file=max_timesteps_per_file,
            shuffle_files=shuffle_files,
            seed=seed,
        ),
        output_signature=output_signature,
    )
    if repeat:
        dataset = dataset.repeat()
    return dataset.prefetch(tf.data.AUTOTUNE)
