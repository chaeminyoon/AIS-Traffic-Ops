from __future__ import annotations

from pathlib import Path


def split_file_pairs(
    inflow_files: list[Path],
    outflow_files: list[Path],
    validation_split: float,
) -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    if len(inflow_files) != len(outflow_files):
        raise ValueError("inflow_files and outflow_files must have the same length")
    if not 0 < validation_split < 1:
        raise ValueError("validation_split must be between 0 and 1")

    val_count = max(1, int(len(inflow_files) * validation_split))
    train_count = len(inflow_files) - val_count
    if train_count <= 0:
        raise ValueError(f"Not enough files for validation_split={validation_split}: files={len(inflow_files)}")

    return (
        inflow_files[:train_count],
        outflow_files[:train_count],
        inflow_files[train_count:],
        outflow_files[train_count:],
    )
