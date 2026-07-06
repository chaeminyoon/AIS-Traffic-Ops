from __future__ import annotations

from pathlib import Path


def get_inflow_outflow_files(input_dir: str | Path, limit: int | None = None) -> tuple[list[Path], list[Path]]:
    data_dir = Path(input_dir)
    inflow_files = sorted(data_dir.glob("inflow_3d_*.npy"))
    outflow_files = sorted(data_dir.glob("outflow_3d_*.npy"))

    if not inflow_files:
        raise FileNotFoundError(f"No inflow files found in {data_dir}")
    if not outflow_files:
        raise FileNotFoundError(f"No outflow files found in {data_dir}")

    inflow_dates = {p.stem.replace("inflow_3d_", ""): p for p in inflow_files}
    outflow_dates = {p.stem.replace("outflow_3d_", ""): p for p in outflow_files}
    common_dates = sorted(set(inflow_dates) & set(outflow_dates))

    if limit is not None:
        common_dates = common_dates[:limit]
    if not common_dates:
        raise FileNotFoundError(f"No matched inflow/outflow file pairs found in {data_dir}")

    return [inflow_dates[d] for d in common_dates], [outflow_dates[d] for d in common_dates]
