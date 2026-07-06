from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def make_run_id(model_name: str, run_id: str | None = None) -> str:
    if run_id:
        return run_id
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_{model_name}"


def get_run_dir(data_root: str | Path, artifact_root: str | Path, run_id: str) -> Path:
    artifact_root_path = Path(artifact_root)
    if not artifact_root_path.is_absolute():
        artifact_root_path = Path(data_root) / artifact_root_path
    return artifact_root_path / "runs" / run_id


def write_json(path: str | Path, value: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def write_config_snapshot(path: str | Path, config: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


def copy_latest_alias(run_dir: str | Path, latest_dir: str | Path) -> None:
    run_dir_path = Path(run_dir)
    latest_dir_path = Path(latest_dir)
    if latest_dir_path.exists():
        if latest_dir_path.is_dir():
            shutil.rmtree(latest_dir_path)
        else:
            latest_dir_path.unlink()
    shutil.copytree(run_dir_path, latest_dir_path)
