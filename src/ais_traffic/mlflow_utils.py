from __future__ import annotations

from pathlib import Path
from typing import Any


def flatten_dict(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            flattened.update(flatten_dict(item, name))
        else:
            flattened[name] = item
    return flattened


def start_mlflow_run(config: dict[str, Any], run_id: str, run_dir: Path):
    mlflow_cfg = config.get("mlflow", {})
    if not mlflow_cfg.get("enabled", False):
        return None

    try:
        import mlflow
    except ModuleNotFoundError:
        print("mlflow_unavailable=MLflow is not installed; continuing without tracking.")
        return None

    tracking_uri = mlflow_cfg.get("tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "ais-traffic-short-term"))
    active_run = mlflow.start_run(run_name=run_id)

    params = flatten_dict(config)
    params["run_id"] = run_id
    params["run_dir"] = str(run_dir)
    for key, value in params.items():
        mlflow.log_param(key, value)
    return active_run


def resume_mlflow_run(config: dict[str, Any], mlflow_run_id: str | None, run_id: str, run_dir: Path):
    mlflow_cfg = config.get("mlflow", {})
    if not mlflow_cfg.get("enabled", False):
        return None

    try:
        import mlflow
    except ModuleNotFoundError:
        print("mlflow_unavailable=MLflow is not installed; continuing without tracking.")
        return None

    tracking_uri = mlflow_cfg.get("tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "ais-traffic-short-term"))

    if mlflow_run_id:
        return mlflow.start_run(run_id=mlflow_run_id)
    return start_mlflow_run(config, run_id, run_dir)


def prefixed_history_metric_name(metric_name: str) -> str:
    if metric_name.startswith("val_"):
        return f"val.{metric_name.removeprefix('val_')}"
    return f"train.{metric_name}"
