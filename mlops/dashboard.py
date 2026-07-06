#!/usr/bin/env python3
"""AIS Traffic MLOps — 통합 관제 대시보드."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests as http_client
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="AIS Traffic MLOps Dashboard")

STATIC_DIR = Path(__file__).resolve().parent / "templates" / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

SERVICES = {
    "api": {
        "name": "API Server",
        "desc": "FastAPI 모델 서빙",
        "url": os.getenv("API_URL", "http://localhost:8080"),
        "health_path": "/health",
        "ext_port": 8080,
    },
    "prometheus": {
        "name": "Prometheus",
        "desc": "메트릭 수집 · 저장",
        "url": os.getenv("PROMETHEUS_URL", "http://localhost:9090"),
        "health_path": "/-/healthy",
        "ext_port": 9090,
    },
    "grafana": {
        "name": "Grafana",
        "desc": "시각화 대시보드",
        "url": os.getenv("GRAFANA_URL", "http://localhost:3000"),
        "health_path": "/api/health",
        "ext_port": 3000,
    },
    "mlflow": {
        "name": "MLflow",
        "desc": "실험 추적 · 모델 레지스트리",
        "url": os.getenv("MLFLOW_URL", "http://localhost:5000"),
        "health_path": "/api/2.0/mlflow/experiments/search?max_results=1",
        "ext_port": 5000,
    },
    "portainer": {
        "name": "Portainer",
        "desc": "컨테이너 관리",
        "url": os.getenv("PORTAINER_URL", "http://localhost:9000"),
        "health_path": "/api/status",
        "ext_port": 9000,
    },
}


def _ping(key: str) -> dict:
    svc = SERVICES[key]
    url = svc["url"] + svc["health_path"]
    try:
        t0 = time.monotonic()
        r = http_client.get(url, timeout=3, verify=False)
        ms = (time.monotonic() - t0) * 1000
        return {
            "key": key, "name": svc["name"], "desc": svc["desc"],
            "ext_port": svc["ext_port"],
            "status": "up" if r.status_code < 500 else "error",
            "latency_ms": round(ms, 1),
        }
    except Exception as e:
        return {
            "key": key, "name": svc["name"], "desc": svc["desc"],
            "ext_port": svc["ext_port"],
            "status": "down", "latency_ms": None,
            "error": type(e).__name__,
        }


def _check_connections() -> list[dict]:
    out = []

    # 1. Prometheus → API scrape
    try:
        r = http_client.get(
            SERVICES["prometheus"]["url"] + "/api/v1/query",
            params={"query": 'up{job="ais-traffic-api"}'},
            timeout=3,
        )
        vec = r.json().get("data", {}).get("result", [])
        ok = any(v.get("value", [None, "0"])[1] == "1" for v in vec)
        out.append({"id": "prom-api", "from": "prometheus", "to": "api",
                     "label": "Scrapes /metrics (15s)", "status": "connected" if ok else "disconnected"})
    except Exception:
        out.append({"id": "prom-api", "from": "prometheus", "to": "api",
                     "label": "Scrapes /metrics", "status": "unknown"})

    # 2. Grafana → Prometheus datasource
    try:
        r = http_client.get(
            SERVICES["grafana"]["url"] + "/api/datasources",
            timeout=3, auth=("admin", "admin"),
        )
        ds = r.json() if r.status_code == 200 else []
        ok = any(d.get("type") == "prometheus" for d in ds) if isinstance(ds, list) else False
        out.append({"id": "grafana-prom", "from": "grafana", "to": "prometheus",
                     "label": "Queries metrics", "status": "connected" if ok else "disconnected"})
    except Exception:
        out.append({"id": "grafana-prom", "from": "grafana", "to": "prometheus",
                     "label": "Queries metrics", "status": "unknown"})

    # 3. API → Model Artifacts
    try:
        r = http_client.get(SERVICES["api"]["url"] + "/health", timeout=3)
        d = r.json()
        loaded = d.get("model_loaded", False)
        ver = d.get("model_version")
        out.append({"id": "api-model", "from": "api", "to": "artifacts",
                     "label": f"Model v{ver} loaded" if ver else "Model not loaded",
                     "status": "connected" if loaded else "disconnected"})
    except Exception:
        out.append({"id": "api-model", "from": "api", "to": "artifacts",
                     "label": "Model artifacts", "status": "unknown"})

    # 4. API → SQLite inference logs
    try:
        r = http_client.get(SERVICES["api"]["url"] + "/admin/inference-logs?limit=1", timeout=3)
        total = r.json().get("summary", {}).get("total_records", 0)
        out.append({"id": "api-sqlite", "from": "api", "to": "sqlite",
                     "label": f"Inference logs ({total}건)",
                     "status": "connected" if total > 0 else "empty"})
    except Exception:
        out.append({"id": "api-sqlite", "from": "api", "to": "sqlite",
                     "label": "Inference logs", "status": "unknown"})

    # 5. MLflow experiments
    try:
        r = http_client.get(
            SERVICES["mlflow"]["url"] + "/api/2.0/mlflow/experiments/search?max_results=10",
            timeout=3,
        )
        exps = r.json().get("experiments", []) if r.status_code == 200 else []
        active = [e for e in exps if e.get("lifecycle_stage") == "active" and e.get("name") != "Default"]
        out.append({"id": "mlflow-store", "from": "mlflow", "to": "mlruns",
                     "label": f"Experiments ({len(active)} active)",
                     "status": "connected" if active else "empty"})
    except Exception:
        out.append({"id": "mlflow-store", "from": "mlflow", "to": "mlruns",
                     "label": "Experiment store", "status": "unknown"})

    return out


# ── API Endpoints ──────────────────────────────────────────

@app.get("/api/status")
def get_status():
    services = {k: _ping(k) for k in SERVICES}
    connections = _check_connections()
    return {"services": services, "connections": connections}


@app.get("/api/registry")
def get_registry():
    artifacts_dir = Path(__file__).resolve().parent / "artifacts"
    registry_path = artifacts_dir / "registry.json"
    if not registry_path.exists():
        return {"production_version": None, "versions": []}

    with open(registry_path, encoding="utf-8") as f:
        registry = json.load(f)

    prod_link = artifacts_dir / "production"
    prod_ver = None
    if prod_link.is_symlink():
        try:
            prod_ver = int(os.readlink(prod_link).replace("v", ""))
        except ValueError:
            pass

    versions = []
    for vk, vi in sorted(registry.get("versions", {}).items(), key=lambda x: int(x[0])):
        meta = None
        mp = artifacts_dir / f"v{vk}" / "metadata.json"
        if mp.exists():
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
        versions.append({
            "version": int(vk),
            "stage": vi.get("stage", "unknown"),
            "model_variant": vi.get("model_variant", "unknown"),
            "created_at": (meta or {}).get("created_at"),
            "parameters": (meta or {}).get("parameters"),
            "final_metrics": (meta or {}).get("final_metrics"),
            "is_production": int(vk) == prod_ver,
        })
    return {"production_version": prod_ver, "versions": versions}


@app.get("/api/metrics")
def get_metrics():
    prom = SERVICES["prometheus"]["url"]
    queries = {
        "model_version": "model_version",
        "inference_latency_ms": "model_inference_latency_ms",
        "nonzero_cells": "model_pred_nonzero_cells",
        "pred_inflow_mean": "model_pred_inflow_mean",
        "pred_outflow_mean": "model_pred_outflow_mean",
        "mean_inflow": "model_mean_inflow",
        "mean_outflow": "model_mean_outflow",
    }
    out = {}
    for key, q in queries.items():
        try:
            r = http_client.get(f"{prom}/api/v1/query", params={"query": q}, timeout=3)
            vec = r.json().get("data", {}).get("result", [])
            val = vec[0]["value"][1] if vec else None
            out[key] = float(val) if val and val != "NaN" else None
        except Exception:
            out[key] = None
    return out


@app.get("/api/inference-logs")
def get_inference_logs(limit: int = 50):
    try:
        r = http_client.get(
            SERVICES["api"]["url"] + f"/admin/inference-logs?limit={min(limit, 500)}",
            timeout=5,
        )
        return r.json()
    except Exception as e:
        return {"summary": {}, "logs": [], "error": str(e)}


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


@app.get("/api/training-history")
def get_training_history(version: int | None = None):
    if version is not None:
        history_path = ARTIFACTS_DIR / f"v{version}" / "history.json"
        if not history_path.exists():
            return {"version": version, "history": None, "error": "history.json not found"}
        with open(history_path, encoding="utf-8") as f:
            history = json.load(f)
        return {"version": version, "history": history, "epochs": len(history.get("loss", []))}

    results = {}
    for d in sorted(ARTIFACTS_DIR.iterdir()):
        if d.is_dir() and d.name.startswith("v") and d.name[1:].isdigit():
            ver = int(d.name[1:])
            hp = d / "history.json"
            if hp.exists():
                with open(hp, encoding="utf-8") as f:
                    h = json.load(f)
                results[ver] = {"history": h, "epochs": len(h.get("loss", []))}
    return {"versions": results}


@app.get("/api/model-config")
def get_model_config(version: int | None = None):
    if version is not None:
        ver_dir = ARTIFACTS_DIR / f"v{version}"
        return _load_model_config(ver_dir, version)

    results = {}
    for d in sorted(ARTIFACTS_DIR.iterdir()):
        if d.is_dir() and d.name.startswith("v") and d.name[1:].isdigit():
            ver = int(d.name[1:])
            results[ver] = _load_model_config(d, ver)
    return {"versions": results}


def _load_model_config(ver_dir: Path, version: int) -> dict:
    result: dict = {"version": version}

    meta_path = ver_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            result["metadata"] = json.load(f)

    summary_path = ver_dir / "model_summary.txt"
    if summary_path.exists():
        result["model_summary"] = summary_path.read_text(encoding="utf-8")

    return result


@app.get("/api/eval-compare")
def get_eval_compare(version: int | None = None, sample: int | None = None):
    if version is not None:
        ec_path = ARTIFACTS_DIR / f"v{version}" / "eval_compare.json"
        if not ec_path.exists():
            return {"version": version, "error": "eval_compare.json not found"}
        with open(ec_path, encoding="utf-8") as f:
            data = json.load(f)
        if sample is not None:
            matched = [s for s in data.get("samples", []) if s["index"] == sample]
            if matched:
                return {"version": data["version"], "grid_size": data["grid_size"],
                        "overall_stats": data["overall_stats"], "sample": matched[0]}
            return {"version": version, "error": f"sample index {sample} not found"}
        summary = {**data}
        for s in summary.get("samples", []):
            del s["actual_inflow"]
            del s["actual_outflow"]
            del s["pred_inflow"]
            del s["pred_outflow"]
        return summary

    results = {}
    for d in sorted(ARTIFACTS_DIR.iterdir()):
        if d.is_dir() and d.name.startswith("v") and d.name[1:].isdigit():
            ec = d / "eval_compare.json"
            if ec.exists():
                with open(ec, encoding="utf-8") as f:
                    data = json.load(f)
                results[d.name] = {
                    "version": data["version"],
                    "num_samples": data["num_samples"],
                    "sample_indices": data["sample_indices"],
                    "overall_stats": data["overall_stats"],
                    "samples_summary": [
                        {"index": s["index"], "stats": s["stats"]}
                        for s in data.get("samples", [])
                    ],
                }
    return {"versions": results}


@app.get("/api/version-compare")
def get_version_compare():
    """버전별 성능 비교 요약 (registry + eval_compare overall_stats + metadata).

    eval_basis: eval_compare.json의 eval_source가 있으면 그 값으로,
    없으면 휴리스틱(num_samples>=60 → holdout / 그 외 → val)으로 판정.
    """
    registry_path = ARTIFACTS_DIR / "registry.json"
    registry = {"versions": {}, "production_version": None}
    if registry_path.exists():
        with open(registry_path, encoding="utf-8") as f:
            registry = json.load(f)

    prod_ver = registry.get("production_version")
    rows = []
    for vk, vi in sorted(registry.get("versions", {}).items(), key=lambda x: int(x[0])):
        ver_dir = ARTIFACTS_DIR / f"v{vk}"
        row = {
            "version": int(vk),
            "stage": vi.get("stage", "unknown"),
            "model_variant": vi.get("model_variant", "unknown"),
            "is_production": int(vk) == prod_ver,
            "eval_basis": None,
            "eval_num_samples": None,
            "eval_stats": None,
            "parameters": None,
            "created_at": None,
            "final_metrics": None,
        }
        mp = ver_dir / "metadata.json"
        if mp.exists():
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
            row["parameters"] = meta.get("parameters")
            row["created_at"] = meta.get("created_at")
            row["final_metrics"] = meta.get("final_metrics")
        ec = ver_dir / "eval_compare.json"
        if ec.exists():
            with open(ec, encoding="utf-8") as f:
                data = json.load(f)
            n = data.get("num_samples")
            source = data.get("eval_source")
            if source:
                basis = "holdout" if "eval_sample" in source else "val"
            else:
                basis = "holdout" if (n or 0) >= 60 else "val"
            row["eval_basis"] = basis
            row["eval_num_samples"] = n
            row["eval_stats"] = data.get("overall_stats")
        rows.append(row)
    return {"production_version": prod_ver, "versions": rows}


@app.get("/api/training-status")
def get_training_status():
    """진행 중 학습 감지: metadata.json이 없는 v* 디렉토리 = 학습 중(잔해 포함).

    progress.json(ProgressLogger가 epoch마다 기록)이 있으면 상세 진행을 함께 반환.
    """
    registry_path = ARTIFACTS_DIR / "registry.json"
    registered = set()
    if registry_path.exists():
        with open(registry_path, encoding="utf-8") as f:
            registered = set(json.load(f).get("versions", {}).keys())

    runs = []
    if ARTIFACTS_DIR.is_dir():
        for d in sorted(ARTIFACTS_DIR.iterdir()):
            if not (d.is_dir() and d.name.startswith("v") and d.name[1:].isdigit()):
                continue
            if (d / "metadata.json").exists() or d.name[1:] in registered:
                continue  # 완료된 버전
            run = {
                "version": int(d.name[1:]),
                "variant": None,
                "started_at": d.stat().st_mtime,
                "epoch": None,
                "epochs_total": None,
                "metrics": None,
                "updated_at": None,
                "stale": False,
            }
            cfg_path = d / "config.yaml"
            if cfg_path.exists():
                # PyYAML 없이 variant만 단순 파싱 (컨테이너에 yaml 미설치 가능)
                for line in cfg_path.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s.startswith("variant:"):
                        run["variant"] = s.split(":", 1)[1].strip()
                        break
            prog_path = d / "progress.json"
            if prog_path.exists():
                try:
                    with open(prog_path, encoding="utf-8") as f:
                        prog = json.load(f)
                    run.update({
                        "epoch": prog.get("epoch"),
                        "epochs_total": prog.get("epochs_total"),
                        "metrics": prog.get("metrics"),
                        "updated_at": prog.get("updated_at"),
                    })
                    # 30분 이상 업데이트 없으면 죽은 학습(잔해)으로 간주
                    run["stale"] = (time.time() - prog_path.stat().st_mtime) > 1800
                except (json.JSONDecodeError, OSError):
                    pass
            runs.append(run)
    return {"active": bool(runs), "runs": runs}


@app.get("/api/eval-compare/grid")
def get_eval_grid(version: int, sample: int):
    ec_path = ARTIFACTS_DIR / f"v{version}" / "eval_compare.json"
    if not ec_path.exists():
        return {"error": "eval_compare.json not found"}
    with open(ec_path, encoding="utf-8") as f:
        data = json.load(f)
    matched = [s for s in data.get("samples", []) if s["index"] == sample]
    if not matched:
        return {"error": f"sample {sample} not found"}
    return {"version": data["version"], "grid_size": data["grid_size"], "sample": matched[0]}


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    p = Path(__file__).resolve().parent / "templates" / "dashboard.html"
    return HTMLResponse(p.read_text(encoding="utf-8"))
