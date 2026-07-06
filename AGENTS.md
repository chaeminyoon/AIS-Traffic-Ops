# PROJECT KNOWLEDGE BASE

**Generated:** 2026-07-06T02:24:13Z
**Commit:** 07d156b
**Branch:** main

## OVERVIEW

GitHub-ready AIS short-term traffic forecasting MLOps showcase. Python package code lives under `src/ais_traffic`; runnable training, serving, promotion, monitoring, and dashboard scripts live under `mlops`.

## STRUCTURE

```text
.
├── src/ais_traffic/       # reusable data/model/evaluation helpers
├── mlops/                 # CLI scripts, FastAPI apps, Docker stack, tests
├── docs/                  # public-facing system/model/demo documentation
├── docs/media/dashboard/  # captured dashboard screenshots/GIF/MP4
└── scripts/               # repo helper scripts, especially dashboard capture
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Model architecture variants | `src/ais_traffic/models/short_term.py` | Single factory dispatches variants used by config YAMLs. |
| Data windowing/scaling | `src/ais_traffic/data/` | Source package, not raw data; must stay tracked. |
| Actual-value metrics | `mlops/eval_compare.py`, `src/ais_traffic/evaluation/metrics.py` | Inverse-transform predictions before comparing grids. |
| Training pipeline | `mlops/train.py`, `mlops/config/*.yaml` | v16 config is the production reference. |
| Serving API | `mlops/serve.py` | Loads `mlops/artifacts/production`, supports hot reload. |
| Dashboard/API aggregation | `mlops/dashboard.py`, `mlops/templates/dashboard.html` | Reads API, Prometheus, MLflow, artifacts, SQLite logs. |
| Promotion/rollback | `mlops/promote.py` | Uses versioned artifact bundles and registry gates. |
| GitHub showcase docs | `README.md`, `README.ko.md`, `docs/` | README defaults to English with Korean alternate. |

## CODE MAP

| Symbol | Type | Location | Role |
|---|---|---|---|
| `create_short_term_model` | factory | `src/ais_traffic/models/short_term.py` | Maps YAML `model.variant` to Keras architecture. |
| `create_multihead_spatial_unet_gated_model` | model builder | `src/ais_traffic/models/short_term.py` | v15/v16 production-family architecture. |
| `prepare_streaming_data` | pipeline | `mlops/train.py` | File-level split, scalers, optional mask/time channels, holdout sample. |
| `main` | CLI | `mlops/train.py` | Builds versioned artifact bundle and logs to MLflow. |
| `load_model_bundle` | serving loader | `mlops/serve.py` | Thread-safe model/scaler/metadata replacement. |
| `predict` | API endpoint | `mlops/serve.py` | Scales input, inverse-transforms output, thresholds sparse grids. |
| `evaluate_version` | evaluation | `mlops/eval_compare.py` | Writes `eval_compare.json` with actual/predicted grids. |
| `get_version_compare` | dashboard API | `mlops/dashboard.py` | Builds model registry/results table for dashboard. |
| `promote_version` | ops command | `mlops/promote.py` | Moves `production` symlink with optional performance gate. |

## CONVENTIONS

- Python package imports assume `src` is on `sys.path`; `mlops` scripts add it manually when run from `mlops`.
- Runtime artifacts are intentionally excluded: raw AIS arrays, `.npz`, model bundles, scalers, SQLite logs, Prometheus/Grafana state.
- `src/ais_traffic/data/` is source code despite the directory name. Keep `.gitignore` anchored to `/data/` so these helpers are tracked.
- The production model reference is `v16` with `multihead_spatial_unet_gated`, mask/time input channels, and `val_ssim` monitoring.
- Public docs should avoid claiming raw data/model weights are included in this repo.

## ANTI-PATTERNS (THIS PROJECT)

- Do not rank model versions only by `val_loss`; loss functions changed across versions.
- Do not compare scaled tensors when reporting final model quality; inverse-transform to actual inflow/outflow grids first.
- Do not commit `mlops/artifacts/`, `mlops/data/`, `.npy`, `.npz`, `.keras`, `.pkl`, or local monitoring data.
- Do not remove Keras Lambda helper functions from `short_term.py`; saved models rely on them for deserialization.
- Do not make dashboard captures from stale screenshots when the running dashboard is available.

## COMMANDS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -e '.[serve]'
pip install -e '.[train]'

cd mlops
python3 -m pytest tests/ -v
python3 train.py --config config/short_term_spatial_unet_gated_365_v16.yaml
uvicorn serve:app --host 0.0.0.0 --port 8080
uvicorn dashboard:app --host 0.0.0.0 --port 8501
docker-compose up -d
```

## NOTES

- TensorFlow is optional in base install; tests that import it use `pytest.importorskip`.
- `scripts/capture_dashboard.py` needs capture dependencies from `scripts/requirements-capture.txt` and a reachable dashboard URL.
- The original local system may have data under `/home/cmyoon/Traffic/AIS_DATA/2023`, but the GitHub repo is a showcase/source snapshot.
