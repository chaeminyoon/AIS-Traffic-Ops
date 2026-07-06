# MLOPS KNOWLEDGE BASE

## OVERVIEW

`mlops` is the runnable surface: training CLI, evaluation exports, promotion, FastAPI serving, dashboard aggregation, Docker Compose, monitoring config, and tests.

## STRUCTURE

```text
mlops/
├── config/          # versioned experiment YAMLs, v16 is production reference
├── tests/           # pytest coverage for model, preprocess, bundle, serving
├── monitoring/      # Prometheus/Grafana provisioning; runtime data ignored
├── templates/       # dashboard HTML/static assets
├── train.py         # versioned training + MLflow logging
├── serve.py         # model serving API
├── dashboard.py     # operations dashboard API/UI
├── eval_compare.py  # actual-value prediction comparison export
└── promote.py       # production symlink and registry management
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Add/change a model experiment | `config/*.yaml`, `train.py` | YAML controls variant, loss, GPU, splits, augmentation. |
| Production behavior | `config/short_term_spatial_unet_gated_365_v16.yaml` | Uses 365 files, mask/time channels, distributed GPU, `val_ssim`. |
| Train/evaluate version | `train.py`, `eval_compare.py`, `final_compare.py` | `eval_compare.py` writes grid samples and actual-scale stats. |
| Serve predictions | `serve.py` | Uses `artifacts/production` symlink and `safe_mode=False` Keras load. |
| Promote or rollback | `promote.py`, `Makefile` | `make promote VERSION=N`, `make rollback VERSION=N`. |
| Dashboard data | `dashboard.py` | Pulls API health/logs, Prometheus metrics, MLflow search, artifact JSON. |
| Docker stack | `docker-compose.yml`, `Dockerfile`, `monitoring/` | API, dashboard, Prometheus, Grafana, MLflow, Portainer. |

## CONVENTIONS

- Run most commands from `mlops/`; scripts resolve project root and add `../src` when needed.
- Artifact bundles are version directories: `artifacts/vN/model.keras`, scalers, `metadata.json`, `history.json`, optional `eval_compare.json`.
- `production` is a symlink under `artifacts`; serving reload reads the symlink target.
- Training scalers are fit on train files only and saved inside the version directory to avoid cross-run leakage.
- Holdout evaluation prefers `eval_sample.npz`; fallback to `train_val_data.npz` is only a compatibility path.
- Serving thresholds inverse-transformed predictions with `np.where(pred < 0.05, 0.0, pred)`.

## ANTI-PATTERNS

- Do not import TensorFlow at module import time in lightweight helpers unless the endpoint or CLI truly needs it.
- Do not block `/predict` if SQLite logging fails; current behavior intentionally treats logging as best effort.
- Do not edit `registry.json` by hand unless recovering a broken local artifact state.
- Do not treat `metadata.final_metrics.val_loss` as comparable across all versions.
- Do not commit generated `artifacts`, `mlruns`, `inference_logs.db`, or monitoring data.

## COMMANDS

```bash
python3 -m pytest tests/ -v
python3 train.py --config config/short_term_spatial_unet_gated_365_v16.yaml
python3 eval_compare.py --version 16
python3 promote.py --version 16 --gate
uvicorn serve:app --host 0.0.0.0 --port 8080 --reload
uvicorn dashboard:app --host 0.0.0.0 --port 8501 --reload
docker-compose up -d
```

## NOTES

- Dashboard health checks assume local service URLs unless `API_URL`, `PROMETHEUS_URL`, `GRAFANA_URL`, `MLFLOW_URL`, or `PORTAINER_URL` are set.
