<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">AIS Traffic Ops</h1>

<p align="center">Production MLOps pipeline for short-term maritime traffic forecasting: FastAPI hot-reload serving, MLflow registry tracking, Prometheus/Grafana monitoring, and an operational dashboard.</p>

<p align="center">
  <a href="https://github.com/chaeminyoon/AIS-Traffic-Ops/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/AIS-Traffic-Ops/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/FastAPI-serving-009688.svg" alt="FastAPI serving">
  <img src="https://img.shields.io/badge/Monitoring-Prometheus%20%2F%20Grafana-orange.svg" alt="Prometheus and Grafana monitoring">
</p>

AIS Traffic Ops is the primary MLOps showcase for short-term maritime traffic forecasting (paired with [AIS-Traffic-Model](https://github.com/chaeminyoon/AIS-Traffic-Model), the companion model-evolution study). It converts AIS inflow/outflow data into 66x66 spatial grids at 5-minute intervals, trains versioned TensorFlow models (`v1`–`v16`), promotes bundles via a `production` symlink with zero-downtime FastAPI reload, and monitors inference via Prometheus, Grafana, MLflow, and SQLite logs.

Raw AIS datasets, large `.npz` arrays, trained weights, Prometheus WAL files, and SQLite inference logs are excluded from Git; all configuration, evaluation metrics, tests, and dashboard captures remain included.

## Pipeline

```mermaid
flowchart LR
    A["AIS raw arrays"] --> B["Preprocess<br/>scaling + sliding windows"]
    B --> C["Train<br/>ConvLSTM / Attention / UNet"]
    C --> D["Versioned bundle<br/>model + scalers + metadata"]
    D --> E["Evaluation<br/>actual grid metrics"]
    E --> F["Promotion<br/>production symlink"]
    F --> G["FastAPI serving"]
    G --> H["Prometheus / Grafana"]
    G --> I["SQLite inference logs"]
    D --> J["Dashboard / reports"]
```

- **Actual-scale evaluation**: `eval_compare.py` inverse-transforms `y_true` and `y_pred` back to real traffic counts and applies the `0.05` serving threshold before computing `R2`, `SSIM`, and `Occupancy F1` (`val_loss` is not used for cross-version ranking because loss definitions changed across experiments).
- **Zero-downtime promotion**: `mlops/promote.py` updates the `production` symlink to a validated bundle (`model + scalers + metadata`) and triggers `POST /admin/reload-model` without restarting FastAPI.

## Model Results (`v1`–`v16`)

Current production model: `v16` (`multihead_spatial_unet_gated`, `335,741` parameters).

| Metric | v1 (ConvLSTM) | Worst (lower bound) | Best | Production v16 | v16 vs v1 | v16 vs worst |
|---|---:|---:|---:|---:|---:|---:|
| R2 | v1 0.3475 | v3 0.0511 | v16 0.4972 | 0.4972 | +43.1% | +873.8% |
| SSIM | v1 0.7200 | v3 0.5550 | v16 0.7751 | 0.7751 | +7.6% | +39.6% |
| Occupancy F1 | v1 0.3246 | v3 0.1653 | v15 0.5608 | 0.5485 | +69.0% | +231.7% |
| Inflow MAE | v1 0.0402 | v7 0.0508 | v11 0.0232 | 0.0398 | 1.0% lower | 21.6% lower |
| Outflow MAE | v1 0.0260 | v11 0.0759 | v9 0.0191 | 0.0300 | 15.4% higher | 60.5% lower |
| Validation MAE | v1 0.1409 | v14 0.4515 | v1 0.1409 | 0.1511 | 7.2% higher | 66.5% lower |

> **Confounding & eval-set note**: Training scale increased alongside architecture changes (`v1`–`v9`: `14` files / `10` holdout samples; `v10`–`v13`: `120` files / `60` samples; `v14`–`v16`: `365` files / `60` samples; `v3` is a 3-epoch flatten lower bound). Reported `v1 -> v16` gains therefore reflect both the gated spatial U-Net architecture and the `26x` expansion in training data.

See [Actual-value based evaluation](docs/actual_value_evaluation.md), [model_metrics.json](docs/reports/model_metrics.json), and [model_metrics.csv](docs/reports/model_metrics.csv).

## Dashboard Demo

Captured from the local dashboard at `http://localhost:8501`:

![Dashboard walkthrough](docs/media/dashboard/dashboard_walkthrough.gif)

- Video: [dashboard_walkthrough.mp4](docs/media/dashboard/dashboard_walkthrough.mp4)

| System connections | Model registry | Model architecture |
|---|---|---|
| ![System connections](docs/media/dashboard/01_system_connections.png) | ![Model registry](docs/media/dashboard/02_model_registry.png) | ![Model architecture](docs/media/dashboard/03_model_architecture.png) |

| Training convergence | Prediction comparison |
|---|---|
| ![Training convergence](docs/media/dashboard/04_training_analysis.png) | ![Prediction comparison](docs/media/dashboard/05_prediction_comparison.png) |

## Local Usage & API Endpoints

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[serve]'

# Run API server
cd mlops && uvicorn serve:app --host 0.0.0.0 --port 8080

# Run full MLOps stack (FastAPI + Prometheus + Grafana + MLflow)
cd mlops && docker-compose up -d

# Run CI test suite (Python 3.11)
PYTHONPATH=mlops pytest -q mlops/tests
```

*(Training requires `pip install -e '.[train]'` and `python3 train.py --config config/short_term_spatial_unet_gated_365_v16.yaml` inside `mlops/`.)*

- `GET /health` · `POST /predict` · `POST /admin/reload-model` · `GET /model/info` · `GET /metrics`

## Repository Layout & More Details

```text
.
├── src/ais_traffic/      # shared preprocessing, model factory, and actual-grid metrics
├── mlops/                # training, serving, promotion, dashboard, Docker stack, tests
├── docs/media/           # dashboard captures (PNG, GIF, MP4)
├── docs/reports/         # exported metrics (JSON, CSV)
└── scripts/              # dashboard capture utilities
```

- [System overview](docs/system_overview.md) · [Model evolution](docs/model_evolution.md) · [Demo guide](docs/demo.md) · [Companion model study (AIS-Traffic-Model)](https://github.com/chaeminyoon/AIS-Traffic-Model) · License: [MIT](LICENSE)
