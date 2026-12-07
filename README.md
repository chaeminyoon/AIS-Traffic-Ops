<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">AIS Traffic Ops</h1>

<p align="center">Forecast maritime traffic from AIS data, then operate the model through an MLOps workflow.</p>

<p align="center">
  <a href="https://github.com/chaeminyoon/AIS-Traffic-Ops/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/AIS-Traffic-Ops/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/MLOps-pipeline-green.svg" alt="MLOps pipeline">
  <img src="https://img.shields.io/badge/FastAPI-serving-009688.svg" alt="FastAPI serving">
  <img src="https://img.shields.io/badge/Monitoring-Prometheus%20%2F%20Grafana-orange.svg" alt="Prometheus and Grafana monitoring">
</p>


AIS Traffic Ops is an MLOps project for short-term maritime traffic forecasting. It converts AIS inflow/outflow data into 66x66 spatial grids at 5-minute intervals, trains forecasting models, compares model versions, serves the production model through FastAPI, and monitors the system with Prometheus, Grafana, MLflow, and a custom dashboard.

This repository is the GitHub-ready version of the project. Raw AIS data, large `.npz` files, full trained model bundles, Prometheus WAL data, and SQLite inference logs are intentionally excluded. The repository keeps the source code, configuration files, evaluation summaries, and dashboard captures needed to understand and reproduce the system structure.

## What It Does

- Preprocesses AIS inflow/outflow arrays into 66x66 grid sequences.
- Experiments with ConvLSTM, temporal attention, multi-head attention, spatial UNet, and gated UNet variants.
- Tracks model versions from `v1` through `v16`.
- Manages the active production model through a `production` symlink.
- Supports hot reload for model replacement without restarting the API server.
- Provides serving, monitoring, model registry, inference logs, and dashboard views.

The current production model is `v16`, using the `multihead_spatial_unet_gated` architecture.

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

## Model Results

Model quality is evaluated against actual grid values, not only training loss. `eval_compare.py` inverse-transforms both `y_true` and `y_pred` back to the original inflow/outflow scale, applies the same `0.05` serving threshold, and compares the actual and predicted traffic grids.

| Metric | v1 (ConvLSTM) | Worst (lower bound) | Best | Production v16 | v16 vs v1 | v16 vs worst |
|---|---:|---:|---:|---:|---:|---:|
| R2 | v1 0.3475 | v3 0.0511 | v16 0.4972 | 0.4972 | +43.1% | +873.8% |
| SSIM | v1 0.7200 | v3 0.5550 | v16 0.7751 | 0.7751 | +7.6% | +39.6% |
| Occupancy F1 | v1 0.3246 | v3 0.1653 | v15 0.5608 | 0.5485 | +69.0% | +231.7% |
| Inflow MAE | v1 0.0402 | v7 0.0508 | v11 0.0232 | 0.0398 | 1.0% lower | 21.6% lower |
| Outflow MAE | v1 0.0260 | v11 0.0759 | v9 0.0191 | 0.0300 | 15.4% higher | 60.5% lower |
| Validation MAE | v1 0.1409 | v14 0.4515 | v1 0.1409 | 0.1511 | 7.2% higher | 66.5% lower |

> Note: `v1`–`v9` were evaluated on `10` holdout samples (`14`-file regime) whereas `v10`–`v16` were evaluated on `60` holdout samples (`120`/`365`-file regime); `v3` is the 3-epoch flatten lower bound.

R2, SSIM, and Occupancy F1 are the most useful metrics for comparing architectures in this project. `val_loss` is not used as the main cross-version ranking metric because the loss function changed across experiments.

See [Actual-value based evaluation](docs/actual_value_evaluation.md) for the evaluation details. Full exported metrics are available in [model_metrics.json](docs/reports/model_metrics.json) and [model_metrics.csv](docs/reports/model_metrics.csv).

## Dashboard Demo

The following media was captured from the running local dashboard (`http://localhost:8501`).

![Dashboard walkthrough](docs/media/dashboard/dashboard_walkthrough.gif)

MP4 version:

- [dashboard_walkthrough.mp4](docs/media/dashboard/dashboard_walkthrough.mp4)

Main dashboard views:

| System connections | Model registry | Model architecture |
|---|---|---|
| ![System connections](docs/media/dashboard/01_system_connections.png) | ![Model registry](docs/media/dashboard/02_model_registry.png) | ![Model architecture](docs/media/dashboard/03_model_architecture.png) |

| Training convergence | Prediction comparison |
|---|---|
| ![Training convergence](docs/media/dashboard/04_training_analysis.png) | ![Prediction comparison](docs/media/dashboard/05_prediction_comparison.png) |

## Repository Layout

```text
.
├── src/ais_traffic/      # data, model, and metric utilities
├── mlops/                # training, serving, promotion, and dashboard scripts
├── docs/media/           # dashboard screenshots, GIF, and MP4
├── docs/reports/         # exported experiment metrics
└── scripts/              # helper scripts such as dashboard capture
```

## Local Usage

Install the base package:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run the API server:

```bash
pip install -e '.[serve]'
cd mlops
uvicorn serve:app --host 0.0.0.0 --port 8080
```

Train a model:

```bash
pip install -e '.[train]'
cd mlops
python3 train.py --config config/short_term_spatial_unet_gated_365_v16.yaml
```

Run the local MLOps stack:

```bash
cd mlops
docker-compose up -d
```

## API Endpoints

- `GET /health`: service health and model load status
- `POST /predict`: next-step inflow/outflow prediction
- `POST /admin/reload-model`: reload the active production model bundle
- `GET /model/info`: active model metadata
- `GET /metrics`: Prometheus metrics

## More Details

- [System overview](docs/system_overview.md)
- [Model evolution](docs/model_evolution.md)
- [Actual-value based evaluation](docs/actual_value_evaluation.md)
- [Demo guide](docs/demo.md)
- [Metrics JSON](docs/reports/model_metrics.json)
- [Improvement summary JSON](docs/reports/improvement_summary.json)
