# AIS Traffic MLOps

AIS 데이터를 66x66 격자와 5분 간격 시계열로 변환해, 단기 해상교통 inflow/outflow를 예측하는 End-to-End MLOps 프로젝트입니다. 이 저장소는 학습 코드, 모델 버전 관리, FastAPI 서빙, Prometheus/Grafana 모니터링, 통합 대시보드, 실험 결과 리포트를 GitHub 공개용으로 정리한 버전입니다.

> 원본 raw AIS 데이터, 대용량 `.npz`, 학습된 전체 모델 번들, Prometheus WAL, SQLite 로그는 저장소에서 제외했습니다. 실험 수치와 데모 미디어는 로컬 산출물에서 요약해 `docs/reports`와 `docs/media`에 포함했습니다.

## Highlights

- ConvLSTM, temporal attention, multi-head attention, spatial UNet, gated UNet 계열을 v1부터 v16까지 비교
- 최신 production 모델: `v16`, `multihead_spatial_unet_gated`
- 입력: 최근 12 step x 66 x 66 x 2(inflow/outflow)
- 출력: 다음 step 66 x 66 x 2 교통량 예측
- 운영: FastAPI 서빙, hot reload, model registry, Prometheus metrics, Grafana dashboard, MLflow tracking
- 데모: 실제 `192.168.2.209:8501` 대시보드에서 캡처한 탭별 PNG, GIF, MP4 포함

## System Flow

```mermaid
flowchart LR
    A["AIS raw arrays"] --> B["Preprocess<br/>scale + sliding windows"]
    B --> C["Train<br/>ConvLSTM / Attention / UNet"]
    C --> D["Versioned bundle<br/>model + scalers + metadata"]
    D --> E["Promotion gate<br/>loss + R2 + SSIM + F1"]
    E --> F["Production symlink"]
    F --> G["FastAPI serving"]
    G --> H["Prometheus / Grafana"]
    G --> I["SQLite inference logs"]
    D --> J["Dashboard / reports"]
```

## Model Improvement Summary

The table compares the worst observed model for each metric against the best model and the current production model `v16`.
These metrics are calculated from actual AIS grid values: `eval_compare.py` inverse-transforms both `y_true` and `y_pred` back to the original inflow/outflow scale, applies the same `0.05` serving threshold, then compares the actual and predicted grids.

| Metric | Worst | Best | Production v16 | v16 vs worst | Best vs worst |
|---|---:|---:|---:|---:|---:|
| R2 | v3 0.0511 | v16 0.4972 | 0.4972 | +873.8% | +873.8% |
| SSIM | v3 0.5550 | v16 0.7751 | 0.7751 | +39.6% | +39.6% |
| Occupancy F1 | v3 0.1653 | v15 0.5608 | 0.5485 | +231.7% | +239.2% |
| Inflow MAE | v7 0.0508 | v11 0.0232 | 0.0398 | +21.6% | +54.4% |
| Outflow MAE | v11 0.0759 | v9 0.0191 | 0.0300 | +60.5% | +74.8% |
| Validation MAE | v14 0.4515 | v1 0.1409 | 0.1511 | +66.5% | +68.8% |

Notes:

- R2, SSIM, and Occupancy F1 are the most useful comparison metrics across architecture changes.
- `val_loss` is not compared directly across all versions because loss functions changed between experiments.
- Details on actual-value based evaluation are in [`docs/actual_value_evaluation.md`](docs/actual_value_evaluation.md).
- Full machine-readable metrics are in [`docs/reports/model_metrics.json`](docs/reports/model_metrics.json) and [`docs/reports/model_metrics.csv`](docs/reports/model_metrics.csv).

## Dashboard Demo Media

The following media was captured from the running MLOps dashboard at `http://192.168.2.209:8501`.

![Dashboard walkthrough](docs/media/dashboard/dashboard_walkthrough.gif)

Video file:

- [`docs/media/dashboard/dashboard_walkthrough.mp4`](docs/media/dashboard/dashboard_walkthrough.mp4)

Captured dashboard sections:

| System connections | Model registry | Model architecture |
|---|---|---|
| ![System connections](docs/media/dashboard/01_system_connections.png) | ![Model registry](docs/media/dashboard/02_model_registry.png) | ![Model architecture](docs/media/dashboard/03_model_architecture.png) |

| Training analysis | Prediction comparison |
|---|---|
| ![Training analysis](docs/media/dashboard/04_training_analysis.png) | ![Prediction comparison](docs/media/dashboard/05_prediction_comparison.png) |

## Repository Layout

```text
.
├── src/ais_traffic/          # reusable data, model, metric utilities
├── mlops/                    # MLOps scripts, API, dashboard, tests, configs
├── docs/media/               # demo images and video
├── docs/reports/             # exported experiment metrics
└── .github/workflows/        # lightweight CI
```

## Local Usage

Install lightweight dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

For serving:

```bash
pip install -e '.[serve]'
cd mlops
uvicorn serve:app --host 0.0.0.0 --port 8080
```

For training:

```bash
pip install -e '.[train]'
cd mlops
python3 train.py --config config/short_term_spatial_unet_gated_365_v16.yaml
```

Docker Compose stack:

```bash
cd mlops
docker-compose up -d
```

## Key Endpoints

- `GET /health`: model load and service health
- `POST /predict`: next-step inflow/outflow prediction
- `POST /admin/reload-model`: hot reload production model bundle
- `GET /model/info`: current model metadata
- `GET /metrics`: Prometheus metrics

## Reports

- [System overview](docs/system_overview.md)
- [Model evolution](docs/model_evolution.md)
- [Actual-value based evaluation](docs/actual_value_evaluation.md)
- [Demo guide](docs/demo.md)
- [Metrics JSON](docs/reports/model_metrics.json)
- [Improvement summary JSON](docs/reports/improvement_summary.json)
