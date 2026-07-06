# AIS Traffic Ops

AIS 데이터를 66x66 격자와 5분 단위 시계열로 변환해, 다음 시점의 해상교통 inflow/outflow를 예측하는 MLOps 프로젝트입니다. 모델 학습부터 버전 관리, 성능 비교, FastAPI 서빙, Prometheus/Grafana 모니터링, 통합 대시보드까지 한 흐름으로 묶었습니다.

이 저장소는 GitHub 공유용으로 정리한 버전입니다. 원본 AIS 데이터, 대용량 `.npz`, 학습된 전체 모델 번들, Prometheus WAL, SQLite 추론 로그는 제외했고, 코드와 설정, 평가 요약, 실제 대시보드 캡처 자료만 포함했습니다.

## What It Does

- AIS inflow/outflow 배열을 66x66 grid sequence로 전처리합니다.
- ConvLSTM, temporal attention, multi-head attention, spatial UNet, gated UNet 계열을 실험했습니다.
- 학습 결과를 `v1`부터 `v16`까지 버전 단위로 비교했습니다.
- `production` 모델을 심링크로 관리하고, API 서버에서 hot reload 할 수 있게 구성했습니다.
- FastAPI, Prometheus, Grafana, MLflow, 자체 dashboard로 운영 상태를 확인합니다.

현재 production 기준 모델은 `v16`의 `multihead_spatial_unet_gated`입니다.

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

모델 평가는 학습 loss만 보지 않고, 실제값 기반으로 다시 계산했습니다. `eval_compare.py`에서 `y_true`와 `y_pred`를 각 모델의 scaler로 원래 inflow/outflow 스케일로 복원한 뒤, 서빙과 동일하게 `0.05` threshold를 적용하고 실제 격자와 예측 격자를 비교했습니다.

| Metric | Worst | Best | Production v16 | v16 vs worst | Best vs worst |
|---|---:|---:|---:|---:|---:|
| R2 | v3 0.0511 | v16 0.4972 | 0.4972 | +873.8% | +873.8% |
| SSIM | v3 0.5550 | v16 0.7751 | 0.7751 | +39.6% | +39.6% |
| Occupancy F1 | v3 0.1653 | v15 0.5608 | 0.5485 | +231.7% | +239.2% |
| Inflow MAE | v7 0.0508 | v11 0.0232 | 0.0398 | +21.6% | +54.4% |
| Outflow MAE | v11 0.0759 | v9 0.0191 | 0.0300 | +60.5% | +74.8% |
| Validation MAE | v14 0.4515 | v1 0.1409 | 0.1511 | +66.5% | +68.8% |

R2, SSIM, Occupancy F1은 구조가 다른 모델끼리 비교할 때 가장 유용하게 봤습니다. `val_loss`는 실험마다 loss function이 달라 직접 비교 지표로 쓰기 어렵습니다.

자세한 평가 방식은 [Actual-value based evaluation](docs/actual_value_evaluation.md)에 정리했습니다. 전체 수치는 [model_metrics.json](docs/reports/model_metrics.json)과 [model_metrics.csv](docs/reports/model_metrics.csv)에 있습니다.

## Dashboard Demo

아래 자료는 실제로 떠 있는 `http://192.168.2.209:8501` 대시보드에서 캡처했습니다.

![Dashboard walkthrough](docs/media/dashboard/dashboard_walkthrough.gif)

MP4 버전:

- [dashboard_walkthrough.mp4](docs/media/dashboard/dashboard_walkthrough.mp4)

대시보드 주요 화면:

| System connections | Model registry | Model architecture |
|---|---|---|
| ![System connections](docs/media/dashboard/01_system_connections.png) | ![Model registry](docs/media/dashboard/02_model_registry.png) | ![Model architecture](docs/media/dashboard/03_model_architecture.png) |

| Training convergence | Prediction comparison |
|---|---|
| ![Training convergence](docs/media/dashboard/04_training_analysis.png) | ![Prediction comparison](docs/media/dashboard/05_prediction_comparison.png) |

## Repository Layout

```text
.
├── src/ais_traffic/      # data, model, metric utilities
├── mlops/                # training, serving, promotion, dashboard scripts
├── docs/media/           # dashboard screenshots, GIF, MP4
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
- `POST /admin/reload-model`: reload the current production model bundle
- `GET /model/info`: active model metadata
- `GET /metrics`: Prometheus metrics

## More Details

- [System overview](docs/system_overview.md)
- [Model evolution](docs/model_evolution.md)
- [Actual-value based evaluation](docs/actual_value_evaluation.md)
- [Demo guide](docs/demo.md)
- [Metrics JSON](docs/reports/model_metrics.json)
- [Improvement summary JSON](docs/reports/improvement_summary.json)
