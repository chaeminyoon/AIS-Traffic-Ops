<h1 align="center">AIS Traffic Ops</h1>

<p align="center">AIS 데이터로 해상교통 흐름을 예측하고, 모델을 MLOps 흐름으로 운영합니다.</p>

<p align="center">
  <a href="https://github.com/chaeminyoon/AIS-Traffic-Ops/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/AIS-Traffic-Ops/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/MLOps-pipeline-green.svg" alt="MLOps pipeline">
  <img src="https://img.shields.io/badge/FastAPI-serving-009688.svg" alt="FastAPI serving">
  <img src="https://img.shields.io/badge/Monitoring-Prometheus%20%2F%20Grafana-orange.svg" alt="Prometheus and Grafana monitoring">
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

AIS Traffic Ops는 AIS 데이터를 기반으로 단기 해상교통 inflow/outflow를 예측하는 MLOps 프로젝트입니다. AIS 데이터를 66x66 격자와 5분 단위 시계열로 변환하고, 모델 학습부터 버전 관리, 성능 비교, FastAPI 서빙, Prometheus/Grafana 모니터링, MLflow 추적, 통합 대시보드까지 한 흐름으로 구성했습니다.

이 저장소는 GitHub 공유용으로 정리한 버전입니다. 원본 AIS 데이터, 대용량 `.npz`, 학습된 전체 모델 번들, Prometheus WAL, SQLite 추론 로그는 제외했습니다. 대신 시스템을 이해하고 재현하는 데 필요한 코드, 설정, 평가 요약, 실제 대시보드 캡처 자료를 포함했습니다.

## 무엇을 하는 프로젝트인가

- AIS inflow/outflow 배열을 66x66 grid sequence로 전처리합니다.
- ConvLSTM, temporal attention, multi-head attention, spatial UNet, gated UNet 계열을 실험했습니다.
- 학습 결과를 `v1`부터 `v16`까지 버전 단위로 추적하고 비교했습니다.
- `production` 모델을 심링크로 관리합니다.
- API 서버 재시작 없이 production 모델을 hot reload 할 수 있습니다.
- 서빙, 모니터링, 모델 레지스트리, 추론 로그, 통합 대시보드를 제공합니다.

현재 production 기준 모델은 `v16`의 `multihead_spatial_unet_gated`입니다.

## 파이프라인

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

## 모델 결과

모델 평가는 학습 loss만 보지 않고, 실제값 기반으로 다시 계산했습니다. `eval_compare.py`에서 `y_true`와 `y_pred`를 각 모델의 scaler로 원래 inflow/outflow 스케일로 복원한 뒤, 서빙과 동일하게 `0.05` threshold를 적용하고 실제 격자와 예측 격자를 비교했습니다.

| Metric | v1 (ConvLSTM) | Worst (lower bound) | Best | Production v16 | v16 vs v1 | v16 vs worst |
|---|---:|---:|---:|---:|---:|---:|
| R2 | v1 0.3475 | v3 0.0511 | v16 0.4972 | 0.4972 | +43.1% | +873.8% |
| SSIM | v1 0.7200 | v3 0.5550 | v16 0.7751 | 0.7751 | +7.6% | +39.6% |
| Occupancy F1 | v1 0.3246 | v3 0.1653 | v15 0.5608 | 0.5485 | +69.0% | +231.7% |
| Inflow MAE | v1 0.0402 | v7 0.0508 | v11 0.0232 | 0.0398 | 1.0% 감소 | 21.6% 감소 |
| Outflow MAE | v1 0.0260 | v11 0.0759 | v9 0.0191 | 0.0300 | 15.4% 증가 | 60.5% 감소 |
| Validation MAE | v1 0.1409 | v14 0.4515 | v1 0.1409 | 0.1511 | 7.2% 증가 | 66.5% 감소 |

> 참고: `v1`–`v9`는 `10`개 홀드아웃 샘플(`14`파일 설정), `v10`–`v16`은 `60`개 홀드아웃 샘플(`120`/`365`파일 설정)에서 평가되었으며 `v3`는 3에폭 flatten 하한 비교군입니다.

이 프로젝트에서는 R2, SSIM, Occupancy F1을 구조가 다른 모델끼리 비교할 때 가장 유용한 지표로 봤습니다. `val_loss`는 실험마다 loss function이 달라 직접적인 버전 간 순위 지표로 사용하기 어렵습니다.

평가 방식은 [Actual-value based evaluation](docs/actual_value_evaluation.md)에 자세히 정리했습니다. 전체 수치는 [model_metrics.json](docs/reports/model_metrics.json)과 [model_metrics.csv](docs/reports/model_metrics.csv)에 있습니다.

## 대시보드 데모

아래 자료는 로컬에서 실행한 대시보드(`http://localhost:8501`)에서 캡처했습니다.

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

## 저장소 구조

```text
.
├── src/ais_traffic/      # data, model, metric utilities
├── mlops/                # training, serving, promotion, dashboard scripts
├── docs/media/           # dashboard screenshots, GIF, MP4
├── docs/reports/         # exported experiment metrics
└── scripts/              # helper scripts such as dashboard capture
```

## 로컬 실행

기본 패키지 설치:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

API 서버 실행:

```bash
pip install -e '.[serve]'
cd mlops
uvicorn serve:app --host 0.0.0.0 --port 8080
```

모델 학습:

```bash
pip install -e '.[train]'
cd mlops
python3 train.py --config config/short_term_spatial_unet_gated_365_v16.yaml
```

로컬 MLOps 스택 실행:

```bash
cd mlops
docker-compose up -d
```

## API 엔드포인트

- `GET /health`: 서비스 상태와 모델 로드 여부
- `POST /predict`: 다음 시점 inflow/outflow 예측
- `POST /admin/reload-model`: 현재 production 모델 번들 리로드
- `GET /model/info`: 활성 모델 메타데이터
- `GET /metrics`: Prometheus 메트릭

## 자세히 보기

- [System overview](docs/system_overview.md)
- [Model evolution](docs/model_evolution.md)
- [Actual-value based evaluation](docs/actual_value_evaluation.md)
- [Demo guide](docs/demo.md)
- [Metrics JSON](docs/reports/model_metrics.json)
- [Improvement summary JSON](docs/reports/improvement_summary.json)
