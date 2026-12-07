<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">AIS Traffic Ops</h1>

<p align="center">단기 해상교통량 예측 모델의 학습·실측 평가·무중단 FastAPI 서빙·Prometheus/Grafana/MLflow 모니터링을 통합한 MLOps 파이프라인</p>

<p align="center">
  <a href="https://github.com/chaeminyoon/AIS-Traffic-Ops/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/AIS-Traffic-Ops/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/FastAPI-serving-009688.svg" alt="FastAPI serving">
  <img src="https://img.shields.io/badge/Monitoring-Prometheus%20%2F%20Grafana-orange.svg" alt="Prometheus and Grafana monitoring">
</p>

AIS Traffic Ops는 단기 해상교통 예측의 프로덕션 MLOps 메인 레포지토리입니다(모델 진화 실험 기록은 동반 레포인 [AIS-Traffic-Model](https://github.com/chaeminyoon/AIS-Traffic-Model) 참고). AIS inflow/outflow 데이터를 5분 단위 66x66 격자 시퀀스로 변환해 `v1`–`v16` 버전을 학습·평가하고, `production` 심링크 승격과 FastAPI 무중단 hot-reload 서빙, Prometheus·Grafana·MLflow·SQLite 추론 로그 모니터링을 제공합니다.

원본 AIS 데이터, 대용량 `.npz`, 학습 완료 번들, Prometheus WAL, SQLite 추론 로그는 Git에서 제외했으며 소스코드, 설정, 평가 요약, 테스트, 대시보드 캡처를 포함합니다.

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

- **실제 교통량 스케일 평가**: `eval_compare.py`가 `y_true`와 `y_pred`를 각 모델의 scaler로 복원하고 서빙과 동일한 `0.05` 임계값을 적용한 뒤 `R2`, `SSIM`, `Occupancy F1`을 계산합니다(실험 간 손실함수가 달라 `val_loss`는 순위 비교에 쓰지 않음).
- **무중단 모델 승격**: `mlops/promote.py`가 검증된 번들(`model + scalers + metadata`)로 `production` 심링크를 전환하고 `POST /admin/reload-model`을 호출해 서버 재시작 없이 모델을 교체합니다.

## 모델 성능 (`v1`–`v16`)

현재 production 모델은 `v16`(`multihead_spatial_unet_gated`, 파라미터 `335,741`개)입니다.

| Metric | v1 (ConvLSTM) | Worst (lower bound) | Best | Production v16 | v16 vs v1 | v16 vs worst |
|---|---:|---:|---:|---:|---:|---:|
| R2 | v1 0.3475 | v3 0.0511 | v16 0.4972 | 0.4972 | +43.1% | +873.8% |
| SSIM | v1 0.7200 | v3 0.5550 | v16 0.7751 | 0.7751 | +7.6% | +39.6% |
| Occupancy F1 | v1 0.3246 | v3 0.1653 | v15 0.5608 | 0.5485 | +69.0% | +231.7% |
| Inflow MAE | v1 0.0402 | v7 0.0508 | v11 0.0232 | 0.0398 | 1.0% 감소 | 21.6% 감소 |
| Outflow MAE | v1 0.0260 | v11 0.0759 | v9 0.0191 | 0.0300 | 15.4% 증가 | 60.5% 감소 |
| Validation MAE | v1 0.1409 | v14 0.4515 | v1 0.1409 | 0.1511 | 7.2% 증가 | 66.5% 감소 |

> **데이터 규모 교란 및 평가셋 참고**: 아키텍처 변경과 함께 학습 데이터 규모도 함께 커졌습니다(`v1`–`v9`: `14`파일 / 홀드아웃 `10`개; `v10`–`v13`: `120`파일 / `60`개; `v14`–`v16`: `365`파일 / `60`개; `v3`는 3에폭 flatten 하한). 따라서 `v1 -> v16` 개선에는 gated spatial U-Net 구조 효과와 `26배` 데이터 증가 효과가 함께 반영되어 있습니다.

세부 평가 방식과 전체 지표: [Actual-value based evaluation](docs/actual_value_evaluation.md) · [model_metrics.json](docs/reports/model_metrics.json) · [model_metrics.csv](docs/reports/model_metrics.csv)

## 대시보드 데모

로컬 대시보드(`http://localhost:8501`)에서 캡처한 화면입니다.

![Dashboard walkthrough](docs/media/dashboard/dashboard_walkthrough.gif)

- 동영상: [dashboard_walkthrough.mp4](docs/media/dashboard/dashboard_walkthrough.mp4)

| System connections | Model registry | Model architecture |
|---|---|---|
| ![System connections](docs/media/dashboard/01_system_connections.png) | ![Model registry](docs/media/dashboard/02_model_registry.png) | ![Model architecture](docs/media/dashboard/03_model_architecture.png) |

| Training convergence | Prediction comparison |
|---|---|
| ![Training convergence](docs/media/dashboard/04_training_analysis.png) | ![Prediction comparison](docs/media/dashboard/05_prediction_comparison.png) |

## 로컬 실행 및 API

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[serve]'

# FastAPI 서빙
cd mlops && uvicorn serve:app --host 0.0.0.0 --port 8080

# 로컬 MLOps 스택 전체 실행 (FastAPI + Prometheus + Grafana + MLflow)
cd mlops && docker-compose up -d

# CI 테스트 실행 (Python 3.11)
PYTHONPATH=mlops pytest -q mlops/tests
```

*(학습 실행: `pip install -e '.[train]'` 후 `mlops/`에서 `python3 train.py --config config/short_term_spatial_unet_gated_365_v16.yaml`)*

- `GET /health` · `POST /predict` · `POST /admin/reload-model` · `GET /model/info` · `GET /metrics`

## 저장소 구조 및 상세 문서

```text
.
├── src/ais_traffic/      # 공용 전처리, 모델 팩토리, 실제값 기준 평가 유틸리티
├── mlops/                # 학습, 서빙, 승격, 대시보드, Docker 스택, 테스트
├── docs/media/           # 대시보드 캡처 (PNG, GIF, MP4)
├── docs/reports/         # 내보낸 실험 지표 (JSON, CSV)
└── scripts/              # 대시보드 캡처 스크립트
```

- [System overview](docs/system_overview.md) · [Model evolution](docs/model_evolution.md) · [Demo guide](docs/demo.md) · [모델 실험 동반 레포 (AIS-Traffic-Model)](https://github.com/chaeminyoon/AIS-Traffic-Model) · 라이선스: [MIT](LICENSE)
