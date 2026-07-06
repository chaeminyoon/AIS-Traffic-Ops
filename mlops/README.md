# 🚢 AIS 해상교통 예측 — MLOps Pipeline

AIS(Automatic Identification System) 데이터를 활용한 해상교통 단기 예측 모델의 **End-to-End MLOps 파이프라인**입니다.

ConvLSTM + Temporal Attention 기반 딥러닝 모델을 학습하고, 버전 관리 → 자동 평가 → 무중단 배포 → 실시간 모니터링까지 프로덕션 수준의 ML 운영 체계를 구축했습니다.

---

## 🏗️ 시스템 아키텍처

```mermaid
graph TB
    subgraph Data["데이터 파이프라인"]
        A[AIS 원시 데이터<br/>선박 위치/속도] --> B[전처리<br/>preprocess.py]
        B --> C[학습 데이터<br/>66x66 Grid × 5min]
    end

    subgraph Train["학습 파이프라인"]
        C --> D[모델 학습<br/>train.py]
        D --> E[아티팩트 번들<br/>model + scaler + metadata]
        E --> F[MLflow Registry<br/>실험 추적]
    end

    subgraph Deploy["배포 파이프라인"]
        E --> G[성능 게이트<br/>promote.py]
        G -->|통과| H[Production 승격<br/>symlink 전환]
        G -->|미통과| I[거부 / 롤백]
        H --> J[서빙 서버<br/>serve.py]
        J --> K[핫 리로드<br/>/admin/reload-model]
    end

    subgraph Serve["서빙 & 모니터링"]
        J --> L[FastAPI<br/>:8080/predict]
        L --> M[Prometheus<br/>메트릭 수집]
        M --> N[Grafana<br/>대시보드]
        L --> O[추론 로그<br/>SQLite]
    end

    subgraph CICD["CI/CD"]
        P[GitHub Push] --> Q[GitHub Actions]
        Q --> R[Lint + Test]
        R --> S[Smoke Train]
        S --> T[Docker Build]
        T --> U[Cloud Run 배포]
    end
```

---

## 📊 프로덕션 모델

| 항목 | 값 |
|------|-----|
| **모델** | ConvLSTM + Temporal Attention + Context Last-Frame Decoder |
| **변형** | `context_last_frame_decoder` |
| **파라미터** | 8,003 (31KB) |
| **입력** | 12 타임스텝 × 66×66 Grid × 2채널 (Inflow/Outflow) |
| **출력** | 다음 타임스텝 66×66 Grid × 2채널 예측 |
| **손실 함수** | False-Positive Volume MSE (커스텀) |
| **Val MAE** | 0.141 |
| **학습 Epochs** | 50 |

---

## 🚀 Quick Start

### 로컬 실행 (Docker Compose)

```bash
cd mlops

# 전체 스택 기동 (API + Prometheus + Grafana + MLflow)
docker-compose up -d

# 상태 확인
curl http://localhost:8080/health
curl http://localhost:8080/model/info

# 추론 테스트
python3 test.py

# 대시보드 접속
# Grafana: http://localhost:3000 (admin/admin)
# MLflow:  http://localhost:5000
# Prometheus: http://localhost:9090
```

### 로컬 실행 (Docker 없이)

```bash
cd mlops

# 1. 전처리
make preprocess

# 2. 학습
make train

# 3. 모델 승격
make promote VERSION=1

# 4. 서빙
make serve

# 5. 프로덕션 상태 확인
make status
```

---

## 🔄 모델 교체 플로우

```bash
# 1. 새 모델 학습 → 자동으로 v{N+1} 생성
python3 train.py --config config/short_term_medium_baseline.yaml

# 2. 성능 비교 후 승격 (val_loss, val_mae 기준 5% 이내)
python3 promote.py --version 2 --gate

# 3. 서빙 서버에 핫 리로드 요청 (재시작 없음!)
curl -X POST http://localhost:8080/admin/reload-model

# 롤백이 필요할 때
python3 promote.py --version 1
curl -X POST http://localhost:8080/admin/reload-model
```

### 버전 관리 구조

```
artifacts/
├── v1/                     ← 버전 1 번들
│   ├── model.keras
│   ├── scaler_inflow.pkl
│   ├── scaler_outflow.pkl
│   ├── metadata.json       ← config + 성능 메트릭
│   └── history.json
├── v2/                     ← 버전 2 번들
│   └── ...
├── production → v2         ← 프로덕션 심링크
└── registry.json           ← 전체 버전 레지스트리
```

---

## ☁️ GCP Cloud Run 배포

```bash
# GCP 프로젝트 설정
gcloud config set project YOUR_PROJECT_ID

# 배포
make deploy-gcp

# 또는 수동으로
docker build -t gcr.io/YOUR_PROJECT/ais-traffic-api --target serve -f Dockerfile ..
docker push gcr.io/YOUR_PROJECT/ais-traffic-api
gcloud run deploy ais-traffic-api \
  --image gcr.io/YOUR_PROJECT/ais-traffic-api \
  --region asia-northeast3 \
  --allow-unauthenticated \
  --memory 1Gi --cpu 1 --max-instances 1
```

---

## 🔁 자동 재학습

GitHub Actions를 통한 자동 재학습을 지원합니다:

- **수동 트리거**: GitHub UI에서 "Run workflow" 버튼
- **스케줄**: `.github/workflows/retrain.yml`에서 cron 수정

```yaml
schedule:
  - cron: '0 3 1 * *'  # 매월 1일 03:00 UTC
```

---

## 🧪 테스트

```bash
cd mlops
python3 -m pytest tests/ -v
```

| 테스트 | 검증 내용 |
|--------|-----------|
| `test_preprocess.py` | Scaler 일관성, 슬라이딩 윈도우 shape |
| `test_model.py` | 모델 빌드, forward pass, 학습 가능성 |
| `test_serve.py` | API 엔드포인트 (/health, /predict, /model/info) |
| `test_model_bundle.py` | 아티팩트 번들 완전성, 레지스트리 일관성 |

---

## 📈 모니터링

Grafana 대시보드를 통해 실시간 모니터링:

| 패널 | 메트릭 |
|------|--------|
| 모델 버전 | `model_version` |
| 추론 QPS | `http_requests_total` |
| 응답 지연시간 | `http_request_duration_seconds` (p50/p95/p99) |
| Inflow/Outflow 예측 | `model_pred_inflow_mean`, `model_pred_outflow_mean` |
| Data Drift | `model_mean_inflow`, `model_mean_outflow` 시계열 변화 |

---

## 🛠️ 기술 스택

| 영역 | 기술 |
|------|------|
| **모델** | TensorFlow 2.15, ConvLSTM2D, Temporal Attention |
| **서빙** | FastAPI, Uvicorn |
| **실험 추적** | MLflow |
| **모니터링** | Prometheus, Grafana |
| **컨테이너** | Docker, Docker Compose |
| **CI/CD** | GitHub Actions |
| **클라우드** | GCP Cloud Run |
| **테스트** | pytest |

---

## 📁 프로젝트 구조

```
mlops/
├── Dockerfile                          # 멀티스테이지 (train/serve)
├── docker-compose.yml                  # 전체 스택 오케스트레이션
├── Makefile                            # 워크플로우 자동화
├── README.md                           # 이 문서
│
├── config/                             # 학습 설정
│   ├── short_term_medium_baseline.yaml # smoke/dev용 (3 epoch)
│   └── short_term_production_v1.yaml   # 프로덕션 재현용 (50 epoch)
│
├── preprocess.py                       # 데이터 전처리
├── train.py                            # 모델 학습 + 버전 관리
├── promote.py                          # 모델 승격/롤백
├── serve.py                            # 서빙 API + 핫 리로드
├── test.py                             # E2E 추론 테스트
├── migrate_v1.py                       # 초기 마이그레이션 (일회성)
│
├── tests/                              # pytest 테스트 스위트
│   ├── conftest.py
│   ├── test_preprocess.py
│   ├── test_model.py
│   ├── test_serve.py
│   └── test_model_bundle.py
│
├── monitoring/                         # 모니터링 설정
│   ├── prometheus.yml
│   └── grafana/
│       ├── dashboards/
│       │   └── ais-traffic-dashboard.json
│       └── provisioning/
│           ├── datasources/prometheus.yml
│           └── dashboards/dashboards.yml
│
├── artifacts/                          # 버전별 아티팩트 번들
│   ├── v1/
│   ├── production -> v1
│   └── registry.json
│
└── data/                               # 전처리 데이터
    └── processed/
```
