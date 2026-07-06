.PHONY: preprocess train evaluate promote serve test up down build deploy-gcp status reload

# === 설정 ===
CONFIG ?= config/short_term_medium_baseline.yaml
VERSION ?=
GCP_PROJECT ?= $(shell gcloud config get-value project 2>/dev/null)
GCP_REGION ?= asia-northeast3
SERVICE_NAME ?= ais-traffic-api
IMAGE_NAME ?= gcr.io/$(GCP_PROJECT)/$(SERVICE_NAME)

# === 데이터 파이프라인 ===
preprocess:
	python3 preprocess.py --config $(CONFIG)

train:
	python3 train.py --config $(CONFIG)

evaluate:
	python3 evaluate.py $(if $(VERSION),--version $(VERSION),)

# === 모델 관리 ===
promote:
ifndef VERSION
	$(error VERSION이 필요합니다. 사용법: make promote VERSION=2)
endif
	python3 promote.py --version $(VERSION) --gate

promote-force:
ifndef VERSION
	$(error VERSION이 필요합니다. 사용법: make promote-force VERSION=2)
endif
	python3 promote.py --version $(VERSION)

status:
	python3 promote.py --status

rollback:
ifndef VERSION
	$(error VERSION이 필요합니다. 사용법: make rollback VERSION=1)
endif
	python3 promote.py --version $(VERSION)

# === 서빙 ===
serve:
	uvicorn serve:app --host 0.0.0.0 --port 8080 --reload

dashboard:
	uvicorn dashboard:app --host 0.0.0.0 --port 8501 --reload

reload:
	curl -X POST http://localhost:8080/admin/reload-model

health:
	curl http://localhost:8080/health

# === 테스트 ===
test:
	python3 -m pytest tests/ -v

test-e2e:
	python3 test.py

# === Docker ===
build:
	docker-compose build

up:
	docker-compose up -d

down:
	docker-compose down

logs:
	docker-compose logs -f api

# === GCP Cloud Run 배포 ===
deploy-gcp:
ifndef GCP_PROJECT
	$(error GCP_PROJECT가 설정되지 않았습니다. gcloud config set project <PROJECT_ID>)
endif
	@echo "Docker 이미지 빌드 및 GCP 푸시..."
	docker build -t $(IMAGE_NAME) --target serve -f Dockerfile ..
	docker push $(IMAGE_NAME)
	gcloud run deploy $(SERVICE_NAME) \
		--image $(IMAGE_NAME) \
		--region $(GCP_REGION) \
		--platform managed \
		--allow-unauthenticated \
		--memory 1Gi \
		--cpu 1 \
		--max-instances 1 \
		--port 8000

# === 도움말 ===
help:
	@echo "AIS Traffic MLOps Commands"
	@echo "========================="
	@echo ""
	@echo "  make preprocess         전처리 실행"
	@echo "  make train              모델 학습"
	@echo "  make promote VERSION=N  모델 승격 (성능 게이트)"
	@echo "  make status             프로덕션 상태 확인"
	@echo "  make rollback VERSION=N 모델 롤백"
	@echo "  make serve              로컬 서빙 서버 실행"
	@echo "  make reload             서빙 모델 핫 리로드"
	@echo "  make test               테스트 실행"
	@echo "  make up                 Docker 전체 스택 기동"
	@echo "  make down               Docker 전체 스택 중지"
	@echo "  make deploy-gcp         GCP Cloud Run 배포"
