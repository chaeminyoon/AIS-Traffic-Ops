# === Train Stage ===
FROM python:3.10-slim AS train

WORKDIR /app

# 시스템 의존성
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python 의존성
COPY pyproject.toml ./
RUN pip install --no-cache-dir numpy scikit-learn pyyaml joblib \
    && pip install --no-cache-dir tensorflow-cpu==2.15.1 mlflow==2.17.2

COPY src/ ./src/
COPY mlops/ ./mlops/

WORKDIR /app/mlops
CMD ["python3", "train.py"]


# === Serve Stage (Production) ===
FROM python:3.10-slim AS serve

WORKDIR /app

# 최소 시스템 의존성
RUN apt-get update && apt-get install -y --no-install-recommends \
    libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

# Python 의존성 (서빙에 필요한 최소한)
RUN pip install --no-cache-dir \
    "numpy>=1.23.5,<2.0.0" \
    scikit-learn \
    tensorflow-cpu==2.15.1 \
    fastapi==0.115.* \
    uvicorn[standard]==0.32.* \
    prometheus-client \
    prometheus-fastapi-instrumentator \
    pyyaml \
    joblib

# 소스 코드 복사
COPY mlops/serve.py ./serve.py

# Lambda 레이어의 모듈 참조 해결을 위해 모델 패키지 포함
COPY src/ ./src/
ENV PYTHONPATH="/app/src:${PYTHONPATH}"

# 모델 아티팩트 번들 복사 (production 심링크가 가리키는 실제 파일)
# docker build 시 심링크를 따라가므로, 실제 버전 디렉토리 내용이 복사됨
COPY mlops/artifacts/production/ ./artifacts/production/

# Cloud Run은 PORT 환경변수를 통해 포트를 전달
ENV PORT=8000

EXPOSE ${PORT}

# 헬스체크
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

CMD uvicorn serve:app --host 0.0.0.0 --port ${PORT}
