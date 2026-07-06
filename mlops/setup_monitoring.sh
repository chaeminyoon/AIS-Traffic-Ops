#!/bin/bash
set -e

echo "=== Prometheus & Grafana 모니터링 환경 구축 시작 ==="

# 1. 모니터링 폴더 생성
MONITORING_DIR="monitoring"
mkdir -p "$MONITORING_DIR"
cd "$MONITORING_DIR"

# 2. Prometheus 다운로드 및 압축 해제
if [ ! -f "prometheus" ]; then
    echo "Prometheus 다운로드 중..."
    wget -q https://github.com/prometheus/prometheus/releases/download/v2.51.1/prometheus-2.51.1.linux-amd64.tar.gz
    echo "Prometheus 압축 해제 중..."
    tar -xzf prometheus-2.51.1.linux-amd64.tar.gz --strip-components=1
    rm prometheus-2.51.1.linux-amd64.tar.gz
    echo "Prometheus 설치 완료."
else
    echo "Prometheus가 이미 설치되어 있습니다."
fi

# 3. prometheus.yml 설정 파일 생성
cat << 'EOF' > prometheus.yml
global:
  scrape_interval: 5s

scrape_configs:
  - job_name: 'ais-traffic-api'
    static_configs:
      - targets: ['localhost:8000']
EOF
echo "prometheus.yml 설정 작성 완료."

# 4. Grafana 다운로드 및 압축 해제 (별도 디렉토리)
if [ ! -d "grafana" ]; then
    echo "Grafana 다운로드 중..."
    wget -q https://dl.grafana.com/enterprise/release/grafana-enterprise-10.4.2.linux-amd64.tar.gz
    echo "Grafana 압축 해제 중..."
    mkdir -p grafana
    tar -xzf grafana-enterprise-10.4.2.linux-amd64.tar.gz -C grafana --strip-components=1
    rm grafana-enterprise-10.4.2.linux-amd64.tar.gz
    echo "Grafana 설치 완료."
else
    echo "Grafana가 이미 설치되어 있습니다."
fi

echo "=== 모든 모니터링 도구 다운로드 및 설치 완료 ==="
echo "실행 방법:"
echo "1) Prometheus 기동: cd mlops/monitoring && ./prometheus --config.file=prometheus.yml --web.listen-address='0.0.0.0:9090'"
echo "2) Grafana 기동: cd mlops/monitoring/grafana/bin && ./grafana-server web"
