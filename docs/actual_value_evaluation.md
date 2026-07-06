# Actual-Value Based Evaluation

모델 비교 지표는 단순 학습 loss만 사용하지 않고, 실제값(`y_true`)과 예측값(`y_pred`)을 원본 AIS 교통량 스케일로 복원한 뒤 계산했습니다.

## Evaluation Basis

`mlops/eval_compare.py`의 평가 흐름은 다음과 같습니다.

1. 모델별 `eval_sample.npz` 또는 검증 샘플을 로드합니다.
2. 모델이 scaled prediction을 생성합니다.
3. 각 모델 버전에 저장된 `scaler_inflow.pkl`, `scaler_outflow.pkl`로 실제값과 예측값을 inverse transform 합니다.
4. 예측값은 서빙 로직과 동일하게 `0.05` 미만을 0으로 thresholding 합니다.
5. 원본 스케일의 실제 격자와 예측 격자를 비교해 MAE, RMSE, correlation, R2, SSIM, occupancy F1을 계산합니다.

즉 README의 R2, SSIM, F1, MAE 수치는 학습 중 scaled loss가 아니라 실제 교통량 격자를 기준으로 산출한 결과입니다.

## Metrics

| Metric | Meaning | Direction |
|---|---|---|
| MAE Inflow/Outflow | 실제 inflow/outflow 격자와 예측 격자의 평균 절대 오차 | Lower is better |
| Correlation | 실제 격자와 예측 격자의 공간 패턴 상관 | Higher is better |
| R2 | 실제값 대비 예측의 설명력 | Higher is better |
| SSIM | 실제 교통량 맵과 예측 맵의 구조적 유사도 | Higher is better |
| Occupancy F1 | 실제 통항 셀과 예측 통항 셀의 겹침 정도 | Higher is better |

## Actual-Value Result Summary

| Metric | Worst observed | Best observed | Production v16 | v16 vs worst |
|---|---:|---:|---:|---:|
| R2 | v3 0.0511 | v16 0.4972 | 0.4972 | +873.8% |
| SSIM | v3 0.5550 | v16 0.7751 | 0.7751 | +39.6% |
| Occupancy F1 | v3 0.1653 | v15 0.5608 | 0.5485 | +231.7% |
| Inflow MAE | v7 0.0508 | v11 0.0232 | 0.0398 | +21.6% reduction from worst |
| Outflow MAE | v11 0.0759 | v9 0.0191 | 0.0300 | +60.5% reduction from worst |

## Caveat

Early versions used validation samples while later streaming versions include holdout samples. The dashboard labels this evaluation basis as `val` or `holdout`. For cross-version model ranking, R2, SSIM, and occupancy F1 are more informative than raw training loss because architectures and loss functions changed across experiments.
