"""전처리 파이프라인 단위 테스트."""
from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler


class TestScalerPersistence:
    """Scaler 저장/로드 일관성 검증."""

    def test_scaler_save_and_load(self, tmp_path):
        """Scaler를 저장 후 로드하면 동일한 변환 결과를 반환해야 합니다."""
        scaler = StandardScaler()
        data = np.random.randn(1000, 1).astype("float32")
        scaler.fit(data)

        # 저장
        path = tmp_path / "scaler.pkl"
        joblib.dump(scaler, path)

        # 로드
        loaded = joblib.load(path)

        test_data = np.array([[1.0], [2.0], [3.0]], dtype="float32")
        np.testing.assert_array_almost_equal(
            scaler.transform(test_data),
            loaded.transform(test_data),
            decimal=6,
        )

    def test_scaler_inverse_consistency(self):
        """transform → inverse_transform이 원본을 복원해야 합니다."""
        scaler = StandardScaler()
        data = np.random.randn(500, 1).astype("float32")
        scaler.fit(data)

        test_data = np.array([[0.5], [1.5], [2.5]], dtype="float32")
        transformed = scaler.transform(test_data)
        recovered = scaler.inverse_transform(transformed)

        np.testing.assert_array_almost_equal(test_data, recovered, decimal=5)


class TestSlidingWindow:
    """슬라이딩 윈도우 생성 검증."""

    def test_window_shape(self):
        """12 타임스텝 시퀀스 + 1스텝 예측의 윈도우 shape 검증."""
        seq_len = 12
        pred_step = 1
        T, H, W = 30, 66, 66

        inflow = np.random.randn(T, H, W).astype("float32")
        outflow = np.random.randn(T, H, W).astype("float32")
        data = np.stack([inflow, outflow], axis=-1)  # (30, 66, 66, 2)

        x_list, y_list = [], []
        sample_count = T - seq_len - pred_step + 1
        for i in range(sample_count):
            x_list.append(data[i : i + seq_len])
            y_list.append(data[i + seq_len + pred_step - 1])

        X = np.array(x_list)
        y = np.array(y_list)

        assert X.shape == (sample_count, seq_len, H, W, 2)
        assert y.shape == (sample_count, H, W, 2)
        assert sample_count == 18  # 30 - 12 - 1 + 1

    def test_window_no_data_leakage(self):
        """윈도우의 X와 y 사이에 데이터 누출이 없어야 합니다."""
        seq_len = 12
        T = 25
        data = np.arange(T).reshape(T, 1, 1, 1).astype("float32")

        for i in range(T - seq_len - 1 + 1):
            x = data[i : i + seq_len]
            y = data[i + seq_len]
            # X의 마지막 타임스텝은 y보다 항상 앞서야 함
            assert x[-1, 0, 0, 0] < y[0, 0, 0]
