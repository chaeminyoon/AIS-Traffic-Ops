"""모델 빌드 및 추론 테스트."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


# src/ 패키지를 임포트하기 위해 경로 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@pytest.fixture(scope="module")
def tf():
    """TensorFlow 임포트 (설치되어 있을 때만 실행)."""
    pytest.importorskip("tensorflow")
    import tensorflow as tf
    return tf


class TestModelBuild:
    """모델 빌드 검증."""

    def test_context_last_frame_decoder_output_shape(self, tf):
        """context_last_frame_decoder 모델의 출력 shape이 (B, 66, 66, 2)인지 검증."""
        from ais_traffic.models.short_term import create_short_term_model

        input_shape = (12, 66, 66, 2)
        model = create_short_term_model(
            input_shape=input_shape,
            filters=8,
            learning_rate=0.0001,
            variant="context_last_frame_decoder",
            loss="mse",
        )

        # 더미 데이터로 forward pass
        dummy = np.random.randn(2, *input_shape).astype("float32")
        output = model.predict(dummy, verbose=0)

        assert output.shape == (2, 66, 66, 2), f"Expected (2, 66, 66, 2), got {output.shape}"

    def test_baseline_model_output_shape(self, tf):
        """baseline_flatten_relu 모델의 출력 shape 검증."""
        from ais_traffic.models.short_term import create_short_term_model

        input_shape = (12, 66, 66, 2)
        model = create_short_term_model(
            input_shape=input_shape,
            filters=4,
            learning_rate=0.0001,
            variant="baseline_flatten_relu",
            loss="mse",
        )

        dummy = np.random.randn(2, *input_shape).astype("float32")
        output = model.predict(dummy, verbose=0)
        assert output.shape == (2, 66, 66, 2)

    def test_model_is_trainable(self, tf):
        """모델이 1 epoch 학습 가능한지 검증."""
        from ais_traffic.models.short_term import create_short_term_model

        input_shape = (12, 66, 66, 2)
        model = create_short_term_model(
            input_shape=input_shape,
            filters=4,
            learning_rate=0.001,
            variant="context_last_frame_decoder",
            loss="mse",
        )

        X = np.random.randn(4, *input_shape).astype("float32")
        y = np.random.randn(4, 66, 66, 2).astype("float32")

        history = model.fit(X, y, epochs=1, batch_size=2, verbose=0)
        assert "loss" in history.history
        assert len(history.history["loss"]) == 1

    def test_multihead_context_last_frame_decoder_output_shape(self, tf):
        """multihead_context_last_frame_decoder 모델의 출력 shape 검증."""
        from ais_traffic.models.short_term import create_short_term_model

        input_shape = (12, 66, 66, 2)
        model = create_short_term_model(
            input_shape=input_shape,
            filters=16,
            learning_rate=0.0001,
            variant="multihead_context_last_frame_decoder",
            loss="mse",
            num_heads=4,
            key_dim=4,
        )

        dummy = np.random.randn(2, *input_shape).astype("float32")
        output = model.predict(dummy, verbose=0)
        assert output.shape == (2, 66, 66, 2)

    def test_multihead_model_is_trainable(self, tf):
        """multihead 모델이 1 epoch 학습 가능한지 검증."""
        from ais_traffic.models.short_term import create_short_term_model

        input_shape = (12, 66, 66, 2)
        model = create_short_term_model(
            input_shape=input_shape,
            filters=8,
            learning_rate=0.001,
            variant="multihead_context_last_frame_decoder",
            loss="mse",
            num_heads=2,
            key_dim=4,
        )

        X = np.random.randn(4, *input_shape).astype("float32")
        y = np.random.randn(4, 66, 66, 2).astype("float32")

        history = model.fit(X, y, epochs=1, batch_size=2, verbose=0)
        assert "loss" in history.history
        assert len(history.history["loss"]) == 1

    def test_occupancy_two_head_variants_output_shape(self, tf):
        """occupancy×volume two-head (single + multihead) 출력 shape 검증."""
        from ais_traffic.models.short_term import create_short_term_model

        input_shape = (12, 66, 66, 2)
        loss_cfg = {"positive_weight": 5.0, "false_positive_weight": 2.0,
                    "volume_weight": 0.1, "zero_points": [0.0, 0.0]}
        for variant, kw in (
            ("occupancy_volume_two_head", {}),
            ("multihead_occupancy_volume_two_head", {"num_heads": 4, "key_dim": 4}),
        ):
            model = create_short_term_model(
                input_shape=input_shape, filters=16, learning_rate=0.0001,
                variant=variant, loss="false_positive_volume_mse",
                loss_config=loss_cfg, **kw,
            )
            dummy = np.random.randn(2, *input_shape).astype("float32")
            output = model.predict(dummy, verbose=0)
            assert output.shape == (2, 66, 66, 2), f"{variant}: {output.shape}"
            names = [l.name for l in model.layers]
            assert "occupancy_head" in names and "volume_head" in names

    def test_unsupported_variant_raises(self, tf):
        """지원하지 않는 variant는 ValueError를 발생시켜야 합니다."""
        from ais_traffic.models.short_term import create_short_term_model

        with pytest.raises(ValueError, match="Unsupported"):
            create_short_term_model(
                input_shape=(12, 66, 66, 2),
                filters=4,
                learning_rate=0.0001,
                variant="nonexistent_variant",
            )
