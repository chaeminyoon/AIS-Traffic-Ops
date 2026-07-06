from __future__ import annotations

from typing import Any


def _import_keras():
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "TensorFlow is required for model training. Install the train dependencies first."
        ) from exc
    return tf, layers, models


def select_last_timestep(tensor):
    return tensor[:, -1]


def channel_mean(tensor):
    """채널 축 평균 → (B, H, W, 1). CBAM 공간 어텐션용."""
    tf, _, _ = _import_keras()
    return tf.reduce_mean(tensor, axis=-1, keepdims=True)


def channel_max(tensor):
    """채널 축 최대 → (B, H, W, 1). CBAM 공간 어텐션용."""
    tf, _, _ = _import_keras()
    return tf.reduce_max(tensor, axis=-1, keepdims=True)


def spatial_mean(tensor):
    """공간 축(H,W) 평균 → (B, 1, 1, C). CBAM 채널 어텐션용."""
    tf, _, _ = _import_keras()
    return tf.reduce_mean(tensor, axis=[1, 2], keepdims=True)


def spatial_max(tensor):
    """공간 축(H,W) 최대 → (B, 1, 1, C). CBAM 채널 어텐션용."""
    tf, _, _ = _import_keras()
    return tf.reduce_max(tensor, axis=[1, 2], keepdims=True)


def softmax_over_time(tensor):
    """시간축(axis=1) softmax. per-cell 시간 어텐션용. (B,T,H,W,1)."""
    tf, _, _ = _import_keras()
    return tf.nn.softmax(tensor, axis=1)


def weighted_time_sum(tensors):
    """alpha(B,T,H,W,1) × seq(B,T,H,W,F) 를 시간축 합산 → (B,H,W,F)."""
    tf, _, _ = _import_keras()
    alpha, seq = tensors
    return tf.reduce_sum(alpha * seq, axis=1)


def positive_excess_from_zero(tensor, zero_points):
    tf, _, _ = _import_keras()
    channel_zero = tf.reshape(tf.constant(zero_points, dtype=tensor.dtype), (1, 1, 1, -1))
    return tf.nn.relu(tensor - channel_zero)


def add_zero_points(tensor, zero_points):
    tf, _, _ = _import_keras()
    channel_zero = tf.reshape(tf.constant(zero_points, dtype=tensor.dtype), (1, 1, 1, -1))
    return tensor + channel_zero


def _positive_weight_mask(tf, y_true, loss_config: dict[str, Any]):
    positive_weight = float(loss_config.get("positive_weight", 1.0))
    zero_points = loss_config.get("zero_points")
    if zero_points is None:
        positive_mask = tf.cast(y_true > 0.0, y_true.dtype)
    else:
        channel_zero = tf.reshape(tf.constant(zero_points, dtype=y_true.dtype), (1, 1, 1, -1))
        positive_mask = tf.cast(y_true > channel_zero, y_true.dtype)
    return 1.0 + (positive_weight - 1.0) * positive_mask


def _weighted_mse_loss(loss_config: dict[str, Any]):
    tf, _, _ = _import_keras()

    def weighted_mse(y_true, y_pred):
        weights = _positive_weight_mask(tf, y_true, loss_config)
        return tf.reduce_mean(weights * tf.square(y_pred - y_true))

    weighted_mse.__name__ = "weighted_mse"
    return weighted_mse


def _channel_zero_points(tf, dtype, loss_config: dict[str, Any]):
    zero_points = loss_config.get("zero_points")
    if zero_points is None:
        return tf.constant(0.0, dtype=dtype)
    return tf.reshape(tf.constant(zero_points, dtype=dtype), (1, 1, 1, -1))


def _positive_excess(tf, values, loss_config: dict[str, Any]):
    return tf.nn.relu(values - _channel_zero_points(tf, values.dtype, loss_config))


def _false_positive_volume_mse_loss(loss_config: dict[str, Any]):
    tf, _, _ = _import_keras()
    false_positive_weight = float(loss_config.get("false_positive_weight", 1.0))
    volume_weight = float(loss_config.get("volume_weight", 0.01))

    def false_positive_volume_mse(y_true, y_pred):
        weights = _positive_weight_mask(tf, y_true, loss_config)
        base_loss = tf.reduce_mean(weights * tf.square(y_pred - y_true))

        channel_zero = _channel_zero_points(tf, y_true.dtype, loss_config)
        true_zero_mask = tf.cast(y_true <= channel_zero, y_true.dtype)
        false_positive_excess = tf.nn.relu(y_pred - channel_zero)
        false_positive_loss = tf.reduce_mean(true_zero_mask * tf.square(false_positive_excess))

        true_volume = tf.reduce_sum(_positive_excess(tf, y_true, loss_config), axis=(1, 2, 3))
        pred_volume = tf.reduce_sum(_positive_excess(tf, y_pred, loss_config), axis=(1, 2, 3))
        cell_count = tf.cast(tf.reduce_prod(tf.shape(y_true)[1:]), y_true.dtype)
        volume_loss = tf.reduce_mean(tf.square((pred_volume - true_volume) / cell_count))

        return base_loss + false_positive_weight * false_positive_loss + volume_weight * volume_loss

    false_positive_volume_mse.__name__ = "false_positive_volume_mse"
    return false_positive_volume_mse


def _false_positive_volume_bce_loss(loss_config: dict[str, Any]):
    """fp_volume_mse + soft-occupancy BCE 항. 점유(위치) 분류를 직접 최적화."""
    tf, _, _ = _import_keras()
    false_positive_weight = float(loss_config.get("false_positive_weight", 1.0))
    volume_weight = float(loss_config.get("volume_weight", 0.01))
    occupancy_weight = float(loss_config.get("occupancy_weight", 1.0))
    occupancy_alpha = float(loss_config.get("occupancy_alpha", 5.0))
    eps = tf.keras.backend.epsilon()

    def false_positive_volume_bce(y_true, y_pred):
        weights = _positive_weight_mask(tf, y_true, loss_config)
        base_loss = tf.reduce_mean(weights * tf.square(y_pred - y_true))

        channel_zero = _channel_zero_points(tf, y_true.dtype, loss_config)
        true_zero_mask = tf.cast(y_true <= channel_zero, y_true.dtype)
        false_positive_excess = tf.nn.relu(y_pred - channel_zero)
        false_positive_loss = tf.reduce_mean(true_zero_mask * tf.square(false_positive_excess))

        true_volume = tf.reduce_sum(_positive_excess(tf, y_true, loss_config), axis=(1, 2, 3))
        pred_volume = tf.reduce_sum(_positive_excess(tf, y_pred, loss_config), axis=(1, 2, 3))
        cell_count = tf.cast(tf.reduce_prod(tf.shape(y_true)[1:]), y_true.dtype)
        volume_loss = tf.reduce_mean(tf.square((pred_volume - true_volume) / cell_count))

        # soft-occupancy BCE: 예측값을 점유 확률로 변환해 실제 점유와 직접 분류 학습
        true_occ = tf.cast(y_true > channel_zero, y_true.dtype)
        p_occ = tf.sigmoid(occupancy_alpha * (y_pred - channel_zero))
        p_occ = tf.clip_by_value(p_occ, eps, 1.0 - eps)
        bce = -(true_occ * tf.math.log(p_occ) + (1.0 - true_occ) * tf.math.log(1.0 - p_occ))
        occupancy_loss = tf.reduce_mean(bce)

        return (
            base_loss
            + false_positive_weight * false_positive_loss
            + volume_weight * volume_loss
            + occupancy_weight * occupancy_loss
        )

    false_positive_volume_bce.__name__ = "false_positive_volume_bce"
    return false_positive_volume_bce


def _weighted_mse_tversky_loss(loss_config: dict[str, Any]):
    """weighted MSE(크기) + soft-Tversky(위치 겹침). MSE-blur를 깨고 선명한 점유 예측 유도.

    Tversky = TP / (TP + α·FP + β·FN). α<β로 두면 미탐(FN)을 더 벌해 recall↑.
    점유 경계는 zero_points(=실제 교통량 0의 스케일값)를 사용해 eval F1과 정렬.
    """
    tf, _, _ = _import_keras()
    tversky_weight = float(loss_config.get("tversky_weight", 1.0))
    alpha = float(loss_config.get("tversky_alpha", 0.3))  # false positive penalty
    beta = float(loss_config.get("tversky_beta", 0.7))    # false negative penalty (recall)
    sharp = float(loss_config.get("occupancy_alpha", 5.0))
    eps = tf.keras.backend.epsilon()

    def weighted_mse_tversky(y_true, y_pred):
        weights = _positive_weight_mask(tf, y_true, loss_config)
        mse = tf.reduce_mean(weights * tf.square(y_pred - y_true))

        channel_zero = _channel_zero_points(tf, y_true.dtype, loss_config)
        g = tf.cast(y_true > channel_zero, y_true.dtype)            # 실제 점유
        p = tf.sigmoid(sharp * (y_pred - channel_zero))             # soft 예측 점유
        tp = tf.reduce_sum(p * g, axis=[1, 2, 3])
        fp = tf.reduce_sum(p * (1.0 - g), axis=[1, 2, 3])
        fn = tf.reduce_sum((1.0 - p) * g, axis=[1, 2, 3])
        tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)  # 샘플별
        tversky_loss = tf.reduce_mean(1.0 - tversky)

        return mse + tversky_weight * tversky_loss

    weighted_mse_tversky.__name__ = "weighted_mse_tversky"
    return weighted_mse_tversky


def _weighted_huber_loss(loss_config: dict[str, Any]):
    tf, _, _ = _import_keras()
    delta = float(loss_config.get("huber_delta", 1.0))

    def weighted_huber(y_true, y_pred):
        error = y_pred - y_true
        abs_error = tf.abs(error)
        huber = tf.where(abs_error <= delta, 0.5 * tf.square(error), delta * (abs_error - 0.5 * delta))
        weights = _positive_weight_mask(tf, y_true, loss_config)
        return tf.reduce_mean(weights * huber)

    weighted_huber.__name__ = "weighted_huber"
    return weighted_huber


def _get_loss(loss_name: str, loss_config: dict[str, Any] | None = None):
    tf, _, _ = _import_keras()
    loss_config = loss_config or {}
    if loss_name == "mse":
        return tf.keras.losses.MeanSquaredError()
    if loss_name == "huber":
        return tf.keras.losses.Huber(delta=float(loss_config.get("huber_delta", 1.0)))
    if loss_name in {"weighted_mse", "sparse_weighted_mse"}:
        return _weighted_mse_loss(loss_config)
    if loss_name in {"false_positive_volume_mse", "fp_volume_mse", "weighted_mse_fp_volume"}:
        return _false_positive_volume_mse_loss(loss_config)
    if loss_name in {"false_positive_volume_bce", "fp_volume_bce", "occupancy_bce"}:
        return _false_positive_volume_bce_loss(loss_config)
    if loss_name in {"weighted_mse_tversky", "mse_tversky", "tversky"}:
        return _weighted_mse_tversky_loss(loss_config)
    if loss_name in {"weighted_huber", "sparse_weighted_huber"}:
        return _weighted_huber_loss(loss_config)
    raise ValueError(f"Unsupported loss: {loss_name}")


def r_squared(y_true, y_pred):
    """결정계수 R² (1.0 = 완벽 예측). 배치 단위 근사값."""
    tf, _, _ = _import_keras()
    eps = tf.keras.backend.epsilon()
    ss_res = tf.reduce_sum(tf.square(y_true - y_pred))
    ss_tot = tf.reduce_sum(tf.square(y_true - tf.reduce_mean(y_true)))
    return 1.0 - ss_res / (ss_tot + eps)


def ssim(y_true, y_pred):
    """구조적 유사도 SSIM (공간 패턴 일치도, 1.0 = 동일)."""
    tf, _, _ = _import_keras()
    eps = tf.keras.backend.epsilon()
    max_val = tf.reduce_max(y_true) - tf.reduce_min(y_true)
    max_val = tf.maximum(max_val, eps)
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=max_val))


def occupancy_f1(y_true, y_pred):
    """교통 점유(>0) 셀 예측의 F1 점수 (precision·recall 조화평균)."""
    tf, _, _ = _import_keras()
    eps = tf.keras.backend.epsilon()
    true_occ = tf.cast(y_true > 0.0, tf.float32)
    pred_occ = tf.cast(y_pred > 0.0, tf.float32)
    tp = tf.reduce_sum(true_occ * pred_occ)
    fp = tf.reduce_sum((1.0 - true_occ) * pred_occ)
    fn = tf.reduce_sum(true_occ * (1.0 - pred_occ))
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return 2.0 * precision * recall / (precision + recall + eps)


def _compile(model, learning_rate: float, loss: str = "mse", loss_config: dict[str, Any] | None = None):
    tf, _, _ = _import_keras()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=_get_loss(loss, loss_config),
        metrics=["mae", r_squared, ssim, occupancy_f1],
    )
    return model


def create_baseline_flatten_attention_relu_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    loss: str = "mse",
    loss_config: dict[str, Any] | None = None,
):
    _, layers, models = _import_keras()
    inputs = layers.Input(shape=input_shape)
    x = layers.ConvLSTM2D(filters=filters, kernel_size=(3, 3), padding="same", return_sequences=True)(inputs)
    x = layers.BatchNormalization()(x)

    time_steps = input_shape[0]
    features_dim = input_shape[1] * input_shape[2] * filters
    x_reshape = layers.Reshape((time_steps, features_dim))(x)

    e = layers.Dense(filters, activation="tanh")(x_reshape)
    e = layers.Dense(1, activation="linear")(e)
    e = layers.Flatten()(e)
    alpha = layers.Activation("softmax", name="temporal_attention_weights")(e)
    context = layers.Dot(axes=(1, 1), name="temporal_context")([alpha, x_reshape])
    context_map = layers.Reshape((input_shape[1], input_shape[2], filters))(context)

    outputs = layers.Conv2D(filters=2, kernel_size=(3, 3), activation="relu", padding="same")(context_map)
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def create_pooled_attention_linear_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    loss: str = "mse",
    loss_config: dict[str, Any] | None = None,
):
    _, layers, models = _import_keras()
    inputs = layers.Input(shape=input_shape)
    x = layers.ConvLSTM2D(filters=filters, kernel_size=(3, 3), padding="same", return_sequences=True)(inputs)
    x = layers.BatchNormalization()(x)

    pooled = layers.TimeDistributed(layers.GlobalAveragePooling2D(), name="temporal_spatial_pool")(x)
    e = layers.Dense(max(4, filters // 2), activation="tanh")(pooled)
    e = layers.Dense(1, activation="linear")(e)
    e = layers.Flatten()(e)
    alpha = layers.Activation("softmax", name="temporal_attention_weights")(e)

    time_steps = input_shape[0]
    features_dim = input_shape[1] * input_shape[2] * filters
    x_reshape = layers.Reshape((time_steps, features_dim))(x)
    context = layers.Dot(axes=(1, 1), name="temporal_context")([alpha, x_reshape])
    context_map = layers.Reshape((input_shape[1], input_shape[2], filters))(context)

    outputs = layers.Conv2D(filters=2, kernel_size=(3, 3), activation="linear", padding="same")(context_map)
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def _pooled_attention_context(input_shape: tuple[int, int, int, int], filters: int):
    _, layers, _ = _import_keras()
    inputs = layers.Input(shape=input_shape)
    x = layers.ConvLSTM2D(filters=filters, kernel_size=(3, 3), padding="same", return_sequences=True)(inputs)
    x = layers.BatchNormalization()(x)

    pooled = layers.TimeDistributed(layers.GlobalAveragePooling2D(), name="temporal_spatial_pool")(x)
    e = layers.Dense(max(4, filters // 2), activation="tanh")(pooled)
    e = layers.Dense(1, activation="linear")(e)
    e = layers.Flatten()(e)
    alpha = layers.Activation("softmax", name="temporal_attention_weights")(e)

    time_steps = input_shape[0]
    features_dim = input_shape[1] * input_shape[2] * filters
    x_reshape = layers.Reshape((time_steps, features_dim))(x)
    context = layers.Dot(axes=(1, 1), name="temporal_context")([alpha, x_reshape])
    context_map = layers.Reshape((input_shape[1], input_shape[2], filters))(context)
    return inputs, context_map


def _multihead_attention_context(
    input_shape: tuple[int, int, int, int],
    filters: int,
    num_heads: int = 4,
    key_dim: int | None = None,
    num_layers: int = 1,
):
    _, layers, _ = _import_keras()
    inputs = layers.Input(shape=input_shape)
    # ConvLSTM2D를 num_layers 만큼 적층 (모두 return_sequences=True로 시퀀스 유지)
    x = inputs
    for _i in range(max(1, num_layers)):
        x = layers.ConvLSTM2D(filters=filters, kernel_size=(3, 3), padding="same", return_sequences=True)(x)
        x = layers.BatchNormalization()(x)

    pooled = layers.TimeDistributed(layers.GlobalAveragePooling2D(), name="temporal_spatial_pool")(x)

    if key_dim is None:
        key_dim = max(4, filters // num_heads)
    mha_out = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=key_dim, name="temporal_mha",
    )(pooled, pooled)
    mha_out = layers.LayerNormalization(name="mha_layer_norm")(mha_out + pooled)

    e = layers.Dense(max(4, filters // 2), activation="tanh")(mha_out)
    e = layers.Dense(1, activation="linear")(e)
    e = layers.Flatten()(e)
    alpha = layers.Activation("softmax", name="temporal_attention_weights")(e)

    time_steps = input_shape[0]
    features_dim = input_shape[1] * input_shape[2] * filters
    x_reshape = layers.Reshape((time_steps, features_dim))(x)
    context = layers.Dot(axes=(1, 1), name="temporal_context")([alpha, x_reshape])
    context_map = layers.Reshape((input_shape[1], input_shape[2], filters))(context)
    return inputs, context_map


def create_spatial_head_huber_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    loss: str = "huber",
    loss_config: dict[str, Any] | None = None,
):
    _, layers, models = _import_keras()
    inputs, context_map = _pooled_attention_context(input_shape, filters)
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(context_map)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters=filters, kernel_size=(3, 3), activation="relu", padding="same")(x)
    outputs = layers.Conv2D(filters=2, kernel_size=(1, 1), activation="linear", padding="same")(x)
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def create_residual_spatial_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    loss: str = "huber",
    loss_config: dict[str, Any] | None = None,
):
    _, layers, models = _import_keras()
    inputs, context_map = _pooled_attention_context(input_shape, filters)
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(context_map)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters=filters, kernel_size=(3, 3), activation="relu", padding="same")(x)
    delta = layers.Conv2D(filters=2, kernel_size=(1, 1), activation="linear", padding="same", name="delta")(x)
    last_frame = layers.Lambda(select_last_timestep, name="last_input_frame")(inputs)
    outputs = layers.Add(name="residual_prediction")([last_frame, delta])
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def create_context_last_frame_decoder_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    loss: str = "weighted_mse",
    loss_config: dict[str, Any] | None = None,
):
    _, layers, models = _import_keras()
    inputs, context_map = _pooled_attention_context(input_shape, filters)
    last_frame = layers.Lambda(select_last_timestep, name="last_input_frame")(inputs)
    x = layers.Concatenate(name="context_last_frame")([context_map, last_frame])
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(x)
    x = layers.Conv2D(filters=filters, kernel_size=(3, 3), activation="relu", padding="same")(x)
    outputs = layers.Conv2D(filters=2, kernel_size=(1, 1), activation="linear", padding="same")(x)
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def _occupancy_volume_decoder(inputs, context_map, filters: int, zero_points):
    """context_map + 마지막 프레임 → occupancy(sigmoid)×volume(linear) 게이팅 출력."""
    _, layers, _ = _import_keras()
    last_frame = layers.Lambda(select_last_timestep, name="last_input_frame")(inputs)
    x = layers.Concatenate(name="context_last_frame")([context_map, last_frame])
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(x)
    shared = layers.Conv2D(filters=filters, kernel_size=(3, 3), activation="relu", padding="same")(x)

    occupancy = layers.Conv2D(filters=2, kernel_size=(1, 1), activation="sigmoid", padding="same", name="occupancy_head")(
        shared
    )
    volume_raw = layers.Conv2D(filters=2, kernel_size=(1, 1), activation="linear", padding="same", name="volume_head")(
        shared
    )
    volume_excess = layers.Lambda(
        positive_excess_from_zero,
        arguments={"zero_points": zero_points},
        name="volume_excess_from_zero",
    )(volume_raw)
    gated_excess = layers.Multiply(name="occupancy_volume_gate")([occupancy, volume_excess])
    return layers.Lambda(
        add_zero_points,
        arguments={"zero_points": zero_points},
        name="scaled_traffic_output",
    )(gated_excess)


def create_occupancy_volume_two_head_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    loss: str = "false_positive_volume_mse",
    loss_config: dict[str, Any] | None = None,
):
    _, _, models = _import_keras()
    loss_config = loss_config or {}
    zero_points = loss_config.get("zero_points", [0.0, 0.0])

    inputs, context_map = _pooled_attention_context(input_shape, filters)
    outputs = _occupancy_volume_decoder(inputs, context_map, filters, zero_points)
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def create_multihead_occupancy_volume_two_head_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    num_heads: int = 4,
    key_dim: int | None = None,
    loss: str = "false_positive_volume_mse",
    loss_config: dict[str, Any] | None = None,
):
    _, _, models = _import_keras()
    loss_config = loss_config or {}
    zero_points = loss_config.get("zero_points", [0.0, 0.0])

    inputs, context_map = _multihead_attention_context(input_shape, filters, num_heads, key_dim)
    outputs = _occupancy_volume_decoder(inputs, context_map, filters, zero_points)
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def _cbam_block(x, filters: int, reduction_ratio: int = 4):
    """CBAM: 채널 어텐션 × 공간 어텐션. '무엇을·어디를' 강조할지 학습.

    채널: 공간 풀링(avg·max) → 공유 MLP → sigmoid 게이트
    공간: 채널 풀링(avg·max) → 7x7 Conv → sigmoid 위치 마스크
    """
    _, layers, _ = _import_keras()

    # ── 채널 어텐션 ──
    reduced = max(1, filters // reduction_ratio)
    shared_1 = layers.Dense(reduced, activation="relu")
    shared_2 = layers.Dense(filters)
    avg_c = layers.Lambda(spatial_mean, name="cbam_ch_avg")(x)   # (B,1,1,C)
    max_c = layers.Lambda(spatial_max, name="cbam_ch_max")(x)
    ch = layers.Add()([shared_2(shared_1(avg_c)), shared_2(shared_1(max_c))])
    ch = layers.Activation("sigmoid", name="cbam_channel_attention")(ch)
    x = layers.Multiply(name="cbam_channel_gate")([x, ch])

    # ── 공간 어텐션 ──
    avg_s = layers.Lambda(channel_mean, name="cbam_sp_avg")(x)   # (B,H,W,1)
    max_s = layers.Lambda(channel_max, name="cbam_sp_max")(x)
    concat = layers.Concatenate(axis=-1, name="cbam_sp_concat")([avg_s, max_s])
    sa = layers.Conv2D(1, (7, 7), padding="same", activation="sigmoid", name="spatial_attention")(concat)
    return layers.Multiply(name="cbam_spatial_gate")([x, sa])


def create_multihead_cbam_decoder_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    num_heads: int = 4,
    key_dim: int | None = None,
    num_layers: int = 1,
    loss: str = "false_positive_volume_bce",
    loss_config: dict[str, Any] | None = None,
):
    _, layers, models = _import_keras()
    inputs, context_map = _multihead_attention_context(input_shape, filters, num_heads, key_dim, num_layers)
    # 시간 어텐션으로 만든 context에 공간+채널 어텐션 적용 → '어디에 집중할지' 학습
    attended = _cbam_block(context_map, filters)
    last_frame = layers.Lambda(select_last_timestep, name="last_input_frame")(inputs)
    x = layers.Concatenate(name="context_last_frame")([attended, last_frame])
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(x)
    x = layers.Conv2D(filters=filters, kernel_size=(3, 3), activation="relu", padding="same")(x)
    outputs = layers.Conv2D(filters=2, kernel_size=(1, 1), activation="linear", padding="same")(x)
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def _spatial_temporal_context(
    input_shape: tuple[int, int, int, int],
    filters: int,
    num_layers: int = 1,
):
    """공간 구조를 보존하는 per-cell 시간 어텐션 컨텍스트.

    기존 _multihead_attention_context는 GlobalAveragePooling2D로 66×66 공간을
    평균내 프레임당 스칼라 1개 가중치만 학습했다(공간 정보 폐기). 여기서는 셀마다
    독립적인 시점 가중치(softmax over time)를 학습해 '어디에서는 어느 시점이
    중요한지'를 표현하고 공간 구조를 그대로 보존한다.
    """
    _, layers, _ = _import_keras()
    inputs = layers.Input(shape=input_shape)
    x = inputs
    for _i in range(max(1, num_layers)):
        x = layers.ConvLSTM2D(filters=filters, kernel_size=(3, 3), padding="same", return_sequences=True)(x)
        x = layers.BatchNormalization()(x)

    # per-(t, cell) 스칼라 점수 → 시간축 softmax → 셀별 시간 가중치
    score = layers.TimeDistributed(
        layers.Conv2D(1, (1, 1), padding="same"), name="temporal_score"
    )(x)  # (B,T,H,W,1)
    alpha = layers.Lambda(softmax_over_time, name="temporal_attention_weights")(score)
    context_map = layers.Lambda(weighted_time_sum, name="temporal_context")([alpha, x])  # (B,H,W,F)
    return inputs, context_map


def _unet_features(context_map, last_frame, filters: int, height: int, width: int):
    """context + 마지막 프레임 → U-Net(다운/업샘플 + skip) → f채널 특징맵.

    3×3 Conv만 쌓던 평면 디코더는 수용영역이 ~9~13셀에 그쳐 격자 전역 흐름을
    못 봤다. 여기서는 66→33→16으로 다운샘플해 bottleneck에서 격자 전역을 보고,
    skip 연결로 국소 디테일을 복원한다. 66/33의 홀수 차원은 Resizing으로 정합.
    출력 헤드는 호출측에서 부착한다 (단일 linear / occupancy×volume 게이팅).
    """
    _, layers, _ = _import_keras()
    h2, w2 = (height + 1) // 2, (width + 1) // 2  # 66 → 33

    x0 = layers.Concatenate(name="context_last_frame")([context_map, last_frame])

    # ── encoder ──
    e1 = layers.Conv2D(filters, 3, activation="relu", padding="same")(x0)
    e1 = layers.Conv2D(filters, 3, activation="relu", padding="same")(e1)        # skip1 @H
    p1 = layers.MaxPooling2D(2)(e1)                                              # H/2

    e2 = layers.Conv2D(filters * 2, 3, activation="relu", padding="same")(p1)
    e2 = layers.Conv2D(filters * 2, 3, activation="relu", padding="same")(e2)    # skip2 @H/2
    p2 = layers.MaxPooling2D(2)(e2)                                              # H/4

    # ── bottleneck (격자 전역 수용영역) ──
    b = layers.Conv2D(filters * 4, 3, activation="relu", padding="same")(p2)
    b = layers.BatchNormalization()(b)
    b = layers.Conv2D(filters * 4, 3, activation="relu", padding="same")(b)

    # ── decoder + skip ──
    u2 = layers.Conv2DTranspose(filters * 2, 2, strides=2, padding="same")(b)
    u2 = layers.Resizing(h2, w2)(u2)                                            # skip2 차원 정합
    u2 = layers.Concatenate()([u2, e2])
    u2 = layers.Conv2D(filters * 2, 3, activation="relu", padding="same")(u2)
    u2 = layers.Conv2D(filters * 2, 3, activation="relu", padding="same")(u2)

    u1 = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(u2)
    u1 = layers.Resizing(height, width)(u1)                                     # skip1 차원 정합
    u1 = layers.Concatenate()([u1, e1])
    u1 = layers.Conv2D(filters, 3, activation="relu", padding="same")(u1)
    u1 = layers.Conv2D(filters, 3, activation="relu", padding="same")(u1)
    return u1


def _unet_decoder(context_map, last_frame, filters: int, height: int, width: int):
    """U-Net 특징맵 + 단일 linear 1×1 헤드 (v10~12 기존 동작 그대로)."""
    _, layers, _ = _import_keras()
    u1 = _unet_features(context_map, last_frame, filters, height, width)
    return layers.Conv2D(2, 1, activation="linear", padding="same")(u1)


def create_multihead_spatial_unet_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    num_heads: int = 4,
    key_dim: int | None = None,
    num_layers: int = 1,
    loss: str = "false_positive_volume_bce",
    loss_config: dict[str, Any] | None = None,
):
    """공간보존 시간어텐션(#2) + U-Net 디코더(#3) 결합 모델."""
    _, layers, models = _import_keras()
    inputs, context_map = _spatial_temporal_context(input_shape, filters, num_layers)
    last_frame = layers.Lambda(select_last_timestep, name="last_input_frame")(inputs)
    outputs = _unet_decoder(context_map, last_frame, filters, input_shape[1], input_shape[2])
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def create_multihead_spatial_unet_gated_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    num_heads: int = 4,
    key_dim: int | None = None,
    num_layers: int = 1,
    loss: str = "false_positive_volume_bce",
    loss_config: dict[str, Any] | None = None,
):
    """spatial U-Net 백본 + occupancy(sigmoid)×volume 게이팅 이중 헤드.

    단일 linear 헤드는 임계 근처 값이 blur되어 점유 F1이 낮았다(v10~12).
    여기서는 점유 확률을 명시적으로 학습(occupancy head)하고 통행량(volume head)과
    곱해 출력한다 — 점유 결정이 사후 클리핑이 아닌 학습 대상이 된다.
    (v5 occupancy_volume 게이팅 패턴을 강한 백본에 이식.)
    """
    _, layers, models = _import_keras()
    loss_config = loss_config or {}
    zero_points = loss_config.get("zero_points", [0.0, 0.0])

    inputs, context_map = _spatial_temporal_context(input_shape, filters, num_layers)
    last_frame = layers.Lambda(select_last_timestep, name="last_input_frame")(inputs)
    feat = _unet_features(context_map, last_frame, filters, input_shape[1], input_shape[2])

    occupancy = layers.Conv2D(2, 1, activation="sigmoid", padding="same", name="occupancy_head")(feat)
    volume_raw = layers.Conv2D(2, 1, activation="linear", padding="same", name="volume_head")(feat)
    volume_excess = layers.Lambda(
        positive_excess_from_zero,
        arguments={"zero_points": zero_points},
        name="volume_excess_from_zero",
    )(volume_raw)
    gated_excess = layers.Multiply(name="occupancy_volume_gate")([occupancy, volume_excess])
    outputs = layers.Lambda(
        add_zero_points,
        arguments={"zero_points": zero_points},
        name="scaled_traffic_output",
    )(gated_excess)

    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def create_multihead_context_last_frame_decoder_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    num_heads: int = 4,
    key_dim: int | None = None,
    num_layers: int = 1,
    loss: str = "weighted_mse",
    loss_config: dict[str, Any] | None = None,
):
    _, layers, models = _import_keras()
    inputs, context_map = _multihead_attention_context(input_shape, filters, num_heads, key_dim, num_layers)
    last_frame = layers.Lambda(select_last_timestep, name="last_input_frame")(inputs)
    x = layers.Concatenate(name="context_last_frame")([context_map, last_frame])
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters=filters * 2, kernel_size=(3, 3), activation="relu", padding="same")(x)
    x = layers.Conv2D(filters=filters, kernel_size=(3, 3), activation="relu", padding="same")(x)
    outputs = layers.Conv2D(filters=2, kernel_size=(1, 1), activation="linear", padding="same")(x)
    model = models.Model(inputs=inputs, outputs=outputs)
    return _compile(model, learning_rate, loss, loss_config)


def create_short_term_model(
    input_shape: tuple[int, int, int, int],
    filters: int,
    learning_rate: float,
    variant: str = "baseline_flatten_relu",
    loss: str = "mse",
    loss_config: dict[str, Any] | None = None,
    **kwargs,
):
    if variant == "baseline_flatten_relu":
        return create_baseline_flatten_attention_relu_model(input_shape, filters, learning_rate, loss, loss_config)
    if variant == "pooled_attention_linear":
        return create_pooled_attention_linear_model(input_shape, filters, learning_rate, loss, loss_config)
    if variant == "spatial_head_huber":
        return create_spatial_head_huber_model(input_shape, filters, learning_rate, loss, loss_config)
    if variant == "residual_spatial_huber":
        return create_residual_spatial_model(input_shape, filters, learning_rate, loss, loss_config)
    if variant == "context_last_frame_decoder":
        return create_context_last_frame_decoder_model(input_shape, filters, learning_rate, loss, loss_config)
    if variant == "occupancy_volume_two_head":
        return create_occupancy_volume_two_head_model(input_shape, filters, learning_rate, loss, loss_config)
    if variant == "multihead_context_last_frame_decoder":
        return create_multihead_context_last_frame_decoder_model(
            input_shape, filters, learning_rate,
            num_heads=kwargs.get("num_heads", 4),
            key_dim=kwargs.get("key_dim"),
            num_layers=kwargs.get("convlstm_layers", 1),
            loss=loss, loss_config=loss_config,
        )
    if variant == "multihead_occupancy_volume_two_head":
        return create_multihead_occupancy_volume_two_head_model(
            input_shape, filters, learning_rate,
            num_heads=kwargs.get("num_heads", 4),
            key_dim=kwargs.get("key_dim"),
            loss=loss, loss_config=loss_config,
        )
    if variant == "multihead_spatial_unet_gated":
        return create_multihead_spatial_unet_gated_model(
            input_shape, filters, learning_rate,
            num_heads=kwargs.get("num_heads", 4),
            key_dim=kwargs.get("key_dim"),
            num_layers=kwargs.get("convlstm_layers", 1),
            loss=loss, loss_config=loss_config,
        )
    if variant == "multihead_spatial_unet":
        return create_multihead_spatial_unet_model(
            input_shape, filters, learning_rate,
            num_heads=kwargs.get("num_heads", 4),
            key_dim=kwargs.get("key_dim"),
            num_layers=kwargs.get("convlstm_layers", 1),
            loss=loss, loss_config=loss_config,
        )
    if variant == "multihead_cbam_context_decoder":
        return create_multihead_cbam_decoder_model(
            input_shape, filters, learning_rate,
            num_heads=kwargs.get("num_heads", 4),
            key_dim=kwargs.get("key_dim"),
            num_layers=kwargs.get("convlstm_layers", 1),
            loss=loss, loss_config=loss_config,
        )
    raise ValueError(f"Unsupported short-term model variant: {variant}")
