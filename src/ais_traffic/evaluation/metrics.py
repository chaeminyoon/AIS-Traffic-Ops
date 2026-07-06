from __future__ import annotations

import numpy as np


def _r2_score(y_true: np.ndarray, error: np.ndarray) -> float:
    ss_res = float(np.sum(np.square(error)))
    ss_tot = float(np.sum(np.square(y_true - np.mean(y_true))))
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _pearson_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_flat = y_true.reshape(-1)
    pred_flat = y_pred.reshape(-1)
    if float(np.std(true_flat)) == 0.0 or float(np.std(pred_flat)) == 0.0:
        return 0.0
    return float(np.corrcoef(true_flat, pred_flat)[0, 1])


def _top_percent_overlap(y_true: np.ndarray, y_pred: np.ndarray, percent: float = 0.10) -> float:
    true_volume = np.sum(y_true, axis=-1).reshape(y_true.shape[0], -1)
    pred_volume = np.sum(y_pred, axis=-1).reshape(y_pred.shape[0], -1)
    top_k = max(1, int(true_volume.shape[1] * percent))
    overlaps = []
    for true_row, pred_row in zip(true_volume, pred_volume):
        true_top = np.argpartition(true_row, -top_k)[-top_k:]
        pred_top = np.argpartition(pred_row, -top_k)[-top_k:]
        overlaps.append(len(set(true_top).intersection(pred_top)) / top_k)
    return float(np.mean(overlaps))


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _nonzero_hit_rate(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.0) -> float:
    true_nonzero = np.sum(y_true, axis=-1) > threshold
    pred_nonzero = np.sum(y_pred, axis=-1) > threshold
    return float(np.mean(true_nonzero == pred_nonzero))


def _nonzero_detection_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    true_nonzero = np.sum(y_true, axis=-1) > threshold
    pred_nonzero = np.sum(y_pred, axis=-1) > threshold

    true_positive = float(np.sum(true_nonzero & pred_nonzero))
    false_positive = float(np.sum(~true_nonzero & pred_nonzero))
    false_negative = float(np.sum(true_nonzero & ~pred_nonzero))
    true_negative = float(np.sum(~true_nonzero & ~pred_nonzero))

    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)
    return {
        "nonzero_precision": precision,
        "nonzero_recall": recall,
        "nonzero_f1": f1,
        "nonzero_accuracy": _safe_divide(true_positive + true_negative, y_true.shape[0] * y_true.shape[1] * y_true.shape[2]),
        "nonzero_false_positive_rate": _safe_divide(false_positive, false_positive + true_negative),
        "true_nonzero_rate": float(np.mean(true_nonzero)),
        "pred_nonzero_rate": float(np.mean(pred_nonzero)),
    }


def _masked_mae(values: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(values[mask])))


def _sparse_error_metrics(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    channel_error = y_pred - y_true
    channel_positive = y_true > threshold
    true_volume = np.sum(y_true, axis=-1)
    pred_volume = np.sum(y_pred, axis=-1)
    volume_error = pred_volume - true_volume
    cell_positive = true_volume > threshold

    return {
        "positive_channel_mae": _masked_mae(channel_error, channel_positive),
        "zero_channel_mae": _masked_mae(channel_error, ~channel_positive),
        "positive_volume_mae": _masked_mae(volume_error, cell_positive),
        "zero_volume_mae": _masked_mae(volume_error, ~cell_positive),
    }


def _volume_sum_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    true_volume_sum = float(np.sum(np.maximum(np.sum(y_true, axis=-1), 0.0)))
    pred_volume_sum = float(np.sum(np.maximum(np.sum(y_pred, axis=-1), 0.0)))
    volume_sum_ratio = _safe_divide(pred_volume_sum, true_volume_sum)
    return {
        "true_volume_sum": true_volume_sum,
        "pred_volume_sum": pred_volume_sum,
        "volume_sum_ratio": volume_sum_ratio,
        "volume_sum_abs_relative_error": abs(volume_sum_ratio - 1.0),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    error = y_pred - y_true
    metrics = {
        "mse": float(np.mean(np.square(error))),
        "mae": float(np.mean(np.abs(error))),
        "inflow_mse": float(np.mean(np.square(error[..., 0]))),
        "inflow_mae": float(np.mean(np.abs(error[..., 0]))),
        "outflow_mse": float(np.mean(np.square(error[..., 1]))),
        "outflow_mae": float(np.mean(np.abs(error[..., 1]))),
        "r2": _r2_score(y_true, error),
        "correlation": _pearson_correlation(y_true, y_pred),
        "top1_overlap": _top_percent_overlap(y_true, y_pred, percent=0.01),
        "top5_overlap": _top_percent_overlap(y_true, y_pred, percent=0.05),
        "top10_overlap": _top_percent_overlap(y_true, y_pred, percent=0.10),
        "nonzero_hit_rate": _nonzero_hit_rate(y_true, y_pred),
    }
    metrics.update(_nonzero_detection_metrics(y_true, y_pred, threshold=0.5))
    metrics.update(_sparse_error_metrics(y_true, y_pred, threshold=0.5))
    metrics.update(_volume_sum_metrics(y_true, y_pred))
    return metrics
