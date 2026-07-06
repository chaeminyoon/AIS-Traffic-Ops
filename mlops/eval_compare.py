#!/usr/bin/env python3
"""모델 버전별 예측 비교 데이터를 생성하여 JSON으로 저장합니다.

각 모델 버전에 대해 검증 데이터의 샘플 N개를 추론하고,
예측값/실제값 격자를 artifacts/v{ver}/eval_compare.json 으로 저장합니다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

project_root = Path(__file__).resolve().parent.parent
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))

MLOPS_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = MLOPS_DIR / "artifacts"
NUM_SAMPLES = 10


def _r2(actual, pred):
    """결정계수 R² (1.0 = 완벽). 실제 스케일 기준."""
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    if ss_tot <= 0:
        return 0.0
    ss_res = np.sum((actual - pred) ** 2)
    return float(1.0 - ss_res / ss_tot)


def _ssim(actual, pred):
    """구조적 유사도 SSIM (0~1). tf.image.ssim 사용."""
    import tensorflow as tf
    max_val = float(max(actual.max(), pred.max()))
    if max_val <= 0:
        return 1.0  # 둘 다 빈 격자 → 동일
    a_t = tf.constant(actual.reshape(1, 66, 66, 1), dtype=tf.float32)
    p_t = tf.constant(pred.reshape(1, 66, 66, 1), dtype=tf.float32)
    return float(tf.image.ssim(a_t, p_t, max_val=max_val)[0])


def _occupancy_f1(actual, pred, thr=0.05):
    """교통 점유(>thr) 셀 예측의 F1 점수.

    실제·예측 모두 동일 임계값(thr)으로 점유를 판정한다. (비대칭 비교 방지 —
    과거엔 actual>0 vs pred≥0.05로 기준이 어긋나 F1이 인위적으로 낮게 나왔다.)
    """
    true_occ = actual > thr
    pred_occ = pred > thr
    tp = float(np.sum(true_occ & pred_occ))
    fp = float(np.sum(~true_occ & pred_occ))
    fn = float(np.sum(true_occ & ~pred_occ))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if (precision + recall) <= 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def evaluate_version(ver_dir: Path, X_val, y_val, indices, eval_source: str | None = None):
    import tensorflow as tf

    ver_name = ver_dir.name
    model_path = ver_dir / "model.keras"
    si_path = ver_dir / "scaler_inflow.pkl"
    so_path = ver_dir / "scaler_outflow.pkl"
    if not model_path.exists():
        print(f"  {ver_name}: model.keras 없음, 건너뜀")
        return

    print(f"\n=== {ver_name} 평가 중 ===")
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
    si = joblib.load(si_path)
    so = joblib.load(so_path)

    samples = []
    for idx in indices:
        x_sample = X_val[idx:idx+1]
        y_true_scaled = y_val[idx]

        pred_scaled = model.predict(x_sample, verbose=0)[0]

        y_true_in = si.inverse_transform(y_true_scaled[..., 0].reshape(-1, 1)).reshape(66, 66)
        y_true_out = so.inverse_transform(y_true_scaled[..., 1].reshape(-1, 1)).reshape(66, 66)
        pred_in = si.inverse_transform(pred_scaled[..., 0].reshape(-1, 1)).reshape(66, 66)
        pred_out = so.inverse_transform(pred_scaled[..., 1].reshape(-1, 1)).reshape(66, 66)

        pred_in = np.where(pred_in < 0.05, 0.0, pred_in)
        pred_out = np.where(pred_out < 0.05, 0.0, pred_out)

        diff_in = np.abs(y_true_in - pred_in)
        diff_out = np.abs(y_true_out - pred_out)

        samples.append({
            "index": int(idx),
            "actual_inflow": y_true_in.round(4).tolist(),
            "actual_outflow": y_true_out.round(4).tolist(),
            "pred_inflow": pred_in.round(4).tolist(),
            "pred_outflow": pred_out.round(4).tolist(),
            "stats": {
                "mae_inflow": float(np.mean(diff_in)),
                "mae_outflow": float(np.mean(diff_out)),
                "rmse_inflow": float(np.sqrt(np.mean(diff_in**2))),
                "rmse_outflow": float(np.sqrt(np.mean(diff_out**2))),
                "max_err_inflow": float(np.max(diff_in)),
                "max_err_outflow": float(np.max(diff_out)),
                "nonzero_actual": int(np.count_nonzero(y_true_in) + np.count_nonzero(y_true_out)),
                "nonzero_pred": int(np.count_nonzero(pred_in) + np.count_nonzero(pred_out)),
                "corr_inflow": float(np.corrcoef(y_true_in.ravel(), pred_in.ravel())[0, 1]) if np.std(pred_in) > 0 else 0.0,
                "corr_outflow": float(np.corrcoef(y_true_out.ravel(), pred_out.ravel())[0, 1]) if np.std(pred_out) > 0 else 0.0,
                "r2_inflow": _r2(y_true_in, pred_in),
                "r2_outflow": _r2(y_true_out, pred_out),
                "ssim_inflow": _ssim(y_true_in, pred_in),
                "ssim_outflow": _ssim(y_true_out, pred_out),
                "f1_inflow": _occupancy_f1(y_true_in, pred_in),
                "f1_outflow": _occupancy_f1(y_true_out, pred_out),
            },
        })
        print(f"  sample {idx}: MAE in={np.mean(diff_in):.4f} out={np.mean(diff_out):.4f}")

    def _smean(key):
        return float(np.mean([s["stats"][key] for s in samples]))

    result = {
        "version": ver_name,
        "num_samples": len(samples),
        "sample_indices": indices,
        "eval_source": eval_source,  # 평가 데이터 출처 (eval_sample.npz=홀드아웃 / train_val_data.npz=val)
        "grid_size": [66, 66],
        "overall_stats": {
            "mean_mae_inflow": _smean("mae_inflow"),
            "mean_mae_outflow": _smean("mae_outflow"),
            "mean_corr_inflow": _smean("corr_inflow"),
            "mean_corr_outflow": _smean("corr_outflow"),
            "mean_r2": float(np.mean([s["stats"]["r2_inflow"] + s["stats"]["r2_outflow"] for s in samples]) / 2),
            "mean_ssim": float(np.mean([s["stats"]["ssim_inflow"] + s["stats"]["ssim_outflow"] for s in samples]) / 2),
            "mean_f1": float(np.mean([s["stats"]["f1_inflow"] + s["stats"]["f1_outflow"] for s in samples]) / 2),
        },
        "samples": samples,
    }

    out_path = ver_dir / "eval_compare.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    print(f"  저장 완료: {out_path} ({out_path.stat().st_size/1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, default=None, help="특정 버전만 평가 (예: --version 4)")
    args = parser.parse_args()

    # 홀드아웃 평가셋(eval_sample.npz)이 있으면 우선 사용, 없으면 train_val로 폴백
    eval_path = MLOPS_DIR / "data" / "processed" / "eval_sample.npz"
    if not eval_path.exists():
        eval_path = MLOPS_DIR / "data" / "processed" / "train_val_data.npz"
    npz = np.load(eval_path)
    X_val, y_val = npz["X_val"], npz["y_val"]
    print(f"평가 데이터: {eval_path.name} → X_val {X_val.shape}, y_val {y_val.shape}")

    n_pick = min(60, len(X_val)) if eval_path.name == "eval_sample.npz" else NUM_SAMPLES
    indices = np.linspace(0, len(X_val) - 1, n_pick, dtype=int).tolist()

    if args.version is not None:
        ver_dir = ARTIFACTS_DIR / f"v{args.version}"
        if not ver_dir.is_dir():
            print(f"v{args.version} 디렉토리가 없습니다.", file=sys.stderr)
            sys.exit(1)
        evaluate_version(ver_dir, X_val, y_val, indices, eval_source=eval_path.name)
    else:
        for ver_dir in sorted(ARTIFACTS_DIR.iterdir()):
            if not ver_dir.is_dir() or not ver_dir.name.startswith("v"):
                continue
            if ver_dir.is_symlink():
                continue
            evaluate_version(ver_dir, X_val, y_val, indices, eval_source=eval_path.name)

    print("\n전체 완료!")


if __name__ == "__main__":
    main()
