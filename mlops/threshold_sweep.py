#!/usr/bin/env python3
"""점유 임계값 스윕 — 재학습 없이 F1 최적 임계를 찾는다.

동일 raw 홀드아웃(120파일 중 마지막 24)을 버전별 자체 스케일러·채널구성으로
예측(클리핑 없이)한 뒤 thr ∈ [0.01, 0.30] 스윕으로 F1/precision/recall 곡선을
계산하고 artifacts/v{N}/threshold_sweep.json 에 저장한다.

사용:
  python3 threshold_sweep.py --versions 6,12,13
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml

MLOPS_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = MLOPS_DIR / "artifacts"
PROJECT_ROOT = MLOPS_DIR.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(MLOPS_DIR) not in sys.path:
    sys.path.insert(0, str(MLOPS_DIR))

import ais_traffic.models.short_term  # noqa: F401  (Lambda 역직렬화)
from ais_traffic.data.files import get_inflow_outflow_files
from ais_traffic.data.timeseries import load_windows_from_pairs
from train import _augment_x  # 학습과 동일한 채널 증강 (mask/time 정합 보장)

FILE_LIMIT = 120
TEST_SPLIT = 0.2
SEQ, PRED = 12, 1
N_EVAL = 60
THRESHOLDS = [round(t, 2) for t in np.arange(0.01, 0.81, 0.01)]


def build_raw_holdout():
    """raw 홀드아웃 windows (파일별 분리 유지 — 시간채널 정합용)."""
    input_dir = PROJECT_ROOT / "7-1.NP_array_5T"
    inflow, outflow = get_inflow_outflow_files(input_dir, limit=FILE_LIMIT)
    n_test = max(1, int(len(inflow) * TEST_SPLIT))
    test_in, test_out = inflow[-n_test:], outflow[-n_test:]
    per_file = []
    for fi, fo in zip(test_in, test_out):
        x, y = load_windows_from_pairs([fi], [fo], sequence_length=SEQ, prediction_step=PRED)
        if len(x):
            per_file.append((x, y))
    print(f"홀드아웃: {len(test_in)}개 파일, {sum(len(x) for x, _ in per_file)} windows")
    return per_file


def prf(actual, pred, thr):
    """(precision, recall, f1) — eval_compare._occupancy_f1과 동일 정의."""
    ta, pa = actual > thr, pred > thr
    tp = float(np.sum(ta & pa))
    fp = float(np.sum(~ta & pa))
    fn = float(np.sum(ta & ~pa))
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def sweep_version(ver: int, per_file):
    import tensorflow as tf

    vdir = ARTIFACTS_DIR / f"v{ver}"
    model = tf.keras.models.load_model(vdir / "model.keras", compile=False, safe_mode=False)
    si = joblib.load(vdir / "scaler_inflow.pkl")
    so = joblib.load(vdir / "scaler_outflow.pkl")

    # 버전 config에서 채널 증강 여부 확인
    add_mask = add_time = False
    mask = None
    cfg_path = vdir / "config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        add_mask = bool((cfg.get("data") or {}).get("add_mask", False))
        add_time = bool((cfg.get("data") or {}).get("add_time", False))
    if add_mask:
        mask = np.load(vdir / "feature_mask.npy")

    # 파일별 스케일 + 증강 (학습 파이프라인과 동일 경로)
    xs, ys = [], []
    for x_raw, y_raw in per_file:
        x = x_raw.astype("float32").copy()
        x[..., 0] = si.transform(x[..., 0].reshape(-1, 1)).reshape(x[..., 0].shape)
        x[..., 1] = so.transform(x[..., 1].reshape(-1, 1)).reshape(x[..., 1].shape)
        xs.append(_augment_x(x, mask, add_time) if (add_mask or add_time) else x)
        ys.append(y_raw)  # y는 raw 그대로 (평가도 raw 기준)
    X = np.concatenate(xs, axis=0)
    Y = np.concatenate(ys, axis=0)
    if len(X) > N_EVAL:
        idx = np.linspace(0, len(X) - 1, N_EVAL, dtype=int)
        X, Y = X[idx], Y[idx]

    # 클리핑 없는 raw 예측
    pred_s = model.predict(X, batch_size=8, verbose=0)
    pin = si.inverse_transform(pred_s[..., 0].reshape(-1, 1)).reshape(pred_s[..., 0].shape)
    pout = so.inverse_transform(pred_s[..., 1].reshape(-1, 1)).reshape(pred_s[..., 1].shape)

    curve = []
    for thr in THRESHOLDS:
        ps, rs, f1s = [], [], []
        for i in range(len(Y)):
            for tch, pch in ((Y[i, ..., 0], pin[i]), (Y[i, ..., 1], pout[i])):
                p, r, f1 = prf(tch, pch, thr)
                ps.append(p); rs.append(r); f1s.append(f1)
        curve.append({"thr": thr, "precision": float(np.mean(ps)),
                      "recall": float(np.mean(rs)), "f1": float(np.mean(f1s))})

    best = max(curve, key=lambda c: c["f1"])
    at005 = next((c for c in curve if abs(c["thr"] - 0.05) < 1e-9), None)
    result = {
        "version": ver, "num_samples": int(len(Y)),
        "channels": int(X.shape[-1]),
        "best": best, "f1_at_0.05": at005, "curve": curve,
    }
    with open(vdir / "threshold_sweep.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"v{ver}: best thr={best['thr']:.2f} → F1 {best['f1']:.4f} "
          f"(P {best['precision']:.3f} / R {best['recall']:.3f}) | "
          f"기존 0.05 기준 F1 {at005['f1']:.4f}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default="6,12", help="쉼표구분 버전 목록 (예: 6,12,13)")
    args = ap.parse_args()
    per_file = build_raw_holdout()
    for v in [int(x) for x in args.versions.split(",")]:
        if not (ARTIFACTS_DIR / f"v{v}" / "model.keras").exists():
            print(f"v{v}: model.keras 없음, 건너뜀")
            continue
        sweep_version(v, per_file)


if __name__ == "__main__":
    main()
