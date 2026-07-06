#!/usr/bin/env python3
"""전 버전 최종 공정 비교 — 어느 모델도 학습하지 않은 공통 홀드아웃 기준.

공통 홀드아웃 = 341파일(limit=365 실제매칭) 중 마지막 68개(파일 273~340).
 - v6(학습 0~11)/v12·v13(0~95)/v14(0~272) 모두 이 구간 미학습 → 공정.
각 버전을 자기 스케일러·마스크·채널구성으로 예측(클리핑 없이)하고,
R²/SSIM/corr/MAE + F1(기존 0.05 임계 및 스윕 최적 임계) 산출.

사용: python3 final_compare.py --versions 6,12,13,14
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
for p in (str(PROJECT_ROOT / "src"), str(MLOPS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ais_traffic.models.short_term  # noqa: F401
from ais_traffic.data.files import get_inflow_outflow_files
from ais_traffic.data.timeseries import load_windows_from_pairs
from eval_compare import _r2, _ssim
from train import _augment_x

INPUT_DIR = PROJECT_ROOT / "7-1.NP_array_5T"
COMMON_LIMIT = 365      # 실제 341파일 매칭
COMMON_TEST_SPLIT = 0.2  # 마지막 20% = 파일 273~340 (전 모델 미학습)
SEQ, PRED = 12, 1
N_EVAL = 120            # 표본 확대(노이즈 완화)
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.61, 0.01)]


def build_common_holdout():
    inflow, outflow = get_inflow_outflow_files(INPUT_DIR, limit=COMMON_LIMIT)
    n = len(inflow)
    n_test = max(1, int(n * COMMON_TEST_SPLIT))
    test_in, test_out = inflow[-n_test:], outflow[-n_test:]
    per_file = []
    for fi, fo in zip(test_in, test_out):
        x, y = load_windows_from_pairs([fi], [fo], sequence_length=SEQ, prediction_step=PRED)
        if len(x):
            per_file.append((x, y))
    tot = sum(len(x) for x, _ in per_file)
    print(f"공통 홀드아웃: {len(test_in)}개 파일(전체 {n}중 마지막), {tot} windows → {N_EVAL}개 표본")
    return per_file


def f1_at(actual, pred, thr):
    ta, pa = actual > thr, pred > thr
    tp = float(np.sum(ta & pa)); fp = float(np.sum(~ta & pa)); fn = float(np.sum(ta & ~pa))
    p = tp/(tp+fp) if tp+fp > 0 else 0.0
    r = tp/(tp+fn) if tp+fn > 0 else 0.0
    return 2*p*r/(p+r) if p+r > 0 else 0.0


def eval_version(ver, per_file):
    import tensorflow as tf
    vdir = ARTIFACTS_DIR / f"v{ver}"
    model = tf.keras.models.load_model(vdir / "model.keras", compile=False, safe_mode=False)
    si = joblib.load(vdir / "scaler_inflow.pkl")
    so = joblib.load(vdir / "scaler_outflow.pkl")
    add_mask = add_time = False
    mask = None
    cfgp = vdir / "config.yaml"
    if cfgp.exists():
        cfg = yaml.safe_load(cfgp.read_text(encoding="utf-8"))
        add_mask = bool((cfg.get("data") or {}).get("add_mask", False))
        add_time = bool((cfg.get("data") or {}).get("add_time", False))
    if add_mask:
        mask = np.load(vdir / "feature_mask.npy")

    xs, ys = [], []
    for x_raw, y_raw in per_file:
        x = x_raw.astype("float32").copy()
        x[..., 0] = si.transform(x[..., 0].reshape(-1, 1)).reshape(x[..., 0].shape)
        x[..., 1] = so.transform(x[..., 1].reshape(-1, 1)).reshape(x[..., 1].shape)
        xs.append(_augment_x(x, mask, add_time) if (add_mask or add_time) else x)
        ys.append(y_raw)
    X = np.concatenate(xs); Y = np.concatenate(ys)
    if len(X) > N_EVAL:
        idx = np.linspace(0, len(X) - 1, N_EVAL, dtype=int)
        X, Y = X[idx], Y[idx]

    ps = model.predict(X, batch_size=8, verbose=0)
    pin = si.inverse_transform(ps[..., 0].reshape(-1, 1)).reshape(ps[..., 0].shape)
    pout = so.inverse_transform(ps[..., 1].reshape(-1, 1)).reshape(ps[..., 1].shape)

    agg = {k: [] for k in ("r2", "ssim", "corr_in", "corr_out", "mae_in", "mae_out")}
    for i in range(len(Y)):
        tin, tout = Y[i, ..., 0], Y[i, ..., 1]
        # 지표는 기존 관행대로 0.05 클리핑 후 회귀 계산
        pi = np.where(pin[i] < 0.05, 0.0, pin[i])
        po = np.where(pout[i] < 0.05, 0.0, pout[i])
        agg["mae_in"].append(np.mean(np.abs(tin - pi)))
        agg["mae_out"].append(np.mean(np.abs(tout - po)))
        agg["corr_in"].append(np.corrcoef(tin.ravel(), pi.ravel())[0, 1] if np.std(pi) > 0 else 0.0)
        agg["corr_out"].append(np.corrcoef(tout.ravel(), po.ravel())[0, 1] if np.std(po) > 0 else 0.0)
        agg["r2"].append((_r2(tin, pi) + _r2(tout, po)) / 2)
        agg["ssim"].append((_ssim(tin, pi) + _ssim(tout, po)) / 2)
    res = {k: float(np.mean(v)) for k, v in agg.items()}

    # F1: 스윕(클리핑 없는 raw 예측 기준)
    curve = []
    for thr in THRESHOLDS:
        f1s = []
        for i in range(len(Y)):
            f1s.append(f1_at(Y[i, ..., 0], pin[i], thr))
            f1s.append(f1_at(Y[i, ..., 1], pout[i], thr))
        curve.append((thr, float(np.mean(f1s))))
    res["f1_005"] = next(f for t, f in curve if abs(t - 0.05) < 1e-9)
    best_thr, best_f1 = max(curve, key=lambda c: c[1])
    res["f1_best"] = best_f1
    res["best_thr"] = best_thr
    res["channels"] = int(X.shape[-1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", default="6,12,13,14")
    args = ap.parse_args()
    vers = [int(x) for x in args.versions.split(",")]
    per_file = build_common_holdout()
    R = {}
    for v in vers:
        if not (ARTIFACTS_DIR / f"v{v}" / "model.keras").exists():
            print(f"v{v}: 모델 없음, 건너뜀"); continue
        R[v] = eval_version(v, per_file)
        print(f"v{v} 평가 완료 (ch={R[v]['channels']})")

    order = [("R²", "r2", True), ("SSIM", "ssim", True), ("corr_in", "corr_in", True),
             ("corr_out", "corr_out", True), ("MAE_in", "mae_in", False), ("MAE_out", "mae_out", False),
             ("F1@0.05", "f1_005", True), ("F1@best", "f1_best", True)]
    hdr = f"{'지표':<10}" + "".join(f"{'v'+str(v):>11}" for v in R)
    print("\n" + "=" * len(hdr)); print(hdr); print("-" * len(hdr))
    for label, key, higher in order:
        vals = {v: R[v][key] for v in R}
        best = (max if higher else min)(vals.values())
        row = f"{label:<10}"
        for v in R:
            mark = "*" if abs(vals[v] - best) < 1e-9 else " "
            row += f"{vals[v]:>10.4f}{mark}"
        print(row)
    print(f"{'best_thr':<10}" + "".join(f"{R[v]['best_thr']:>11.2f}" for v in R))
    print("=" * len(hdr))
    print("RAW:", json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
