#!/usr/bin/env python3
"""AIS 단기 교통 예측 모델 학습 스크립트 (MLOps 버전 관리 통합).

주요 변경:
- 버전별 아티팩트 번들 저장 (artifacts/v{N}/)
- 모델 + Scaler + metadata.json을 하나의 번들로 관리
- MLflow Model Registry 연동
- 자동 버전 번호 부여
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the short-term AIS traffic model.")
    parser.add_argument("--config", default="config/short_term_medium_baseline.yaml")
    parser.add_argument("--version", type=int, default=None, help="수동 버전 번호 지정 (기본: 자동 증가)")
    parser.add_argument("--auto-promote", action="store_true", help="학습 완료 후 자동으로 프로덕션 승격")
    return parser.parse_args()


def _resolve_monitor_mode(monitor: str, explicit_mode: str | None = None) -> str:
    if explicit_mode:
        return explicit_mode
    return "max" if any(t in monitor for t in ("acc", "r_squared", "ssim", "f1")) else "min"


def get_next_version(artifacts_dir: Path) -> int:
    """artifacts/ 디렉토리에서 다음 버전 번호를 결정합니다."""
    existing = []
    for d in artifacts_dir.iterdir():
        if d.is_dir() and d.name.startswith("v"):
            try:
                existing.append(int(d.name[1:]))
            except ValueError:
                continue
    return max(existing, default=0) + 1


def build_model(model_cfg: dict, input_shape: tuple):
    """src/ais_traffic/models에서 모델을 빌드합니다."""
    # 프로젝트 루트를 sys.path에 추가하여 src 패키지 임포트 가능
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root / "src") not in sys.path:
        sys.path.insert(0, str(project_root / "src"))

    from ais_traffic.models.short_term import create_short_term_model

    variant = model_cfg.get("variant", "context_last_frame_decoder")
    filters = int(model_cfg.get("convlstm_filters", 8))
    lr = float(model_cfg.get("learning_rate", 0.0001))
    loss = model_cfg.get("loss", "mse")

    # loss_config 구성
    loss_config = {}
    for key in ("positive_weight", "false_positive_weight", "volume_weight", "huber_delta",
                "zero_points", "occupancy_weight", "occupancy_alpha",
                "tversky_weight", "tversky_alpha", "tversky_beta"):
        if key in model_cfg:
            loss_config[key] = model_cfg[key]

    model_kwargs = {}
    for key in ("num_heads", "key_dim", "convlstm_layers"):
        if key in model_cfg:
            model_kwargs[key] = int(model_cfg[key])

    return create_short_term_model(
        input_shape=input_shape,
        filters=filters,
        learning_rate=lr,
        variant=variant,
        loss=loss,
        loss_config=loss_config if loss_config else None,
        **model_kwargs,
    )


def _scaled_zero(scaler) -> float:
    """StandardScaler 기준 원시 0의 스케일값. BCE 점유 임계(zero_points) 정렬용."""
    return float(scaler.transform(np.array([[0.0]]))[0, 0])


FRAMES_PER_DAY = 288  # 5분 간격 × 24h


def _build_occupancy_mask(inflow_files, outflow_files, max_ts) -> "np.ndarray":
    """train 파일에서 셀별 점유빈도(0~1) 맵 계산 → 항로/육지 prior (정적 입력 채널)."""
    occ = None
    total = 0
    for inf_p, out_p in zip(inflow_files, outflow_files):
        inf = np.load(inf_p)
        out = np.load(out_p)
        if max_ts is not None:
            inf, out = inf[:max_ts], out[:max_ts]
        o = ((inf > 0) | (out > 0)).sum(axis=0).astype(np.float64)
        occ = o if occ is None else occ + o
        total += inf.shape[0]
    return (occ / max(1, total)).astype("float32")  # (H, W)


def _augment_x(x_scaled, mask, add_time):
    """단일 파일의 windows(x_scaled: (n,seq,H,W,2), 파일 첫 프레임=0)에 추가 채널 concat.

    window i, timestep j → 파일내 프레임 = i + j (일 단위 파일이므로 0..287).
    시간 채널은 time-of-day의 sin/cos를 공간 전체에 broadcast.
    """
    n, s, H, W, _ = x_scaled.shape
    feats = [x_scaled]
    if mask is not None:
        feats.append(np.broadcast_to(mask[None, None, :, :, None], (n, s, H, W, 1)).astype("float32"))
    if add_time:
        frame = (np.arange(n)[:, None] + np.arange(s)[None, :]).astype("float32")  # (n,s)
        ang = 2.0 * np.pi * frame / FRAMES_PER_DAY
        ones = np.ones((1, 1, H, W, 1), dtype="float32")
        feats.append(np.sin(ang)[:, :, None, None, None] * ones)
        feats.append(np.cos(ang)[:, :, None, None, None] * ones)
    return np.concatenate(feats, axis=-1).astype("float32")


def _augmented_generator(inflow_files, outflow_files, seq_len, pred_step, batch_size,
                         si, so, mask, add_time, max_ts, shuffle_files, seed):
    """파일별 windows를 스케일 + 채널 증강하여 배치 yield (시간 채널 정합 위해 파일 단위 처리)."""
    from ais_traffic.data.timeseries import load_windows_from_pairs
    rng = np.random.default_rng(seed)
    order = np.arange(len(inflow_files))
    if shuffle_files:
        rng.shuffle(order)
    for idx in order:
        x, y = load_windows_from_pairs(
            [inflow_files[idx]], [outflow_files[idx]],
            sequence_length=seq_len, prediction_step=pred_step, max_timesteps_per_file=max_ts,
        )
        if len(x) == 0:
            continue
        x = x.astype("float32").copy()
        y = y.astype("float32").copy()
        x[..., 0] = si.transform(x[..., 0].reshape(-1, 1)).reshape(x[..., 0].shape)
        x[..., 1] = so.transform(x[..., 1].reshape(-1, 1)).reshape(x[..., 1].shape)
        y[..., 0] = si.transform(y[..., 0].reshape(-1, 1)).reshape(y[..., 0].shape)
        y[..., 1] = so.transform(y[..., 1].reshape(-1, 1)).reshape(y[..., 1].shape)
        xa = _augment_x(x, mask, add_time)
        for st in range(0, len(xa), batch_size):
            yield xa[st:st + batch_size], y[st:st + batch_size]


def _make_augmented_dataset(inflow_files, outflow_files, seq_len, pred_step, batch_size,
                            h, w, in_channels, si, so, mask, add_time, max_ts,
                            shuffle_files, seed, repeat):
    import tensorflow as tf
    sig = (
        tf.TensorSpec(shape=(None, seq_len, h, w, in_channels), dtype=tf.float32),
        tf.TensorSpec(shape=(None, h, w, 2), dtype=tf.float32),
    )
    ds = tf.data.Dataset.from_generator(
        lambda: _augmented_generator(inflow_files, outflow_files, seq_len, pred_step, batch_size,
                                     si, so, mask, add_time, max_ts, shuffle_files, seed),
        output_signature=sig,
    )
    if repeat:
        ds = ds.repeat()
    return ds.prefetch(tf.data.AUTOTUNE)


def _build_augmented_holdout(test_in, test_out, seq_len, pred_step, si, so, mask, add_time, max_ts):
    """test 파일들을 파일 단위로 증강하여 (X_aug, y) 반환 (시간 채널 정합 유지)."""
    from ais_traffic.data.timeseries import load_windows_from_pairs
    xs, ys = [], []
    for inf_p, out_p in zip(test_in, test_out):
        x, y = load_windows_from_pairs(
            [inf_p], [out_p], sequence_length=seq_len, prediction_step=pred_step,
            max_timesteps_per_file=max_ts,
        )
        if len(x) == 0:
            continue
        x = x.astype("float32").copy()
        y = y.astype("float32").copy()
        x[..., 0] = si.transform(x[..., 0].reshape(-1, 1)).reshape(x[..., 0].shape)
        x[..., 1] = so.transform(x[..., 1].reshape(-1, 1)).reshape(x[..., 1].shape)
        y[..., 0] = si.transform(y[..., 0].reshape(-1, 1)).reshape(y[..., 0].shape)
        y[..., 1] = so.transform(y[..., 1].reshape(-1, 1)).reshape(y[..., 1].shape)
        xs.append(_augment_x(x, mask, add_time))
        ys.append(y)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def prepare_streaming_data(config: dict, mlops_root: Path, version_dir: Path) -> dict:
    """파일 스트리밍(tf.data) 데이터 준비.

    대용량 file_limit에서 npz 인메모리 적재 없이 학습하기 위해 src의 기존 스트리밍
    헬퍼를 사용한다. train/val/test 3분할(test는 학습·early stopping 미사용),
    train으로만 scaler 적합, test 홀드아웃에서 eval_sample.npz 저장,
    zero_points(원시 0의 스케일값) 주입까지 수행한다.

    스케일러·마스크·eval_sample은 공유 경로가 아닌 version_dir에 저장한다
    (병렬 학습 시 서로 덮어쓰지 않도록 격리).
    """
    project_root = mlops_root.parent
    if str(project_root / "src") not in sys.path:
        sys.path.insert(0, str(project_root / "src"))
    from ais_traffic.data.files import get_inflow_outflow_files
    from ais_traffic.data.split import split_file_pairs
    from ais_traffic.data.scalers import (
        fit_channel_scalers_from_files,
        save_scalers,
        transform_xy,
    )
    from ais_traffic.data.timeseries import load_windows_from_pairs
    from ais_traffic.data.tf_dataset import count_windows, make_tf_dataset

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    data_root = Path(data_cfg["data_root"])
    input_dir = data_root / data_cfg["input_dir"]
    file_limit = data_cfg.get("file_limit")
    file_limit = int(file_limit) if file_limit is not None else None
    inflow_files, outflow_files = get_inflow_outflow_files(input_dir, limit=file_limit)

    seq_len = int(model_cfg["sequence_length"])
    pred_step = int(model_cfg["prediction_step"])
    max_ts = data_cfg.get("max_timesteps_per_file")
    batch_size = int(train_cfg["batch_size"])
    h = int(model_cfg["grid_height"])
    w = int(model_cfg["grid_width"])
    ch = int(model_cfg["channels"])

    # 1) test 홀드아웃 분리 (마지막 test_split 비율, 학습 미사용)
    test_split = float(data_cfg.get("test_split", 0.2))
    n = len(inflow_files)
    n_test = max(1, int(n * test_split))
    n_trainval = n - n_test
    if n_trainval < 2:
        raise ValueError(f"파일이 부족합니다: total={n}, test={n_test}")
    tv_in, tv_out = inflow_files[:n_trainval], outflow_files[:n_trainval]
    test_in, test_out = inflow_files[n_trainval:], outflow_files[n_trainval:]

    # 2) train/val 분리
    tr_in, tr_out, va_in, va_out = split_file_pairs(
        tv_in, tv_out, validation_split=float(train_cfg["validation_split"]),
    )
    print(f"파일 분할 → train {len(tr_in)} / val {len(va_in)} / test(홀드아웃) {len(test_in)}")

    # 3) scaler 적합(train만) + 버전 디렉토리에 저장 (공유 경로 충돌 방지)
    inflow_scaler, outflow_scaler = fit_channel_scalers_from_files(
        tr_in, tr_out, sequence_length=seq_len, prediction_step=pred_step,
        max_timesteps_per_file=max_ts,
    )
    save_scalers(inflow_scaler, outflow_scaler, version_dir)

    # 4) zero_points = 원시 0의 스케일값 → BCE 점유 임계 정렬 (v6의 [0,0] 오류 수정)
    model_cfg["zero_points"] = [_scaled_zero(inflow_scaler), _scaled_zero(outflow_scaler)]
    print(f"zero_points(scaled 0): {model_cfg['zero_points']}")

    # 4.5) 입력 채널 증강 설정 (마스크/시간) — 입력만 늘고 타깃 y는 2채널 유지
    add_mask = bool(data_cfg.get("add_mask", False))
    add_time = bool(data_cfg.get("add_time", False))
    augment = add_mask or add_time
    mask = None
    if add_mask:
        mask = _build_occupancy_mask(tr_in, tr_out, max_ts)
        np.save(version_dir / "feature_mask.npy", mask)
        print(f"점유빈도 마스크 생성: nonzero {float((mask>0).mean())*100:.1f}%, max {float(mask.max()):.3f}")
    in_channels = ch + (1 if add_mask else 0) + (2 if add_time else 0)

    train_windows = count_windows(tr_in, seq_len, pred_step, max_ts)
    val_windows = count_windows(va_in, seq_len, pred_step, max_ts)
    steps_per_epoch = max(1, (train_windows + batch_size - 1) // batch_size)
    validation_steps = max(1, (val_windows + batch_size - 1) // batch_size)

    # 5) tf.data 데이터셋
    if augment:
        print(f"입력 채널 증강 활성화 → in_channels={in_channels} (mask={add_mask}, time={add_time})")
        train_ds = _make_augmented_dataset(
            tr_in, tr_out, seq_len, pred_step, batch_size, h, w, in_channels,
            inflow_scaler, outflow_scaler, mask, add_time, max_ts,
            shuffle_files=True, seed=int(train_cfg.get("seed", 42)), repeat=True,
        )
        val_ds = _make_augmented_dataset(
            va_in, va_out, seq_len, pred_step, batch_size, h, w, in_channels,
            inflow_scaler, outflow_scaler, mask, add_time, max_ts,
            shuffle_files=False, seed=0, repeat=True,
        )
    else:
        train_ds = make_tf_dataset(
            tr_in, tr_out, seq_len, pred_step, batch_size, h, w, ch,
            inflow_scaler, outflow_scaler, max_ts, shuffle_files=True,
            seed=int(train_cfg.get("seed", 42)), repeat=True,
        )
        val_ds = make_tf_dataset(
            va_in, va_out, seq_len, pred_step, batch_size, h, w, ch,
            inflow_scaler, outflow_scaler, max_ts, shuffle_files=False, repeat=True,
        )

    # 6) 홀드아웃 eval 샘플 저장 (test 파일에서 최대 60 windows)
    if augment:
        xt, yt = _build_augmented_holdout(
            test_in, test_out, seq_len, pred_step, inflow_scaler, outflow_scaler,
            mask, add_time, max_ts,
        )
    else:
        xt, yt = load_windows_from_pairs(
            test_in, test_out, sequence_length=seq_len, prediction_step=pred_step,
            max_timesteps_per_file=max_ts,
        )
        xt, yt = transform_xy(xt, yt, inflow_scaler, outflow_scaler)
    if len(xt) > 60:
        idx = np.linspace(0, len(xt) - 1, 60, dtype=int)
        xt, yt = xt[idx], yt[idx]
    np.savez(version_dir / "eval_sample.npz", X_val=xt, y_val=yt)
    print(f"홀드아웃 eval 샘플 저장: {len(xt)}개, X채널={xt.shape[-1]} (test 파일 {len(test_in)}개) → {version_dir.name}/eval_sample.npz")

    return {
        "train_ds": train_ds,
        "val_ds": val_ds,
        "steps_per_epoch": steps_per_epoch,
        "validation_steps": validation_steps,
        "input_shape": (seq_len, h, w, in_channels),
        "train_samples": int(train_windows),
        "val_samples": int(val_windows),
    }


def main() -> None:
    args = parse_args()
    mlops_root = Path(__file__).resolve().parent

    # 1. YAML 로드
    config_path = mlops_root / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train_cfg = config["training"]
    model_cfg = config["model"]

    # 2. TensorFlow 임포트
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:
        print("TensorFlow is required for model training.", file=sys.stderr)
        raise SystemExit(2) from exc

    # GPU 설정 적용
    require_gpu = bool(train_cfg.get("require_gpu", False))
    gpus_setting = train_cfg.get("gpus")
    distributed_setting = bool(train_cfg.get("distributed", False))

    if gpus_setting is not None:
        # CUDA_VISIBLE_DEVICES 설정으로 특정 GPU만 보이도록 제어
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus_setting)
        print(f"CUDA_VISIBLE_DEVICES가 '{gpus_setting}'으로 지정되었습니다.")

    # 사용 가능한 GPU 확인
    physical_gpus = tf.config.list_physical_devices('GPU')
    print(f"사용 가능한 물리적 GPU 수: {len(physical_gpus)}")
    
    if physical_gpus:
        try:
            for gpu in physical_gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("GPU 메모리 동적 할당(set_memory_growth)이 활성화되었습니다.")
        except RuntimeError as e:
            print(f"WARNING: GPU 메모리 동적 할당 설정 실패: {e}")
            
    if require_gpu and len(physical_gpus) == 0:
        print("ERROR: require_gpu 설정이 켜져 있으나, 가용한 GPU가 없습니다.", file=sys.stderr)
        sys.exit(1)

    strategy = None
    if distributed_setting:
        if len(physical_gpus) > 1:
            print(f"Multi-GPU 분산 학습을 시작합니다. (사용할 GPU 개수: {len(physical_gpus)})")
            strategy = tf.distribute.MirroredStrategy()
        else:
            print("WARNING: distributed가 True이지만 가용한 GPU가 1개 이하입니다. 단일 디바이스(또는 CPU)로 진행합니다.")

    tf.keras.utils.set_random_seed(int(train_cfg.get("seed", 42)))

    # 3. 버전 번호 결정 (데이터 준비 전에 확정 — 스트리밍 산출물을 버전 디렉토리에 격리,
    #    병렬 학습 시 공유 경로(artifacts/, data/processed/) 충돌 방지)
    artifacts_dir = mlops_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    version = args.version if args.version is not None else get_next_version(artifacts_dir)
    version_dir = artifacts_dir / f"v{version}"

    if version_dir.exists():
        print(f"WARNING: v{version} 디렉토리가 이미 존재합니다. 덮어씁니다.", file=sys.stderr)
        shutil.rmtree(version_dir)

    version_dir.mkdir(parents=True)
    print(f"아티팩트 저장 경로: {version_dir}")

    # 4. 데이터 준비 (스트리밍 tf.data 또는 npz 인메모리)
    streaming = bool(config["data"].get("streaming", False))
    stream = None
    X_train = y_train = X_val = y_val = None
    if streaming:
        print("스트리밍(tf.data) 데이터 모드로 학습합니다.")
        stream = prepare_streaming_data(config, mlops_root, version_dir)
        input_shape = stream["input_shape"]
        train_n, val_n = stream["train_samples"], stream["val_samples"]
        print(f"학습 windows: {train_n}, 검증 windows: {val_n}, input_shape: {input_shape}")
    else:
        npz_path = mlops_root / "data" / "processed" / "train_val_data.npz"
        if not npz_path.exists():
            print(f"전처리 데이터를 찾을 수 없습니다: {npz_path}", file=sys.stderr)
            print("먼저 preprocess.py를 실행하세요.", file=sys.stderr)
            sys.exit(1)

        data = np.load(npz_path)
        X_train, y_train = data["X_train"], data["y_train"]
        X_val, y_val = data["X_val"], data["y_val"]
        input_shape = X_train.shape[1:]
        train_n, val_n = int(X_train.shape[0]), int(X_val.shape[0])
        print(f"학습 데이터: {X_train.shape}, 검증 데이터: {X_val.shape}")

    # 5. MLflow 설정
    mlflow_cfg = config.get("mlflow", {})
    mlflow_enabled = bool(mlflow_cfg.get("enabled", False))
    mlflow_run = None

    if mlflow_enabled:
        try:
            import mlflow

            tracking_uri = mlflow_cfg.get("tracking_uri")
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(mlflow_cfg.get("experiment_name", "ais-traffic-short-term"))
            mlflow_run = mlflow.start_run(run_name=f"v{version}_{model_cfg.get('variant', 'unknown')}")

            # 파라미터 로깅
            mlflow.log_param("version", version)
            mlflow.log_param("model.variant", model_cfg.get("variant", "unknown"))
            mlflow.log_param("epochs", int(train_cfg.get("epochs", 10)))
            mlflow.log_param("batch_size", int(train_cfg.get("batch_size", 8)))
            mlflow.log_param("learning_rate", float(model_cfg.get("learning_rate", 0.0001)))
            mlflow.log_param("loss", model_cfg.get("loss", "mse"))
            mlflow.log_param("convlstm_filters", int(model_cfg.get("convlstm_filters", 8)))
        except ModuleNotFoundError:
            print("MLflow가 설치되지 않았습니다. 추적 없이 계속합니다.")
            mlflow_enabled = False

    try:
        # 6. 모델 빌드 및 컴파일 (input_shape는 데이터 준비 단계에서 결정됨)
        if strategy is not None:
            with strategy.scope():
                model = build_model(model_cfg, input_shape)
        else:
            model = build_model(model_cfg, input_shape)
        model.summary()

        # 7. 학습
        epochs = int(train_cfg.get("epochs", 10))
        batch_size = int(train_cfg.get("batch_size", 8))

        # 콜백 구성 (best 가중치 복원 + 조기 종료 + 학습률 감쇠)
        cb_cfg = train_cfg.get("callbacks", {}) or {}
        callbacks = []
        monitor = cb_cfg.get("monitor", "val_loss")
        monitor_mode = _resolve_monitor_mode(monitor, cb_cfg.get("mode"))

        es_cfg = cb_cfg.get("early_stopping", {})
        if es_cfg.get("enabled", True):
            callbacks.append(tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                mode=monitor_mode,
                patience=int(es_cfg.get("patience", 12)),
                restore_best_weights=True,  # 마지막이 아닌 최적 val 에포크 가중치를 복원
                verbose=1,
            ))

        rlr_cfg = cb_cfg.get("reduce_lr", {})
        if rlr_cfg.get("enabled", True):
            callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                mode=monitor_mode,
                factor=float(rlr_cfg.get("factor", 0.5)),
                patience=int(rlr_cfg.get("patience", 5)),
                min_lr=float(rlr_cfg.get("min_lr", 1e-6)),
                verbose=1,
            ))

        # 대시보드 학습 모니터용: epoch마다 progress.json 기록
        class ProgressLogger(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                try:
                    payload = {
                        "epoch": epoch + 1,
                        "epochs_total": epochs,
                        "metrics": {k: float(v) for k, v in (logs or {}).items()},
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                    with open(version_dir / "progress.json", "w", encoding="utf-8") as pf:
                        json.dump(payload, pf)
                except OSError:
                    pass  # 진행 기록 실패가 학습을 막으면 안 됨

        callbacks.append(ProgressLogger())

        if callbacks:
            print(f"콜백 활성화: {[type(c).__name__ for c in callbacks]} (monitor={monitor}, mode={monitor_mode})")

        if streaming:
            history = model.fit(
                stream["train_ds"],
                validation_data=stream["val_ds"],
                epochs=epochs,
                steps_per_epoch=stream["steps_per_epoch"],
                validation_steps=stream["validation_steps"],
                callbacks=callbacks,
                verbose=1,
            )
        else:
            history = model.fit(
                X_train,
                y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=1,
            )

        # restore_best_weights로 저장되는 가중치에 대응하는 최적 에포크 인덱스 산출
        monitor_hist = history.history.get(monitor) or history.history.get("val_loss", [0.0])
        higher_better = monitor_mode == "max"
        best_idx = (max if higher_better else min)(
            range(len(monitor_hist)), key=lambda i: monitor_hist[i]
        )
        print(f"최적 에포크: {best_idx + 1}/{len(monitor_hist)} ({monitor}={monitor_hist[best_idx]:.6f})")

        # 8. MLflow 메트릭 로깅
        if mlflow_run is not None:
            import mlflow

            for metric_name, values in history.history.items():
                for step, value in enumerate(values):
                    if "val" in metric_name:
                        log_name = f"val.{metric_name.replace('val_', '')}"
                    else:
                        log_name = f"train.{metric_name}"
                    mlflow.log_metric(log_name, float(value), step=step)

        # 9. 모델 아티팩트 번들 저장
        model_path = version_dir / "model.keras"
        model.save(model_path)
        print(f"모델 저장: {model_path}")

        # Scaler 복사 (스트리밍 경로는 이미 version_dir에 저장됨 → 그대로 사용)
        for scaler_name in ("scaler_inflow.pkl", "scaler_outflow.pkl"):
            if (version_dir / scaler_name).exists():
                continue  # prepare_streaming_data가 버전 디렉토리에 직접 저장한 경우
            src = artifacts_dir / scaler_name
            if src.exists():
                shutil.copy2(src, version_dir / scaler_name)
                print(f"스케일러 번들 포함: {scaler_name}")
            else:
                # production 번들에서 폴백
                prod_link = artifacts_dir / "production"
                prod_src = prod_link / scaler_name if prod_link.exists() else None
                if prod_src and prod_src.exists():
                    shutil.copy2(prod_src, version_dir / scaler_name)
                    print(f"스케일러 번들 포함 (production에서): {scaler_name}")
                else:
                    print(f"WARNING: {scaler_name}을(를) 찾을 수 없습니다. "
                          "preprocess.py를 먼저 실행하세요.", file=sys.stderr)

        # feature_mask.npy 번들 포함 (스트리밍 경로는 이미 version_dir에 저장됨)
        mask_src = artifacts_dir / "feature_mask.npy"
        if (not (version_dir / "feature_mask.npy").exists()
                and mask_src.exists() and bool(config["data"].get("add_mask", False))):
            shutil.copy2(mask_src, version_dir / "feature_mask.npy")
            print("특징 마스크 번들 포함: feature_mask.npy")

        # config.yaml 스냅샷 저장
        shutil.copy2(config_path, version_dir / "config.yaml")

        # history.json 저장
        with open(version_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

        # model_summary.txt 저장
        summary_lines = []
        model.summary(print_fn=lambda x: summary_lines.append(x))
        with open(version_dir / "model_summary.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(summary_lines))

        # 10. metadata.json 생성
        metadata = {
            "version": version,
            "model_variant": model_cfg.get("variant", "unknown"),
            "parameters": model.count_params(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": config,
            "final_metrics": {
                "train_loss": float(history.history["loss"][best_idx]),
                "train_mae": float(history.history["mae"][best_idx]),
                "val_loss": float(history.history["val_loss"][best_idx]),
                "val_mae": float(history.history["val_mae"][best_idx]),
                "epochs_trained": len(history.history["loss"]),
                "best_epoch": best_idx + 1,
                **{
                    f"val_{m}": float(history.history[f"val_{m}"][best_idx])
                    for m in ("r_squared", "ssim", "occupancy_f1")
                    if f"val_{m}" in history.history
                },
            },
            "data_info": {
                "train_samples": int(train_n),
                "val_samples": int(val_n),
                "input_shape": list(input_shape),
            },
            "mlflow_run_id": mlflow_run.info.run_id if mlflow_run else None,
        }

        with open(version_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"메타데이터 저장: metadata.json")

        # 11. 레지스트리 업데이트
        registry_path = artifacts_dir / "registry.json"
        registry = {"versions": {}, "production_version": None}
        if registry_path.exists():
            with open(registry_path, "r", encoding="utf-8") as f:
                registry = json.load(f)

        registry["versions"][str(version)] = {
            "model_variant": model_cfg.get("variant", "unknown"),
            "stage": "staging",
            "created_at": metadata["created_at"],
        }

        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2, ensure_ascii=False)

        # 12. MLflow 아티팩트 로깅
        if mlflow_run is not None:
            import mlflow

            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(version_dir / "metadata.json"))
            mlflow.log_artifact(str(version_dir / "config.yaml"))

        print(f"\n✅ v{version} 학습 완료!")
        print(f"  모델: {model_cfg.get('variant', 'unknown')}")
        print(f"  파라미터: {model.count_params():,}")
        print(f"  val_loss: {history.history['val_loss'][-1]:.6f}")
        print(f"  val_mae: {history.history['val_mae'][-1]:.6f}")

        print(f"\n예측 비교 데이터 생성 중 (v{version})...")
        try:
            from eval_compare import evaluate_version
            # 버전 자체 홀드아웃 → 레거시 공유 경로 → train_val 순으로 폴백
            eval_npz_path = version_dir / "eval_sample.npz"
            if not eval_npz_path.exists():
                eval_npz_path = mlops_root / "data" / "processed" / "eval_sample.npz"
            if not eval_npz_path.exists():
                eval_npz_path = mlops_root / "data" / "processed" / "train_val_data.npz"
            npz_ec = np.load(eval_npz_path)
            n_eval = len(npz_ec["X_val"])
            n_pick = min(60, n_eval)
            ec_indices = np.linspace(0, n_eval - 1, n_pick, dtype=int).tolist()
            print(f"  평가 데이터: {eval_npz_path.name} ({n_eval}개 중 {n_pick}개 사용)")
            evaluate_version(version_dir, npz_ec["X_val"], npz_ec["y_val"], ec_indices,
                             eval_source=eval_npz_path.name)
        except Exception as ec_err:
            print(f"WARNING: eval_compare 생성 실패: {ec_err}", file=sys.stderr)

        if args.auto_promote:
            print(f"\n자동 승격 실행 중...")
            from promote import promote_version
            promote_version(artifacts_dir, version, gate=True)
        else:
            print(f"\n프로덕션 승격하려면:")
            print(f"  python promote.py --version {version} --gate")

    except Exception as exc:
        # 학습 실패 시 불완전한 아티팩트 디렉토리 정리
        if version_dir.exists():
            model_saved = (version_dir / "model.keras").exists()
            if not model_saved:
                shutil.rmtree(version_dir)
                print(f"학습 실패로 불완전한 v{version} 디렉토리를 삭제했습니다.", file=sys.stderr)
            else:
                print(f"WARNING: 학습 후반부 실패. v{version} 디렉토리에 모델은 존재하나 메타데이터가 불완전할 수 있습니다.", file=sys.stderr)
        raise exc

    finally:
        if mlflow_run is not None:
            import mlflow

            mlflow.end_run()


if __name__ == "__main__":
    main()
