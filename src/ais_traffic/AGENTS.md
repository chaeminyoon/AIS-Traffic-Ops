# AIS_TRAFFIC PACKAGE KNOWLEDGE BASE

## OVERVIEW

Reusable package for AIS grid file discovery, time-window generation, scaling, Keras model construction, MLflow helpers, artifact helpers, and actual-grid metrics.

## STRUCTURE

```text
src/ais_traffic/
├── data/        # source helpers for paired inflow/outflow files and tf.data
├── models/      # short-term ConvLSTM/attention/UNet model factory
├── evaluation/  # NumPy metrics for actual-grid comparison
├── artifacts.py # run id, artifact path, JSON/config helpers
├── config.py    # YAML loading/path resolution
└── mlflow_utils.py
```

## WHERE TO LOOK

| Task | Location | Notes |
|---|---|---|
| Matched AIS files | `data/files.py` | Pairs `inflow_3d_*.npy` and `outflow_3d_*.npy` by date suffix. |
| Sliding windows | `data/timeseries.py` | Produces `(batch, sequence, H, W, channels)` and next-step target. |
| Streaming training data | `data/tf_dataset.py` | Counts windows and yields TensorFlow datasets file by file. |
| Scalers | `data/scalers.py` | Fits separate inflow/outflow `StandardScaler`s and inverse-transforms targets. |
| Model variants/losses | `models/short_term.py` | All Keras Lambda functions and variant builders live here. |
| Actual-grid metrics | `evaluation/metrics.py` | NumPy regression, occupancy, sparse, and volume-sum metrics. |

## CODE MAP

| Symbol | Type | Location | Role |
|---|---|---|---|
| `get_inflow_outflow_files` | data helper | `data/files.py` | Validates paired date files and optional file limit. |
| `make_windows` | data helper | `data/timeseries.py` | Converts one 4D grid sequence into supervised samples. |
| `make_tf_dataset` | data helper | `data/tf_dataset.py` | Wraps file streaming generator in `tf.data.Dataset`. |
| `fit_channel_scalers_from_files` | scaler helper | `data/scalers.py` | Partial-fits scalers without loading full corpus at once. |
| `_spatial_temporal_context` | model block | `models/short_term.py` | Per-cell temporal attention preserving 66x66 structure. |
| `_unet_features` | model block | `models/short_term.py` | Down/up U-Net decoder feature map for v10+. |
| `create_short_term_model` | public factory | `models/short_term.py` | Entry point called by `mlops/train.py`. |
| `regression_metrics` | metric aggregator | `evaluation/metrics.py` | Returns combined dense/sparse/volume metrics. |

## CONVENTIONS

- Keep TensorFlow imports lazy through `_import_keras()` so base package import stays lightweight.
- Keras Lambda callback functions must remain top-level named functions for saved-model reload compatibility.
- Model outputs are scaled-space tensors during training; user-facing evaluation should inverse-transform before reporting.
- `zero_points` means raw zero after scaler transform; occupancy losses use it to align training with sparse-grid thresholding.
- Data helpers operate on `.npy` arrays shaped by time, height, width; model tensors add the channel axis.

## ANTI-PATTERNS

- Do not rename Lambda helper functions without checking old `.keras` model compatibility.
- Do not collapse inflow/outflow scalers into one scaler; serving and evaluation expect separate scaler files.
- Do not let `.gitignore` hide `src/ais_traffic/data/`; it is package source code, not raw AIS data.
- Do not add heavyweight service dependencies to base `pyproject.toml` dependencies; keep train/serve extras separate.

## COMMANDS

```bash
python3 -m compileall src/ais_traffic
python3 -m pytest mlops/tests/test_preprocess.py mlops/tests/test_train_callbacks.py -v
python3 -m pytest mlops/tests/test_model.py -v
```
