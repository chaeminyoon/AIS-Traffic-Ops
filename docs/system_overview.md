# System Overview

## Purpose

This project predicts short-term AIS traffic volume on a fixed 66x66 spatial grid. Each sample uses 12 historical 5-minute frames and predicts the next inflow/outflow frame.

## Data Pipeline

1. Match daily `inflow_3d_*.npy` and `outflow_3d_*.npy` files.
2. Split files chronologically into train, validation, and holdout test groups.
3. Fit `StandardScaler` objects on train data only.
4. Create sliding windows with shape `(batch, 12, 66, 66, channels)`.
5. Optionally add static route occupancy mask and time-of-day sin/cos channels.

## Training Pipeline

Training is handled by `mlops/train.py`.

- Version directories are created as `mlops/artifacts/vN`.
- Each version stores model, scalers, config snapshot, history, model summary, metadata, and evaluation sample.
- Streaming `tf.data` mode is used for larger experiments to avoid loading all windows into memory.
- `progress.json` is written during training so the dashboard can show live epoch status.

## Serving Pipeline

Serving is handled by `mlops/serve.py`.

- `mlops/artifacts/production` points to the active version directory.
- Startup loads `model.keras`, `scaler_inflow.pkl`, `scaler_outflow.pkl`, and metadata.
- `/admin/reload-model` reloads the production bundle without restarting the server.
- Requests are logged to SQLite and metrics are exported to Prometheus.

## Monitoring

The Docker Compose stack includes:

- FastAPI model server
- Prometheus metrics collector
- Grafana dashboard
- MLflow tracking UI
- Portainer
- Custom integrated dashboard on port 8501
