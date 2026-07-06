# Demo Guide

## Included Media

| File | Description |
|---|---|
| `docs/media/dashboard/01_system_connections.png` | Services and connection topology tab |
| `docs/media/dashboard/02_model_registry.png` | Production model, Prometheus metrics, registry, inference logs |
| `docs/media/dashboard/03_model_architecture.png` | Model architecture and hyperparameter view |
| `docs/media/dashboard/04_training_analysis.png` | Scrolled training view showing cross-version convergence curves |
| `docs/media/dashboard/05_prediction_comparison.png` | Version comparison and prediction grid tab |
| `docs/media/dashboard/dashboard_walkthrough.gif` | Animated walkthrough assembled from the captured tabs |
| `docs/media/dashboard/dashboard_walkthrough.mp4` | MP4 version of the dashboard walkthrough |

## Suggested GitHub README Story

1. Show the system diagram and explain AIS grid prediction.
2. Show the dashboard walkthrough GIF first.
3. Show the model registry tab to demonstrate production `v16`.
4. Show the prediction comparison tab to demonstrate model result improvements.
5. Show the serving and monitoring endpoints.

## Capturing a Fresh Dashboard Demo

After starting the stack, or when the remote dashboard is already running:

```bash
python3 scripts/capture_dashboard.py \
  --url http://192.168.2.209:8501 \
  --out docs/media/dashboard
```

The script captures:

1. System connections
2. Model registry and production status
3. Model architecture and configuration
4. Training analysis
5. Prediction comparison

It also assembles `dashboard_walkthrough.gif`. The MP4 can be regenerated with:

```bash
ffmpeg -y -framerate 0.55 -pattern_type glob \
  -i 'docs/media/dashboard/frames/*.jpg' \
  -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p' \
  -movflags faststart \
  docs/media/dashboard/dashboard_walkthrough.mp4
```
