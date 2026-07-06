"""Training callback configuration tests."""
from __future__ import annotations


def test_resolve_monitor_mode_prefers_explicit_mode():
    from train import _resolve_monitor_mode

    assert _resolve_monitor_mode("val_loss", "max") == "max"


def test_resolve_monitor_mode_maximizes_quality_metrics():
    from train import _resolve_monitor_mode

    assert _resolve_monitor_mode("val_ssim", None) == "max"
    assert _resolve_monitor_mode("val_occupancy_f1", None) == "max"
    assert _resolve_monitor_mode("val_r_squared", None) == "max"


def test_resolve_monitor_mode_minimizes_loss_by_default():
    from train import _resolve_monitor_mode

    assert _resolve_monitor_mode("val_loss", None) == "min"
