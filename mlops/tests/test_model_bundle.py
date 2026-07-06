"""모델 아티팩트 번들 완전성 테스트."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


class TestBundleCompleteness:
    """버전 번들에 필수 파일이 모두 있는지 검증."""

    def test_v1_bundle_has_required_files(self, tmp_artifacts):
        v1_dir = tmp_artifacts / "v1"
        required = ["scaler_inflow.pkl", "scaler_outflow.pkl", "metadata.json"]
        for fname in required:
            assert (v1_dir / fname).exists(), f"v1 번들에 {fname}이(가) 없습니다."

    def test_production_symlink_exists(self, tmp_artifacts):
        production = tmp_artifacts / "production"
        assert production.is_symlink() or production.is_dir(), "production 심링크가 없습니다."

    def test_production_symlink_target_exists(self, tmp_artifacts):
        production = tmp_artifacts / "production"
        target = production.resolve()
        assert target.exists(), f"production 심링크의 대상({target})이 존재하지 않습니다."

    def test_metadata_has_required_fields(self, tmp_artifacts):
        meta_path = tmp_artifacts / "v1" / "metadata.json"
        with open(meta_path) as f:
            meta = json.load(f)

        required_fields = ["version", "model_variant", "parameters", "final_metrics"]
        for field in required_fields:
            assert field in meta, f"metadata.json에 {field} 필드가 없습니다."

    def test_metadata_metrics_are_numeric(self, tmp_artifacts):
        meta_path = tmp_artifacts / "v1" / "metadata.json"
        with open(meta_path) as f:
            meta = json.load(f)

        metrics = meta["final_metrics"]
        for key in ("val_loss", "val_mae"):
            assert isinstance(metrics[key], (int, float)), f"{key}는 숫자여야 합니다."


class TestRegistry:
    """레지스트리 파일 검증."""

    def test_registry_exists(self, tmp_artifacts):
        assert (tmp_artifacts / "registry.json").exists()

    def test_registry_has_production_version(self, tmp_artifacts):
        with open(tmp_artifacts / "registry.json") as f:
            registry = json.load(f)
        assert registry.get("production_version") is not None

    def test_registry_versions_match_directories(self, tmp_artifacts):
        with open(tmp_artifacts / "registry.json") as f:
            registry = json.load(f)

        for ver in registry.get("versions", {}):
            ver_dir = tmp_artifacts / f"v{ver}"
            assert ver_dir.exists(), f"레지스트리에 v{ver}가 있지만 디렉토리가 없습니다."
