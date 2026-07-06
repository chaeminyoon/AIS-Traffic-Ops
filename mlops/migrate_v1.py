#!/usr/bin/env python3
"""기존 모델 아티팩트를 버전 관리 구조로 마이그레이션하는 일회성 스크립트.

기존 run 디렉토리:
  artifacts/runs/candidate_context_last_frame_decoder_fp2_volume01_medium_v1/

새 버전 구조:
  mlops/artifacts/v1/
    ├── model.keras
    ├── scaler_inflow.pkl
    ├── scaler_outflow.pkl
    └── metadata.json
  mlops/artifacts/production -> v1  (symlink)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    mlops_root = Path(__file__).resolve().parent

    # 원본 run 디렉토리
    source_run_id = "candidate_context_last_frame_decoder_fp2_volume01_medium_v1"
    source_dir = project_root / "artifacts" / "runs" / source_run_id

    if not source_dir.exists():
        print(f"ERROR: 원본 run 디렉토리를 찾을 수 없습니다: {source_dir}", file=sys.stderr)
        sys.exit(1)

    # 대상 버전 디렉토리
    version = 1
    version_dir = mlops_root / "artifacts" / f"v{version}"

    if version_dir.exists():
        print(f"v{version} 디렉토리가 이미 존재합니다. 스킵합니다.")
    else:
        version_dir.mkdir(parents=True)
        print(f"버전 디렉토리 생성: {version_dir}")

        # 필수 아티팩트 복사
        required_files = ["model.keras", "scaler_inflow.pkl", "scaler_outflow.pkl"]
        for fname in required_files:
            src = source_dir / fname
            dst = version_dir / fname
            if not src.exists():
                print(f"WARNING: {fname}을(를) 찾을 수 없습니다: {src}", file=sys.stderr)
                continue
            shutil.copy2(src, dst)
            print(f"  복사: {fname}")

        # metadata.json 생성 (기존 파일들에서 정보 수집)
        metadata = {
            "version": version,
            "source_run_id": source_run_id,
            "model_variant": "context_last_frame_decoder",
            "parameters": 8003,
            "created_at": None,  # 마이그레이션이므로 원본 시간을 사용
        }

        # config.yaml에서 학습 설정 로드
        config_path = source_dir / "config.yaml"
        if config_path.exists():
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            metadata["config"] = config
            shutil.copy2(config_path, version_dir / "config.yaml")
            print("  복사: config.yaml")

        # history.json에서 최종 성능 메트릭 추출
        history_path = source_dir / "history.json"
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            metadata["final_metrics"] = {
                "train_loss": history["loss"][-1] if history.get("loss") else None,
                "train_mae": history["mae"][-1] if history.get("mae") else None,
                "val_loss": history["val_loss"][-1] if history.get("val_loss") else None,
                "val_mae": history["val_mae"][-1] if history.get("val_mae") else None,
                "epochs_trained": len(history.get("loss", [])),
            }
            shutil.copy2(history_path, version_dir / "history.json")
            print("  복사: history.json")

        # prepare_metadata.json에서 MLflow run ID 로드
        prepare_path = source_dir / "prepare_metadata.json"
        if prepare_path.exists():
            with open(prepare_path, "r", encoding="utf-8") as f:
                prepare_meta = json.load(f)
            metadata["mlflow_run_id"] = prepare_meta.get("mlflow_run_id")
            metadata["train_samples"] = prepare_meta.get("train_samples")
            metadata["val_samples"] = prepare_meta.get("val_samples")

        # model_summary.txt 복사
        summary_path = source_dir / "model_summary.txt"
        if summary_path.exists():
            shutil.copy2(summary_path, version_dir / "model_summary.txt")
            print("  복사: model_summary.txt")

        # metadata.json 저장
        with open(version_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print("  생성: metadata.json")

    # production 심링크 생성
    production_link = mlops_root / "artifacts" / "production"
    if production_link.is_symlink():
        current_target = os.readlink(production_link)
        print(f"기존 production 심링크 → {current_target}")
        production_link.unlink()

    # 상대 경로로 심링크 생성 (이식성 향상)
    os.symlink(f"v{version}", str(production_link))
    print(f"production 심링크 생성: production → v{version}")

    # 버전 레지스트리 파일 생성/갱신
    registry_path = mlops_root / "artifacts" / "registry.json"
    registry = {"versions": {}, "production_version": version}

    if registry_path.exists():
        with open(registry_path, "r", encoding="utf-8") as f:
            registry = json.load(f)

    registry["versions"][str(version)] = {
        "source_run_id": source_run_id,
        "model_variant": "context_last_frame_decoder",
        "stage": "production",
    }
    registry["production_version"] = version

    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)
    print(f"레지스트리 업데이트: {registry_path}")

    print("\n✅ 마이그레이션 완료!")
    print(f"  버전 디렉토리: {version_dir}")
    print(f"  프로덕션 심링크: {production_link} → v{version}")


if __name__ == "__main__":
    main()
