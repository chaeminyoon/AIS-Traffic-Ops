#!/usr/bin/env python3
"""모델 승격(Promotion) 스크립트.

새 모델 버전의 성능을 검증하고, Production 심링크를 전환합니다.

사용법:
  # 특정 버전을 프로덕션으로 승격
  python promote.py --version 2

  # 성능 비교 후 자동 승격 (임계값 미달 시 거부)
  python promote.py --version 2 --gate

  # 현재 프로덕션 상태 확인
  python promote.py --status

  # 롤백
  python promote.py --version 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def get_artifacts_dir() -> Path:
    return Path(__file__).resolve().parent / "artifacts"


def load_registry(artifacts_dir: Path) -> dict:
    registry_path = artifacts_dir / "registry.json"
    if registry_path.exists():
        with open(registry_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"versions": {}, "production_version": None}


def save_registry(artifacts_dir: Path, registry: dict) -> None:
    registry_path = artifacts_dir / "registry.json"
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)


def load_metadata(version_dir: Path) -> dict | None:
    metadata_path = version_dir / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def validate_version_bundle(version_dir: Path) -> list[str]:
    """버전 번들의 완전성을 검증하고, 누락된 파일 목록을 반환합니다."""
    required = ["model.keras", "scaler_inflow.pkl", "scaler_outflow.pkl", "metadata.json"]
    missing = [f for f in required if not (version_dir / f).exists()]
    return missing


def get_current_production(artifacts_dir: Path) -> int | None:
    production_link = artifacts_dir / "production"
    if production_link.is_symlink():
        target = os.readlink(production_link)
        # "v1" → 1
        try:
            return int(target.replace("v", ""))
        except ValueError:
            return None
    return None


def show_status(artifacts_dir: Path) -> None:
    registry = load_registry(artifacts_dir)
    current = get_current_production(artifacts_dir)

    print("=" * 60)
    print("  AIS Traffic Model — 프로덕션 상태")
    print("=" * 60)

    if current is not None:
        print(f"\n  현재 Production 버전: v{current}")
        version_dir = artifacts_dir / f"v{current}"
        meta = load_metadata(version_dir)
        if meta:
            print(f"  모델 변형: {meta.get('model_variant', 'unknown')}")
            print(f"  파라미터 수: {meta.get('parameters', 'unknown')}")
            final = meta.get("final_metrics", {})
            if final:
                print(f"  최종 val_loss: {final.get('val_loss', 'N/A')}")
                print(f"  최종 val_mae: {final.get('val_mae', 'N/A')}")
                print(f"  학습 Epochs: {final.get('epochs_trained', 'N/A')}")
    else:
        print("\n  ⚠️ Production 모델이 설정되지 않았습니다.")

    print(f"\n  등록된 버전 수: {len(registry.get('versions', {}))}")
    for ver, info in sorted(registry.get("versions", {}).items(), key=lambda x: int(x[0])):
        stage = info.get("stage", "none")
        variant = info.get("model_variant", "unknown")
        marker = " ← PRODUCTION" if int(ver) == current else ""
        print(f"    v{ver}: {variant} [{stage}]{marker}")

    print("=" * 60)


def load_eval_stats(version_dir: Path) -> dict | None:
    """eval_compare.json의 overall_stats(R²/SSIM/F1 등)를 로드합니다."""
    ec_path = version_dir / "eval_compare.json"
    if ec_path.exists():
        with open(ec_path, "r", encoding="utf-8") as f:
            return json.load(f).get("overall_stats")
    return None


def _entry(old_val, new_val, higher_better, tol=0.05):
    """단일 지표 비교 항목을 생성합니다. tol 이내 변화는 허용(통과)."""
    if higher_better:
        improved = new_val >= old_val * (1 - tol)
    else:
        improved = new_val <= old_val * (1 + tol)
    return {
        "current": old_val,
        "new": new_val,
        "change_pct": ((new_val - old_val) / old_val * 100) if old_val else 0,
        "higher_better": higher_better,
        "improved": new_val > old_val if higher_better else new_val < old_val,
        "passed": improved,
    }


def compare_models(
    artifacts_dir: Path, current_version: int, new_version: int
) -> tuple[bool, dict]:
    """두 버전의 성능을 비교합니다. (gate 모드용)

    게이트 규칙:
      1) val_loss(학습 목적함수)가 5% 이내 — 하드 게이트
      2) 정확도 지표(R²/SSIM/F1) 3개 중 2개 이상 개선 — 하드 게이트
      3) val_mae는 정보용 (sharp 예측이 MAE를 부풀리므로 단독 탈락 사유 제외)
    정확도 지표(eval_compare.json)가 없으면 기존 방식(val_loss+val_mae)으로 폴백합니다.
    """
    current_meta = load_metadata(artifacts_dir / f"v{current_version}")
    new_meta = load_metadata(artifacts_dir / f"v{new_version}")

    if not current_meta or not new_meta:
        return False, {"error": "메타데이터 로드 실패"}

    current_metrics = current_meta.get("final_metrics", {})
    new_metrics = new_meta.get("final_metrics", {})

    if not current_metrics or not new_metrics:
        return False, {"error": "성능 메트릭이 없습니다"}

    cur_eval = load_eval_stats(artifacts_dir / f"v{current_version}")
    new_eval = load_eval_stats(artifacts_dir / f"v{new_version}")
    accuracy_available = bool(cur_eval and new_eval and "mean_r2" in cur_eval and "mean_r2" in new_eval)

    # loss 함수가 다르면 val_loss 절댓값은 비교 불가 → 정보용으로 강등
    cur_loss = (current_meta.get("config", {}).get("model", {}) or {}).get("loss", "mse")
    new_loss = (new_meta.get("config", {}).get("model", {}) or {}).get("loss", "mse")
    same_loss = cur_loss == new_loss

    comparison: dict = {}
    passed = True

    # 1) val_loss — 동일 loss일 때만 하드 게이트 (loss가 다르면 절댓값 비교 무의미)
    if current_metrics.get("val_loss") and new_metrics.get("val_loss"):
        e = _entry(current_metrics["val_loss"], new_metrics["val_loss"], higher_better=False)
        e["role"] = "gate" if same_loss else "info"
        e["note"] = None if same_loss else f"loss 상이({cur_loss}≠{new_loss}) — 비교 제외"
        comparison["val_loss"] = e
        if e["role"] == "gate" and not e["passed"]:
            passed = False

    # 2) val_mae — 정확도 지표가 있으면 정보용, 없으면 하드 게이트(폴백)
    if current_metrics.get("val_mae") and new_metrics.get("val_mae"):
        e = _entry(current_metrics["val_mae"], new_metrics["val_mae"], higher_better=False)
        e["role"] = "info" if accuracy_available else "gate"
        comparison["val_mae"] = e
        if e["role"] == "gate" and not e["passed"]:
            passed = False

    # 3) 정확도 지표(R²/SSIM/F1) — 3개 중 2개 이상 개선 시 통과
    if accuracy_available:
        improved_count = 0
        for key, label in (("mean_r2", "R2"), ("mean_ssim", "SSIM"), ("mean_f1", "occupancy_f1")):
            if key in cur_eval and key in new_eval:
                e = _entry(cur_eval[key], new_eval[key], higher_better=True)
                e["role"] = "accuracy"
                comparison[label] = e
                if e["improved"]:
                    improved_count += 1
        comparison["_accuracy_summary"] = {"improved_count": improved_count, "required": 2}
        if improved_count < 2:
            passed = False

    return passed, comparison


def promote_version(artifacts_dir: Path, version: int, gate: bool = False) -> None:
    version_dir = artifacts_dir / f"v{version}"

    if not version_dir.exists():
        print(f"ERROR: v{version} 디렉토리가 존재하지 않습니다.", file=sys.stderr)
        sys.exit(1)

    # 번들 완전성 검증
    missing = validate_version_bundle(version_dir)
    if missing:
        print(f"ERROR: v{version} 번들에 누락된 파일이 있습니다: {missing}", file=sys.stderr)
        sys.exit(1)

    current = get_current_production(artifacts_dir)

    if current == version:
        print(f"v{version}은(는) 이미 프로덕션 버전입니다.")
        return

    # 성능 게이트 (옵션)
    if gate and current is not None:
        print(f"\n성능 비교: v{current} (현재) vs v{version} (신규)")
        passed, comparison = compare_models(artifacts_dir, current, version)

        role_label = {"gate": "[게이트]", "accuracy": "[정확도]", "info": "[정보]"}

        # 게이트/정확도/정보 순으로 정렬 출력
        order = {"gate": 0, "accuracy": 1, "info": 2}
        items = [(k, v) for k, v in comparison.items()
                 if isinstance(v, dict) and "change_pct" in v]
        items.sort(key=lambda kv: order.get(kv[1].get("role", "info"), 3))

        for metric, d in items:
            role = d.get("role", "info")
            arrow = "↑" if d.get("higher_better") else "↓"
            if role == "info":
                status = "(참고)"
            elif d["passed"]:
                status = "✅ PASS"
            else:
                status = "❌ FAIL"
            note = f"  · {d['note']}" if d.get("note") else ""
            print(
                f"  {role_label.get(role, ''):8s} {metric:14s}({arrow}) "
                f"{d['current']:.6f} → {d['new']:.6f} ({d['change_pct']:+.2f}%) {status}{note}"
            )

        summary = comparison.get("_accuracy_summary")
        if summary:
            print(
                f"\n  정확도 지표 개선: {summary['improved_count']}/3 "
                f"(통과 기준: {summary['required']}개 이상)"
            )

        if not passed:
            print(f"\n❌ 성능 게이트 미통과. v{version} 승격이 거부되었습니다.")
            sys.exit(1)

        print(f"\n✅ 성능 게이트 통과.")

    # 심링크 전환
    production_link = artifacts_dir / "production"
    if production_link.is_symlink() or production_link.exists():
        production_link.unlink()

    os.symlink(f"v{version}", str(production_link))
    print(f"\nproduction 심링크 전환: production → v{version}")

    # 레지스트리 업데이트
    registry = load_registry(artifacts_dir)

    # 기존 production 스테이지 해제
    for ver_key, ver_info in registry.get("versions", {}).items():
        if ver_info.get("stage") == "production":
            ver_info["stage"] = "archived"

    # 새 버전을 production으로 설정
    meta = load_metadata(version_dir)
    if str(version) not in registry.get("versions", {}):
        registry.setdefault("versions", {})[str(version)] = {}

    registry["versions"][str(version)]["stage"] = "production"
    if meta:
        registry["versions"][str(version)]["model_variant"] = meta.get("model_variant", "unknown")
        registry["versions"][str(version)]["source_run_id"] = meta.get("source_run_id", "unknown")

    registry["production_version"] = version
    save_registry(artifacts_dir, registry)

    if current is not None:
        print(f"프로덕션 전환 완료: v{current} → v{version}")
    else:
        print(f"프로덕션 설정 완료: v{version}")

    print("서빙 서버에 핫 리로드를 요청하려면:")
    print("  curl -X POST http://localhost:8000/admin/reload-model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="모델 버전 승격 관리")
    parser.add_argument("--version", type=int, help="승격할 버전 번호")
    parser.add_argument("--gate", action="store_true", help="성능 게이트 활성화 (현재 vs 신규 비교)")
    parser.add_argument("--status", action="store_true", help="현재 프로덕션 상태 확인")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = get_artifacts_dir()

    if args.status:
        show_status(artifacts_dir)
        return

    if args.version is None:
        print("ERROR: --version 또는 --status를 지정해주세요.", file=sys.stderr)
        sys.exit(1)

    promote_version(artifacts_dir, args.version, gate=args.gate)


if __name__ == "__main__":
    main()
