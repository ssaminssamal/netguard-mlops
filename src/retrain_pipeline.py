"""NetGuard MLOps 자동 재학습·모델 승격 파이프라인.

흐름
----
1. 운영(production) 모델이 없으면 기준 데이터로 초기 모델(v1)을 학습·등록·승격한다.
2. 신규 모니터링 배치가 들어오면 기준 분포 대비 PSI/KS 드리프트를 감지한다.
3. 드리프트가 임계 기준(기본: 피처 20% 이상)을 넘으면 신규 배치의 라벨을 반영해
   챌린저(challenger) 모델을 재학습한다.
4. 챌린저가 같은 신규 배치 홀드아웃에서 챔피언(champion)보다 충분히 좋을 때만
   (F1 개선 >= min_f1_delta, FPR 악화 <= max_fpr_increase) `models/production/` 으로 승격한다.
5. 모든 판단(드리프트 지표, 전·후 성능, 승격/거절 사유)은
   `reports/retraining_log.json`, `reports/registry.json` 에 기록한다.

모델 레지스트리 구조
--------------------
    models/registry/v{N}/model.joblib, meta.json   # 모든 학습 버전 보관
    models/production/model.joblib, model_meta.json # 현재 운영 모델
    models/production/history.jsonl                 # 승격 이력

실행 예시
---------
    python src/retrain_pipeline.py --fresh          # 전체 NSL-KDD 데모
    python src/retrain_pipeline.py --n-rows 20000   # 경량 실행
    python src/retrain_pipeline.py --status         # 현재 운영 모델 확인
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_pipeline import (  # noqa: E402
    ATTACK_CATEGORY_COLUMN,
    DRIFT_FEATURE_COLUMNS,
    RAW_CATEGORICAL_COLUMNS,
    RAW_FEATURE_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    TARGET_COLUMN,
    get_drift_features,
    load_nsl_kdd,
    prepare_ml_data,
    split_train_val,
)
from src.drift_detector import detect_drift  # noqa: E402
from src.train import (  # noqa: E402
    build_supervised_models,
    evaluate_predictions,
    tune_threshold,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
REGISTRY_DIR = MODELS_DIR / "registry"
PRODUCTION_DIR = MODELS_DIR / "production"
REPORTS_DIR = ROOT_DIR / "reports"
KST = timezone(timedelta(hours=9))

DEFAULT_CANDIDATE_MODEL = "hist_gradient_boosting"


def _now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 모델 학습 / 평가 / 레지스트리 유틸
# ---------------------------------------------------------------------------
def train_candidate_artifact(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_name: str = DEFAULT_CANDIDATE_MODEL,
    seed: int = 42,
) -> dict[str, Any]:
    """단일 모델을 학습해 서빙용 아티팩트 번들로 반환한다 (검증셋 F1 임계값 튜닝 포함)."""
    X_train, y_train, preprocessor = prepare_ml_data(train_df)
    X_val, y_val, _ = prepare_ml_data(val_df, preprocessor)

    models, skipped = build_supervised_models(seed, y_train)
    if model_name not in models:
        raise ValueError(f"사용할 수 없는 모델입니다: {model_name} (skipped={skipped})")
    model = models[model_name]
    model.fit(X_train, y_train)

    val_score = model.predict_proba(X_val)[:, 1]
    threshold = tune_threshold(y_val, val_score)
    val_metrics = evaluate_predictions(y_val, val_score, threshold)

    return {
        "model": model,
        "model_name": model_name,
        "threshold": float(threshold),
        "score_threshold": None,
        "preprocessor": preprocessor,
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "raw_categorical_columns": RAW_CATEGORICAL_COLUMNS,
        "raw_numeric_columns": RAW_NUMERIC_COLUMNS,
        "processed_feature_columns": preprocessor.feature_names_,
        "trained_at": _now_iso(),
        "seed": int(seed),
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "val_metrics": val_metrics,
        "test_metrics": None,
        "is_autoencoder": False,
        "n_features_raw": len(RAW_FEATURE_COLUMNS),
        "n_features_processed": int(X_train.shape[1]),
    }


def evaluate_artifact(artifact: dict[str, Any], labeled_df: pd.DataFrame) -> dict[str, float]:
    """아티팩트를 라벨 있는 배치에서 평가한다 (아티팩트 자체 임계값 사용)."""
    X = artifact["preprocessor"].transform(labeled_df)
    scores = np.asarray(artifact["model"].predict_proba(X)[:, 1], dtype=float)
    y_true = labeled_df[TARGET_COLUMN].astype(int).to_numpy()
    return evaluate_predictions(y_true, scores, float(artifact["threshold"]))


def should_promote(
    challenger_metrics: dict[str, float],
    champion_metrics: dict[str, float],
    min_f1_delta: float = 0.01,
    max_fpr_increase: float = 0.01,
) -> tuple[bool, str]:
    """승격 게이트: 챌린저가 F1 을 min_f1_delta 이상 개선하고 FPR 은 악화되지 않아야 한다."""
    f1_gain = float(challenger_metrics["f1"]) - float(champion_metrics["f1"])
    fpr_diff = float(challenger_metrics["fpr"]) - float(champion_metrics["fpr"])
    if f1_gain >= min_f1_delta and fpr_diff <= max_fpr_increase:
        return True, (
            f"challenger improved F1 by {f1_gain:+.4f} (>= {min_f1_delta}) "
            f"with FPR change {fpr_diff:+.4f} (<= {max_fpr_increase})"
        )
    reasons: list[str] = []
    if f1_gain < min_f1_delta:
        reasons.append(f"F1 gain {f1_gain:+.4f} < required {min_f1_delta}")
    if fpr_diff > max_fpr_increase:
        reasons.append(f"FPR increase {fpr_diff:+.4f} > allowed {max_fpr_increase}")
    return False, "; ".join(reasons)


def _next_version(models_dir: Path) -> int:
    registry_dir = Path(models_dir) / "registry"
    max_version = 0
    if registry_dir.exists():
        for p in registry_dir.iterdir():
            if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit():
                max_version = max(max_version, int(p.name[1:]))
    return max_version + 1


def register_model(
    artifact: dict[str, Any],
    meta: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> Path:
    """models/registry/v{N}/ 에 모델과 메타데이터를 저장한다."""
    version = meta["version"]
    version_dir = Path(models_dir) / "registry" / version
    version_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, version_dir / "model.joblib")
    with open(version_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return version_dir


def promote_to_production(
    artifact: dict[str, Any],
    meta: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> Path:
    """레지스트리 버전을 models/production/ 으로 승격(복사)한다."""
    production_dir = Path(models_dir) / "production"
    production_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, production_dir / "model.joblib")
    with open(production_dir / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(production_dir / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    return production_dir


def load_production(models_dir: Path = MODELS_DIR) -> tuple[dict[str, Any], dict[str, Any]] | None:
    production_dir = Path(models_dir) / "production"
    model_path = production_dir / "model.joblib"
    meta_path = production_dir / "model_meta.json"
    if not model_path.exists() or not meta_path.exists():
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return joblib.load(model_path), meta


def build_registry_index(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """레지스트리 폴더를 스캔해 registry.json 내용을 만든다."""
    registry_dir = Path(models_dir) / "registry"
    versions: list[dict[str, Any]] = []
    if registry_dir.exists():
        for p in sorted(registry_dir.iterdir()):
            meta_path = p / "meta.json"
            if p.is_dir() and meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    versions.append(json.load(f))
    production_meta = None
    prod_meta_path = Path(models_dir) / "production" / "model_meta.json"
    if prod_meta_path.exists():
        with open(prod_meta_path, "r", encoding="utf-8") as f:
            production_meta = json.load(f)
    return {
        "updated_at": _now_iso(),
        "production_version": production_meta["version"] if production_meta else None,
        "versions": versions,
    }


# ---------------------------------------------------------------------------
# 모니터링 배치 시뮬레이션
# ---------------------------------------------------------------------------
def build_demo_batches(
    n_rows: int | None = None,
    seed: int = 42,
    batches: int = 3,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """초기 학습 풀과 모니터링 배치 목록을 만든다.

    - in-distribution 배치: KDDTrain+ 에서 떼어 둔 동일 분포 홀드아웃 (드리프트 없음)
    - shifted 배치: 공식 KDDTest+ 를 순서대로 분할 (시기·공격 유형 변화, 미지 공격 포함)
    """
    if batches < 2:
        raise ValueError("batches 는 2 이상이어야 합니다 (동일 분포 1 + 변화 배치 1 이상).")
    train_df = load_nsl_kdd("train", n_rows=n_rows, seed=seed)
    initial_pool, monitor_holdout = train_test_split(
        train_df, test_size=0.15, random_state=seed, stratify=train_df[TARGET_COLUMN]
    )
    initial_pool = initial_pool.reset_index(drop=True)
    monitor_holdout = monitor_holdout.reset_index(drop=True)

    in_dist_size = min(len(monitor_holdout), 3000)
    in_dist_df = monitor_holdout.sample(n=in_dist_size, random_state=seed + 7).reset_index(drop=True)

    test_n_rows = None if n_rows is None else max(2000, min(n_rows, 6000))
    test_df = load_nsl_kdd("test", n_rows=test_n_rows, seed=seed + 1)
    n_shifted = batches - 1
    boundaries = np.linspace(0, len(test_df), n_shifted + 1, dtype=int)
    chunks = [
        test_df.iloc[boundaries[i] : boundaries[i + 1]] for i in range(n_shifted)
    ]

    batch_list: list[dict[str, Any]] = [
        {
            "name": "batch_0_in_distribution",
            "description": "KDDTrain+ 홀드아웃 (동일 분포, 기준선 확인)",
            "df": in_dist_df,
        }
    ]
    for i, chunk in enumerate(chunks, start=1):
        batch_list.append(
            {
                "name": f"batch_{i}_shifted_kddtest",
                "description": f"KDDTest+ 구간 {i}/{n_shifted} (분포·공격 유형 변화)",
                "df": chunk.reset_index(drop=True),
            }
        )
    return initial_pool, batch_list


# ---------------------------------------------------------------------------
# 메인 오케스트레이션
# ---------------------------------------------------------------------------
def _summarize_drift(drift_report: dict[str, Any]) -> dict[str, Any]:
    return {
        "overall_drift": drift_report["overall_drift"],
        "drift_ratio": drift_report["drift_ratio"],
        "drifted_feature_count": drift_report["drifted_feature_count"],
        "n_features": drift_report["n_features"],
        "drifted_features": drift_report["drifted_features"],
        "top_psi": sorted(
            (
                {"feature": k, "psi": v["psi"], "psi_level": v["psi_level"], "ks_p_value": v["ks_p_value"]}
                for k, v in drift_report["features"].items()
            ),
            key=lambda r: r["psi"],
            reverse=True,
        )[:10],
    }


def run_retraining_demo(
    n_rows: int | None = None,
    seed: int = 42,
    batches: int = 3,
    model_name: str = DEFAULT_CANDIDATE_MODEL,
    min_f1_delta: float = 0.01,
    max_fpr_increase: float = 0.01,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    retrain_ratio: float = 0.55,
    val_ratio: float = 0.15,
    drift_feature_ratio_threshold: float = 0.20,
    verbose: bool = True,
) -> dict[str, Any]:
    """드리프트 감지 -> 조건부 재학습 -> 승격 게이트 전체 사이클을 실행한다."""
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1) 초기 운영 모델(v1) 준비 -------------------------------------------
    initial_pool, batch_list = build_demo_batches(n_rows=n_rows, seed=seed, batches=batches)
    init_train_df, init_val_df = split_train_val(initial_pool, val_ratio=0.2, seed=seed)

    production = load_production(models_dir)
    if production is None:
        version = f"v{_next_version(models_dir)}"
        if verbose:
            print(f"[init] 운영 모델이 없어 초기 모델 {version} 을 학습합니다 "
                  f"(train={len(init_train_df):,}, val={len(init_val_df):,})...")
        v1_artifact = train_candidate_artifact(init_train_df, init_val_df, model_name=model_name, seed=seed)
        v1_meta = {
            "version": version,
            "created_at": _now_iso(),
            "promoted_at": _now_iso(),
            "promotion_reason": "initial production model",
            "model_name": model_name,
            "threshold": v1_artifact["threshold"],
            "train_size": int(len(init_train_df)),
            "val_size": int(len(init_val_df)),
            "val_metrics": v1_artifact["val_metrics"],
            "holdout_metrics_at_promotion": None,
            "drift_context": None,
            "seed": seed,
        }
        register_model(v1_artifact, v1_meta, models_dir)
        promote_to_production(v1_artifact, v1_meta, models_dir)
        champion_artifact, champion_meta = v1_artifact, v1_meta
    else:
        champion_artifact, champion_meta = production
        if verbose:
            print(f"[init] 기존 운영 모델 {champion_meta['version']} 사용")

    # 기준 분포 = 현재 운영 모델의 학습 기준 데이터 (온라인에서는 기준 스냅샷을 보관)
    reference_features = get_drift_features(init_train_df)

    steps: list[dict[str, Any]] = []
    for batch in batch_list:
        batch_df: pd.DataFrame = batch["df"]
        if verbose:
            print(f"\n=== {batch['name']} ({len(batch_df):,} rows) | {batch['description']} ===")

        # 2) 드리프트 감지 --------------------------------------------------
        drift_report = detect_drift(
            reference_features,
            get_drift_features(batch_df),
            drift_ratio_threshold=drift_feature_ratio_threshold,
        )
        drift_summary = _summarize_drift(drift_report)
        if verbose:
            print(
                f"[drift] overall={drift_summary['overall_drift']} "
                f"ratio={drift_summary['drift_ratio']:.2%} "
                f"({drift_summary['drifted_feature_count']}/{drift_summary['n_features']}) "
                f"top PSI={drift_summary['top_psi'][0]['feature']}:{drift_summary['top_psi'][0]['psi']}"
            )

        step: dict[str, Any] = {
            "batch_name": batch["name"],
            "description": batch["description"],
            "n_rows": int(len(batch_df)),
            "positive_rate": round(float(batch_df[TARGET_COLUMN].mean()), 4),
            "champion_version_before": champion_meta["version"],
            "drift": drift_summary,
        }

        if not drift_report["overall_drift"]:
            step.update(
                {
                    "action": "no_action",
                    "reason": "no significant drift detected; production model kept",
                    "promoted": False,
                }
            )
            steps.append(step)
            if verbose:
                print("[action] no_action - 드리프트 없음, 재학습 생략")
            continue

        # 3) 라벨 도착 시뮬레이션: 재학습 / 임계값 보정 / 홀드아웃 평가 분리
        try:
            retrain_part, rest = train_test_split(
                batch_df,
                test_size=1.0 - retrain_ratio,
                random_state=seed + 11,
                stratify=batch_df[TARGET_COLUMN],
            )
            val_share_of_rest = val_ratio / (1.0 - retrain_ratio)
            holdout_part, val_part = train_test_split(
                rest,
                test_size=val_share_of_rest,
                random_state=seed + 13,
                stratify=rest[TARGET_COLUMN],
            )
        except ValueError:
            # 공격 클래스가 너무 적은 경우: 라벨 비층화 분할로 폴백
            retrain_part, rest = train_test_split(
                batch_df, test_size=1.0 - retrain_ratio, random_state=seed + 11
            )
            val_share_of_rest = val_ratio / (1.0 - retrain_ratio)
            holdout_part, val_part = train_test_split(
                rest,
                test_size=val_share_of_rest,
                random_state=seed + 13,
            )
        retrain_part = retrain_part.reset_index(drop=True)
        val_part = val_part.reset_index(drop=True)
        holdout_part = holdout_part.reset_index(drop=True)

        if verbose:
            print(
                f"[retrain] 챌린저 학습: 기준 {len(init_train_df):,} + 신규 라벨 {len(retrain_part):,} "
                f"(val={len(val_part):,}, holdout={len(holdout_part):,})"
            )
        combined_train = pd.concat([init_train_df, retrain_part], ignore_index=True)
        t0 = time.perf_counter()
        candidate_artifact = train_candidate_artifact(
            combined_train, val_part, model_name=model_name, seed=seed
        )
        train_seconds = time.perf_counter() - t0

        # 4) 동일 홀드아웃에서 챔피언 vs 챌린저 비교 -------------------------
        champion_metrics = evaluate_artifact(champion_artifact, holdout_part)
        challenger_metrics = evaluate_artifact(candidate_artifact, holdout_part)
        promote, reason = should_promote(
            challenger_metrics,
            champion_metrics,
            min_f1_delta=min_f1_delta,
            max_fpr_increase=max_fpr_increase,
        )
        if verbose:
            print(
                f"[compare] champion {champion_meta['version']}: F1={champion_metrics['f1']:.4f} "
                f"FPR={champion_metrics['fpr']:.4f} | challenger: F1={challenger_metrics['f1']:.4f} "
                f"FPR={challenger_metrics['fpr']:.4f} -> promote={promote} ({reason})"
            )

        step.update(
            {
                "retrain": {
                    "model_name": model_name,
                    "train_rows": int(len(combined_train)),
                    "new_labeled_rows": int(len(retrain_part)),
                    "val_rows": int(len(val_part)),
                    "holdout_rows": int(len(holdout_part)),
                    "train_seconds": round(train_seconds, 2),
                    "threshold": candidate_artifact["threshold"],
                },
                "champion_metrics_on_holdout": champion_metrics,
                "challenger_metrics_on_holdout": challenger_metrics,
                "promotion_rule": {
                    "min_f1_delta": min_f1_delta,
                    "max_fpr_increase": max_fpr_increase,
                },
                "promoted": bool(promote),
            }
        )

        if promote:
            new_version = f"v{_next_version(models_dir)}"
            new_meta = {
                "version": new_version,
                "created_at": _now_iso(),
                "promoted_at": _now_iso(),
                "promotion_reason": reason,
                "model_name": model_name,
                "threshold": candidate_artifact["threshold"],
                "train_size": int(len(combined_train)),
                "val_size": int(len(val_part)),
                "val_metrics": candidate_artifact["val_metrics"],
                "holdout_metrics_at_promotion": challenger_metrics,
                "previous_champion_metrics_on_holdout": champion_metrics,
                "drift_context": {
                    "batch_name": batch["name"],
                    "overall_drift": True,
                    "drift_ratio": drift_summary["drift_ratio"],
                    "drifted_features": drift_summary["drifted_features"],
                },
                "seed": seed,
            }
            register_model(candidate_artifact, new_meta, models_dir)
            promote_to_production(candidate_artifact, new_meta, models_dir)
            champion_artifact, champion_meta = candidate_artifact, new_meta
            # 운영 기준 분포를 새 트래픽 분포로 갱신
            reference_features = get_drift_features(batch_df)
            step.update(
                {
                    "action": "promoted",
                    "reason": reason,
                    "new_version": new_version,
                    "champion_version_after": new_version,
                }
            )
            if verbose:
                print(f"[registry] {new_version} 승격 완료 -> models/production/")
        else:
            step.update(
                {
                    "action": "retrain_rejected",
                    "reason": reason,
                    "champion_version_after": champion_meta["version"],
                }
            )
            if verbose:
                print(f"[registry] 승격 거절 - 운영 모델 {champion_meta['version']} 유지")

        steps.append(step)

    # 5) 로그/레지스트리 인덱스 저장 ----------------------------------------
    registry_index = build_registry_index(models_dir)
    with open(reports_dir / "registry.json", "w", encoding="utf-8") as f:
        json.dump(registry_index, f, ensure_ascii=False, indent=2)

    log = {
        "generated_at": _now_iso(),
        "dataset": "NSL-KDD",
        "config": {
            "seed": seed,
            "n_rows": n_rows,
            "batches": batches,
            "model_name": model_name,
            "min_f1_delta": min_f1_delta,
            "max_fpr_increase": max_fpr_increase,
            "retrain_ratio": retrain_ratio,
            "val_ratio": val_ratio,
            "drift_feature_ratio_threshold": drift_feature_ratio_threshold,
        },
        "initial_production_version": registry_index["versions"][0]["version"]
        if registry_index["versions"]
        else None,
        "final_production_version": champion_meta["version"],
        "steps": steps,
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    with open(reports_dir / "retraining_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"\n[saved] {reports_dir / 'retraining_log.json'}")
        print(f"[saved] {reports_dir / 'registry.json'}")
        print(f"[done] 최종 운영 버전: {champion_meta['version']} | {log['total_seconds']}s")
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description="NetGuard MLOps 드리프트 기반 자동 재학습/승격")
    parser.add_argument("--n-rows", type=int, default=None, help="학습 데이터 샘플 행 수 (기본: 전체)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batches", type=int, default=3, help="모니터링 배치 수 (동일분포 1 + 변화 배치들)")
    parser.add_argument("--model-name", default=DEFAULT_CANDIDATE_MODEL)
    parser.add_argument("--min-f1-delta", type=float, default=0.01)
    parser.add_argument("--max-fpr-increase", type=float, default=0.01)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--fresh", action="store_true", help="데모 전에 registry/production 초기화")
    parser.add_argument("--status", action="store_true", help="현재 운영 모델/레지스트리 상태 출력")
    args = parser.parse_args()

    if args.status:
        production = load_production(args.models_dir)
        if production is None:
            print("운영 모델이 없습니다.")
            return
        _, meta = production
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return

    if args.fresh:
        for d in (
            args.models_dir / "registry",
            args.models_dir / "production",
        ):
            if d.exists():
                shutil.rmtree(d)

    run_retraining_demo(
        n_rows=args.n_rows,
        seed=args.seed,
        batches=args.batches,
        model_name=args.model_name,
        min_f1_delta=args.min_f1_delta,
        max_fpr_increase=args.max_fpr_increase,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
