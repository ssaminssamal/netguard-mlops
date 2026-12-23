"""NetGuard MLOps 모델 학습·비교 스크립트.

NSL-KDD 로 정통 정형 ML 모델과 PyTorch Autoencoder(비지도 이상탐지)를 학습하고
검증셋에서 F1·ROC-AUC·PR-AUC·FPR 을 비교한 뒤, 최고 모델을 아티팩트로 저장한다.

산출물
------
- models/best_model.joblib   : 서빙용 최고 모델 번들 (모델 + 전처리기 + 임계값 + 메타)
- models/autoencoder.joblib  : 딥러닝 이상탐지 모델 단독 번들 (항상 저장)
- reports/metrics.json       : 모델별 검증/테스트 지표 및 선정 결과
- reports/feature_importance.json : Permutation Importance (+ 가능 시 Tree SHAP)

실행 예시
---------
    python src/train.py                     # 전체 NSL-KDD (125,973행)
    python src/train.py --n-rows 20000      # 경량 실행
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_pipeline import (  # noqa: E402
    RAW_CATEGORICAL_COLUMNS,
    RAW_FEATURE_COLUMNS,
    RAW_NUMERIC_COLUMNS,
    TARGET_COLUMN,
    TrafficPreprocessor,
    get_drift_features,
    load_nsl_kdd,
    prepare_ml_data,
    split_train_val,
)
from src.deep_model import AutoencoderDetector  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
KST = timezone(timedelta(hours=9))


def _now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 모델 정의
# ---------------------------------------------------------------------------
def build_supervised_models(seed: int, y_train: pd.Series) -> tuple[dict[str, Any], dict[str, str]]:
    """정통 정형 ML 모델 딕셔너리와 (선택 라이브러리 미설치 등) 미사용 사유."""
    models: dict[str, Any] = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        alpha=1.0,  # = 1/C (C=1.0)
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=seed,
        ),
    }
    skipped: dict[str, str] = {}

    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
            verbosity=-1,
        )
    except Exception as exc:  # pragma: no cover - 환경 의존
        skipped["lightgbm"] = f"{type(exc).__name__}: {exc}"

    try:
        from xgboost import XGBClassifier

        n_pos = int(y_train.sum())
        n_neg = int(len(y_train) - n_pos)
        scale_pos_weight = (n_neg / max(n_pos, 1)) * 1.0
        models["xgboost"] = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )
    except Exception as exc:  # pragma: no cover - 환경 의존
        skipped["xgboost"] = f"{type(exc).__name__}: {exc}"

    return models, skipped


def build_autoencoder(seed: int, epochs: int = 25, latent_dim: int = 16) -> AutoencoderDetector:
    return AutoencoderDetector(
        hidden_dims=(64, 32),
        latent_dim=latent_dim,
        epochs=epochs,
        batch_size=512,
        learning_rate=1e-3,
        weight_decay=1e-5,
        dropout=0.1,
        patience=5,
        threshold_quantile=0.99,
        seed=seed,
        verbose=False,
    )


# ---------------------------------------------------------------------------
# 평가 지표 & 임계값
# ---------------------------------------------------------------------------
def _safe_auc(metric_fn: Callable[..., float], y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(metric_fn(y_true, y_score))
    except ValueError:
        return float("nan")


def evaluate_predictions(
    y_true: Any,
    y_score: Any,
    threshold: float = 0.5,
) -> dict[str, float]:
    """확률/점수와 임계값으로 F1, ROC-AUC, PR-AUC, FPR 등 계산."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_score_arr = np.asarray(y_score, dtype=float)
    y_pred = (y_score_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(_safe_auc(roc_auc_score, y_true_arr, y_score_arr), 4),
        "pr_auc": round(_safe_auc(average_precision_score, y_true_arr, y_score_arr), 4),
        "fpr": round(float(fpr), 4),
        "tpr": round(float(tpr), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "threshold": round(float(threshold), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def tune_threshold(
    y_true: Any,
    y_score: Any,
    grid: np.ndarray | None = None,
) -> float:
    """검증셋 F1 최대화 임계값 (동률 시 FPR 이 낮은 쪽)."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_score_arr = np.asarray(y_score, dtype=float)
    if grid is None:
        grid = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.5
    best_key = (-1.0, -1.0)
    for thr in grid:
        y_pred = (y_score_arr >= thr).astype(int)
        f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
        tn, fp, _, _ = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        key = (f1, -fpr)
        if key > best_key:
            best_key = key
            best_threshold = float(thr)
    return best_threshold


def tune_threshold_quantile(y_true: Any, scores: Any, n_grid: int = 200) -> float:
    """비지도 모델(재구성 오차 등 비확률 점수)용 임계값 탐색 (분위수 그리드)."""
    scores_arr = np.asarray(scores, dtype=float)
    grid = np.unique(
        np.quantile(scores_arr, np.linspace(0.50, 0.999, n_grid))
    )
    if len(grid) == 0:
        return float(np.median(scores_arr))
    return tune_threshold(y_true, scores_arr, grid=grid)


# ---------------------------------------------------------------------------
# 원인 피처 설명 (Permutation Importance + 선택적 SHAP)
# ---------------------------------------------------------------------------
def predict_anomaly_proba(
    model: Any,
    preprocessor: TrafficPreprocessor,
    raw_df: pd.DataFrame,
) -> np.ndarray:
    """원시 레코드 DataFrame -> 이상 확률(P(attack))."""
    X = preprocessor.transform(raw_df)
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def compute_permutation_importance(
    model: Any,
    preprocessor: TrafficPreprocessor,
    val_raw_df: pd.DataFrame,
    threshold: float,
    max_rows: int = 2000,
    n_repeats: int = 2,
    seed: int = 42,
    feature_columns: list[str] | None = None,
) -> list[dict[str, float]]:
    """원시 피처 단위 Permutation Importance (F1 감소량).

    검증셋의 원시 컬럼을 하나씩 무작위로 섞은 뒤 전처리·예측을 다시 수행해
    F1 이 얼마나 떨어지는지 측정한다. 모델 종류와 무관하게 동작한다.
    """
    feature_columns = feature_columns or RAW_FEATURE_COLUMNS
    rng = np.random.default_rng(seed)
    eval_df = val_raw_df.reset_index(drop=True)
    if len(eval_df) > max_rows:
        idx = rng.choice(len(eval_df), size=max_rows, replace=False)
        eval_df = eval_df.iloc[np.sort(idx)].reset_index(drop=True)
    y_true = eval_df[TARGET_COLUMN].astype(int).to_numpy()

    base_scores = predict_anomaly_proba(model, preprocessor, eval_df)
    base_f1 = float(f1_score(y_true, (base_scores >= threshold).astype(int), zero_division=0))

    results: list[dict[str, float]] = []
    for col in feature_columns:
        drops: list[float] = []
        for _ in range(n_repeats):
            permuted = eval_df.copy()
            permuted[col] = rng.permutation(permuted[col].to_numpy())
            scores = predict_anomaly_proba(model, preprocessor, permuted)
            f1 = float(
                f1_score(y_true, (scores >= threshold).astype(int), zero_division=0)
            )
            drops.append(base_f1 - f1)
        results.append(
            {
                "feature": col,
                "importance_mean": round(float(np.mean(drops)), 5),
                "importance_std": round(float(np.std(drops)), 5),
            }
        )
    results.sort(key=lambda r: r["importance_mean"], reverse=True)
    return results


def compute_shap_importance(
    model_name: str,
    model: Any,
    preprocessor: TrafficPreprocessor,
    val_raw_df: pd.DataFrame,
    max_rows: int = 300,
    seed: int = 42,
) -> dict[str, Any] | None:
    """트리 계열 모델에 대해 Tree SHAP 기반 피처 기여도 계산 (선택 기능)."""
    if model_name not in ("random_forest", "lightgbm", "xgboost"):
        return None
    try:
        import shap
    except Exception as exc:  # pragma: no cover - 환경 의존
        return {"method": "shap_tree", "error": f"{type(exc).__name__}: {exc}"}

    try:
        eval_df = val_raw_df.reset_index(drop=True)
        rng = np.random.default_rng(seed)
        if len(eval_df) > max_rows:
            idx = rng.choice(len(eval_df), size=max_rows, replace=False)
            eval_df = eval_df.iloc[np.sort(idx)].reset_index(drop=True)
        X = preprocessor.transform(eval_df)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:  # (n, features, classes)
            shap_values = shap_values[:, :, -1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:20]
        return {
            "method": "shap_tree",
            "n_rows": int(len(X)),
            "top_features": [
                {
                    "feature": preprocessor.feature_names_[int(i)],
                    "mean_abs_shap": round(float(mean_abs[int(i)]), 6),
                }
                for i in order
            ],
        }
    except Exception as exc:  # pragma: no cover - 모델/버전 의존
        return {"method": "shap_tree", "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 학습 파이프라인
# ---------------------------------------------------------------------------
def train_pipeline(
    n_rows: int | None = None,
    seed: int = 42,
    model_dir: Path = MODELS_DIR,
    report_dir: Path = REPORTS_DIR,
    save: bool = True,
    include_deep: bool = True,
    ae_epochs: int = 25,
    ae_hidden_dims: tuple[int, ...] = (64, 32),
    ae_latent_dim: int = 16,
    compute_importance: bool = True,
    importance_max_rows: int = 2000,
    test_n_rows: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """전체 학습·비교·저장 파이프라인. reports/metrics.json 내용을 반환한다."""
    model_dir = Path(model_dir)
    report_dir = Path(report_dir)
    if save:
        model_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    # 1) 데이터 로드 & 분리 -------------------------------------------------
    train_full = load_nsl_kdd("train", n_rows=n_rows, seed=seed)
    train_df, val_df = split_train_val(train_full, val_ratio=0.2, seed=seed)
    if test_n_rows is None:
        test_limit = None if n_rows is None else max(2000, min(n_rows // 4, 6000))
        test_df = load_nsl_kdd("test", n_rows=test_limit, seed=seed + 1)
    else:
        test_df = load_nsl_kdd("test", n_rows=test_n_rows, seed=seed + 1)

    X_train, y_train, preprocessor = prepare_ml_data(train_df)
    X_val, y_val, _ = prepare_ml_data(val_df, preprocessor)
    X_test, y_test, _ = prepare_ml_data(test_df, preprocessor)
    if verbose:
        print(
            f"[data] train={len(train_df):,} val={len(val_df):,} test={len(test_df):,} "
            f"| raw_features={len(RAW_FEATURE_COLUMNS)} processed={X_train.shape[1]} "
            f"| train positive rate={y_train.mean():.3f}"
        )

    # 2) 모델 학습 & 비교 ---------------------------------------------------
    results: dict[str, Any] = {}
    fitted: dict[str, Any] = {}
    skipped: dict[str, str] = {}

    supervised_models, skipped = build_supervised_models(seed, y_train)
    for name, model in supervised_models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0

        val_score = model.predict_proba(X_val)[:, 1]
        threshold = tune_threshold(y_val, val_score)
        val_metrics = evaluate_predictions(y_val, val_score, threshold)
        test_score = model.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(y_test, test_score, threshold)

        fitted[name] = model
        results[name] = {
            "available": True,
            "threshold": round(float(threshold), 4),
            "score_threshold": None,
            "fit_seconds": round(fit_seconds, 2),
            "val": val_metrics,
            "test": test_metrics,
        }
        if verbose:
            print(
                f"  - {name:<22} val F1={val_metrics['f1']:.4f} ROC-AUC={val_metrics['roc_auc']:.4f} "
                f"PR-AUC={val_metrics['pr_auc']:.4f} FPR={val_metrics['fpr']:.4f} ({fit_seconds:.1f}s)"
            )

    ae_detector: AutoencoderDetector | None = None
    if include_deep:
        try:
            t0 = time.perf_counter()
            X_normal_train = X_train[y_train.to_numpy() == 0]
            ae_detector = AutoencoderDetector(
                hidden_dims=ae_hidden_dims,
                latent_dim=ae_latent_dim,
                epochs=ae_epochs,
                batch_size=512,
                learning_rate=1e-3,
                weight_decay=1e-5,
                dropout=0.1,
                patience=5,
                threshold_quantile=0.99,
                seed=seed,
                verbose=False,
            ).fit(X_normal_train)
            # 검증셋 F1 최대화로 재구성 오차 임계값 보정
            val_scores_raw = ae_detector.score_samples(X_val)
            score_threshold = tune_threshold_quantile(y_val, val_scores_raw)
            ae_detector.set_threshold(score_threshold)
            fit_seconds = time.perf_counter() - t0

            val_proba = ae_detector.predict_proba(X_val)[:, 1]
            val_metrics = evaluate_predictions(y_val, val_proba, 0.5)
            test_proba = ae_detector.predict_proba(X_test)[:, 1]
            test_metrics = evaluate_predictions(y_test, test_proba, 0.5)

            fitted["autoencoder"] = ae_detector
            results["autoencoder"] = {
                "available": True,
                "threshold": 0.5,
                "score_threshold": round(float(score_threshold), 6),
                "fit_seconds": round(fit_seconds, 2),
                "epochs_trained": int(ae_detector.epochs_trained_),
                "val": val_metrics,
                "test": test_metrics,
            }
            if verbose:
                print(
                    f"  - {'autoencoder':<22} val F1={val_metrics['f1']:.4f} ROC-AUC={val_metrics['roc_auc']:.4f} "
                    f"PR-AUC={val_metrics['pr_auc']:.4f} FPR={val_metrics['fpr']:.4f} ({fit_seconds:.1f}s, "
                    f"epochs={ae_detector.epochs_trained_})"
                )
        except Exception as exc:  # pragma: no cover - torch 미설치 등
            skipped["autoencoder"] = f"{type(exc).__name__}: {exc}"

    if not fitted:
        raise RuntimeError(f"학습 가능한 모델이 없습니다: {skipped}")

    # 3) 최고 모델 선정: 검증 F1 -> 낮은 FPR -> 높은 PR-AUC ----------------
    def _rank_key(name: str) -> tuple[float, float, float]:
        m = results[name]["val"]
        return (m["f1"], -m["fpr"], m["pr_auc"] if np.isfinite(m["pr_auc"]) else -1.0)

    best_name = max(fitted, key=_rank_key)
    best_model = fitted[best_name]
    best_result = results[best_name]
    best_threshold = float(best_result["threshold"])
    best_is_ae = best_name == "autoencoder"

    trained_at = _now_iso()
    artifact: dict[str, Any] = {
        "model": best_model,
        "model_name": best_name,
        "threshold": best_threshold,
        "score_threshold": best_result.get("score_threshold"),
        "preprocessor": preprocessor,
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "raw_categorical_columns": RAW_CATEGORICAL_COLUMNS,
        "raw_numeric_columns": RAW_NUMERIC_COLUMNS,
        "processed_feature_columns": preprocessor.feature_names_,
        "trained_at": trained_at,
        "seed": int(seed),
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "test_size": int(len(test_df)),
        "val_metrics": best_result["val"],
        "test_metrics": best_result["test"],
        "is_autoencoder": bool(best_is_ae),
        "n_features_raw": len(RAW_FEATURE_COLUMNS),
        "n_features_processed": int(X_train.shape[1]),
    }

    if save:
        joblib.dump(artifact, model_dir / "best_model.joblib")
        if ae_detector is not None:
            ae_artifact = {
                **artifact,
                "model": ae_detector,
                "model_name": "autoencoder",
                "threshold": 0.5,
                "score_threshold": results["autoencoder"].get("score_threshold"),
                "val_metrics": results["autoencoder"]["val"],
                "test_metrics": results["autoencoder"]["test"],
                "is_autoencoder": True,
            }
            joblib.dump(ae_artifact, model_dir / "autoencoder.joblib")

    # 4) 원인 피처 설명 -----------------------------------------------------
    feature_importance: dict[str, Any] | None = None
    if compute_importance and save:
        if verbose:
            print("[explain] permutation importance 계산 중...")
        perm = compute_permutation_importance(
            best_model,
            preprocessor,
            val_df,
            threshold=best_threshold,
            max_rows=importance_max_rows,
            n_repeats=2,
            seed=seed,
        )
        shap_info = compute_shap_importance(best_name, best_model, preprocessor, val_df, seed=seed)
        feature_importance = {
            "model_name": best_name,
            "generated_at": trained_at,
            "method": "permutation_importance_raw_features",
            "metric": "f1_drop",
            "n_rows": int(min(len(val_df), importance_max_rows)),
            "n_repeats": 2,
            "top_features": perm[:10],
            "all_features": perm,
            "shap": shap_info,
        }
        with open(report_dir / "feature_importance.json", "w", encoding="utf-8") as f:
            json.dump(feature_importance, f, ensure_ascii=False, indent=2)
        if verbose:
            top5 = ", ".join(
                f"{r['feature']}({r['importance_mean']:.4f})" for r in perm[:5]
            )
            print(f"[explain] top5: {top5}")

    # 5) 리포트 저장 --------------------------------------------------------
    report: dict[str, Any] = {
        "generated_at": trained_at,
        "project": "NetGuard MLOps",
        "dataset": {
            "name": "NSL-KDD",
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "n_features_raw": len(RAW_FEATURE_COLUMNS),
            "n_features_processed": int(X_train.shape[1]),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "seed": int(seed),
        },
        "evaluation": {
            "selection_metric": "f1",
            "selection_split": "validation",
            "threshold_policy": "per-model F1-maximizing threshold on validation set",
            "holdout": "official KDDTest+ (unseen attacks included)",
        },
        "models": results,
        "skipped_models": skipped,
        "best_model": {
            "name": best_name,
            "threshold": best_threshold,
            "score_threshold": best_result.get("score_threshold"),
            "val": best_result["val"],
            "test": best_result["test"],
            "artifact_path": "models/best_model.joblib",
        },
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    if save:
        with open(report_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    if verbose:
        print("\n=== 검증셋 모델 비교 (임계값: 모델별 검증 F1 최대화) ===")
        header = f"{'model':<24}{'F1':>8}{'ROC-AUC':>10}{'PR-AUC':>10}{'FPR':>8}{'FPR@test':>10}"
        print(header)
        print("-" * len(header))
        for name in results:
            m = results[name]["val"]
            t = results[name]["test"]
            print(
                f"{name:<24}{m['f1']:>8.4f}{m['roc_auc']:>10.4f}{m['pr_auc']:>10.4f}"
                f"{m['fpr']:>8.4f}{t['fpr']:>10.4f}"
            )
        print(f"\n[best] {best_name} (val F1={best_result['val']['f1']:.4f}, "
              f"test F1={best_result['test']['f1']:.4f}, threshold={best_threshold})")
        if skipped:
            print(f"[skipped] {skipped}")
        if save:
            print(f"[saved] {model_dir / 'best_model.joblib'}")
            print(f"[saved] {report_dir / 'metrics.json'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="NetGuard MLOps 학습·비교")
    parser.add_argument("--n-rows", type=int, default=None, help="학습 데이터 샘플 행 수 (기본: 전체)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25, help="Autoencoder 최대 에폭")
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--no-deep", action="store_true", help="Autoencoder 학습 생략")
    parser.add_argument("--no-importance", action="store_true", help="피처 중요도 계산 생략")
    args = parser.parse_args()

    train_pipeline(
        n_rows=args.n_rows,
        seed=args.seed,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
        include_deep=not args.no_deep,
        ae_epochs=args.epochs,
        compute_importance=not args.no_importance,
    )


if __name__ == "__main__":
    main()
