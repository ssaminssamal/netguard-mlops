"""NetGuard MLOps 대시보드 핵심 로직 (UI 와 분리된 순수 함수).

Streamlit 앱(:mod:`dashboard.app`)이 쓰는 리포트 로더·집계·예측 함수를 모아 두었다.
Streamlit 없이 임포트할 수 있어 헤드리스 환경(CI 포함)에서 단위 테스트가 가능하다.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_pipeline import (  # noqa: E402
    RAW_CATEGORICAL_COLUMNS,
    RAW_FEATURE_COLUMNS,
    RAW_NUMERIC_COLUMNS,
)

# 대시보드가 읽는 리포트 파일 (reports/ 아래)
REPORT_FILES: dict[str, str] = {
    "metrics": "metrics.json",
    "feature_importance": "feature_importance.json",
    "drift": "drift_demo.json",
    "retraining": "retraining_log.json",
    "registry": "registry.json",
}

# 리포트가 없을 때 화면에 안내할 생성 명령
GENERATION_COMMANDS: dict[str, tuple[str, str]] = {
    "metrics": ("모델 성능 비교", "python src/train.py"),
    "feature_importance": ("피처 중요도", "python src/train.py"),
    "drift": ("데이터 드리프트", "python src/drift_detector.py"),
    "retraining": ("자동 재학습 로그", "python src/retrain_pipeline.py --fresh"),
    "registry": ("모델 레지스트리", "python src/retrain_pipeline.py --fresh"),
}

FULL_PIPELINE_COMMAND = (
    "python src/train.py && python src/drift_detector.py && python src/retrain_pipeline.py --fresh"
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "autoencoder": "PyTorch Autoencoder",
}

# 배치 키 (reports/drift_demo.json)
DRIFT_SAME_BATCH = "same_distribution_batch"
DRIFT_SHIFTED_BATCH = "shifted_batch_kddtest"

PSI_LEVEL_ORDER = ["stable", "moderate", "significant", "critical"]

METRIC_LABELS: dict[str, str] = {
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "fpr": "FPR",
    "tpr": "TPR",
    "precision": "Precision",
    "recall": "Recall",
}


# ---------------------------------------------------------------------------
# 경로 / 리포트 로딩
# ---------------------------------------------------------------------------
def get_reports_dir() -> Path:
    return Path(os.getenv("NETGUARD_REPORTS_DIR", str(ROOT_DIR / "reports")))


def get_models_dir() -> Path:
    return Path(os.getenv("NETGUARD_MODELS_DIR", str(ROOT_DIR / "models")))


def load_json(path: Path | str) -> dict[str, Any] | None:
    """JSON 파일을 읽는다. 없거나 깨져 있으면 ``None``."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def load_reports(reports_dir: Path | str | None = None) -> dict[str, dict[str, Any] | None]:
    """``reports/`` 의 5개 JSON 리포트를 모두 읽어 key 로 반환한다(없으면 None)."""
    directory = Path(reports_dir) if reports_dir is not None else get_reports_dir()
    return {key: load_json(directory / fname) for key, fname in REPORT_FILES.items()}


# ---------------------------------------------------------------------------
# ① 모델 성능 비교
# ---------------------------------------------------------------------------
def _f(value: Any) -> float:
    """None/NaN 안전 float 변환 (표시용)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def _clean_num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(out) else out


def build_model_comparison(metrics: dict[str, Any] | None) -> pd.DataFrame:
    """metrics.json -> 모델별 Val/Test 지표 비교 표."""
    if not metrics:
        return pd.DataFrame()
    models = metrics.get("models") or {}
    best_name = (metrics.get("best_model") or {}).get("name")
    rows: list[dict[str, Any]] = []
    for name, res in models.items():
        if not isinstance(res, dict) or res.get("available") is False:
            continue
        val = res.get("val") or {}
        test = res.get("test") or {}
        rows.append(
            {
                "model": name,
                "label": MODEL_DISPLAY_NAMES.get(name, name),
                "is_best": name == best_name,
                "kind": "Autoencoder (비지도)" if name == "autoencoder" else "지도학습",
                "threshold": _clean_num(res.get("threshold")),
                "val_f1": _clean_num(val.get("f1")),
                "test_f1": _clean_num(test.get("f1")),
                "val_roc_auc": _clean_num(val.get("roc_auc")),
                "test_roc_auc": _clean_num(test.get("roc_auc")),
                "val_pr_auc": _clean_num(val.get("pr_auc")),
                "test_pr_auc": _clean_num(test.get("pr_auc")),
                "val_fpr": _clean_num(val.get("fpr")),
                "test_fpr": _clean_num(test.get("fpr")),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["f1_drop"] = df["val_f1"] - df["test_f1"]
    return df.sort_values("val_f1", ascending=False, na_position="last").reset_index(drop=True)


def build_performance_long(df: pd.DataFrame) -> pd.DataFrame:
    """모델 비교 표 -> Val/Test 그룹 막대 차트용 long-form DataFrame."""
    if df.empty:
        return pd.DataFrame(columns=["model", "model_label", "metric_key", "metric", "split", "value"])
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        for key in ("f1", "roc_auc", "pr_auc", "fpr"):
            for split, prefix in (("Val", "val_"), ("Test", "test_")):
                rows.append(
                    {
                        "model": row["model"],
                        "model_label": row["label"],
                        "metric_key": key,
                        "metric": METRIC_LABELS[key],
                        "split": split,
                        "value": _clean_num(row.get(f"{prefix}{key}")),
                    }
                )
    return pd.DataFrame(rows)


def build_tradeoff_summary(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """지도학습(KDDTest+ 급락) vs Autoencoder(미지 공격 강세) 트레이드오프 요약."""
    out: dict[str, Any] = {
        "supervised_best_name": None,
        "supervised_best_label": None,
        "supervised_best_test_f1": None,
        "supervised_mean_val_f1": None,
        "supervised_mean_test_f1": None,
        "supervised_mean_f1_drop": None,
        "supervised_mean_test_fpr": None,
        "best_model_name": None,
        "best_model_label": None,
        "best_model_test_f1": None,
        "autoencoder_available": False,
        "autoencoder_val_f1": None,
        "autoencoder_test_f1": None,
        "autoencoder_val_fpr": None,
        "autoencoder_test_fpr": None,
        "autoencoder_gain_vs_supervised": None,
        "autoencoder_fpr_gap": None,
    }
    df = build_model_comparison(metrics)
    if df.empty:
        return out

    supervised = df[df["model"] != "autoencoder"].dropna(subset=["test_f1"])
    if not supervised.empty:
        best_row = supervised.loc[supervised["test_f1"].idxmax()]
        out["supervised_best_name"] = best_row["model"]
        out["supervised_best_label"] = best_row["label"]
        out["supervised_best_test_f1"] = _clean_num(best_row["test_f1"])
        out["supervised_mean_val_f1"] = _clean_num(supervised["val_f1"].mean())
        out["supervised_mean_test_f1"] = _clean_num(supervised["test_f1"].mean())
        out["supervised_mean_f1_drop"] = _clean_num(supervised["f1_drop"].mean())
        out["supervised_mean_test_fpr"] = _clean_num(supervised["test_fpr"].mean())

    best_name = (metrics.get("best_model") or {}).get("name")
    if best_name:
        out["best_model_name"] = best_name
        out["best_model_label"] = MODEL_DISPLAY_NAMES.get(best_name, best_name)
        best_rows = df[df["model"] == best_name]
        if not best_rows.empty:
            out["best_model_test_f1"] = _clean_num(best_rows.iloc[0]["test_f1"])

    ae = df[df["model"] == "autoencoder"]
    if not ae.empty:
        ae_row = ae.iloc[0]
        out["autoencoder_available"] = True
        out["autoencoder_val_f1"] = _clean_num(ae_row["val_f1"])
        out["autoencoder_test_f1"] = _clean_num(ae_row["test_f1"])
        out["autoencoder_val_fpr"] = _clean_num(ae_row["val_fpr"])
        out["autoencoder_test_fpr"] = _clean_num(ae_row["test_fpr"])
        if out["supervised_best_test_f1"] is not None and out["autoencoder_test_f1"] is not None:
            out["autoencoder_gain_vs_supervised"] = _clean_num(
                out["autoencoder_test_f1"] - out["supervised_best_test_f1"]
            )
        if out["supervised_mean_test_fpr"] is not None and out["autoencoder_test_fpr"] is not None:
            out["autoencoder_fpr_gap"] = _clean_num(
                out["autoencoder_test_fpr"] - out["supervised_mean_test_fpr"]
            )
    return out


def build_importance_table(feature_importance: dict[str, Any] | None) -> pd.DataFrame:
    """feature_importance.json -> 순위/피처/중요도 표 (top_features 우선)."""
    if not feature_importance:
        return pd.DataFrame()
    rows = feature_importance.get("top_features") or feature_importance.get("all_features") or []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in ("importance_mean", "importance_std"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


# ---------------------------------------------------------------------------
# ② 데이터 드리프트 감시
# ---------------------------------------------------------------------------
def drift_summary(drift_demo: dict[str, Any] | None, batch_key: str) -> dict[str, Any]:
    section = (drift_demo or {}).get(batch_key) or {}
    thresholds = section.get("thresholds") or {}
    return {
        "batch_key": batch_key,
        "overall_drift": bool(section.get("overall_drift", False)),
        "drifted_feature_count": int(section.get("drifted_feature_count") or 0),
        "n_features": int(section.get("n_features") or 0),
        "drift_ratio": _clean_num(section.get("drift_ratio")) or 0.0,
        "n_reference": int(section.get("n_reference") or 0),
        "n_current": int(section.get("n_current") or 0),
        "drifted_features": list(section.get("drifted_features") or []),
        "critical_features": list(section.get("critical_features") or []),
        "moderate_features": list(section.get("moderate_features") or []),
        "thresholds": thresholds,
        "rule": section.get("rule") or "",
    }


def build_drift_table(drift_demo: dict[str, Any] | None, batch_key: str) -> pd.DataFrame:
    """drift_demo.json 의 배치 섹션 -> 피처별 PSI/KS/카이제곱 표."""
    section = (drift_demo or {}).get(batch_key) or {}
    feats = section.get("features") or {}
    rows: list[dict[str, Any]] = []
    for feature, info in feats.items():
        if not isinstance(info, dict):
            continue
        rows.append(
            {
                "feature": feature,
                "type": info.get("type", "numeric"),
                "drifted": bool(info.get("drifted", False)),
                "psi": _f(info.get("psi")),
                "psi_level": info.get("psi_level") or "stable",
                "ks_statistic": _f(info.get("ks_statistic")),
                "ks_p_value": _f(info.get("ks_p_value")),
                "chi2_statistic": _f(info.get("chi2_statistic")),
                "chi2_p_value": _f(info.get("chi2_p_value")),
                "reference_mean": _f(info.get("reference_mean")),
                "current_mean": _f(info.get("current_mean")),
                "reference_top_category": info.get("reference_top_category"),
                "current_top_category": info.get("current_top_category"),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df.sort_values(["drifted", "psi"], ascending=[False, False]).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


# ---------------------------------------------------------------------------
# ③ 자동 재학습 & 모델 레지스트리
# ---------------------------------------------------------------------------
def build_registry_table(registry: dict[str, Any] | None) -> pd.DataFrame:
    """registry.json -> 버전 승격 이력 표."""
    if not registry:
        return pd.DataFrame()
    current = registry.get("production_version")
    rows: list[dict[str, Any]] = []
    for entry in registry.get("versions") or []:
        if not isinstance(entry, dict):
            continue
        val = entry.get("val_metrics") or {}
        holdout = entry.get("holdout_metrics_at_promotion") or {}
        rows.append(
            {
                "version": entry.get("version"),
                "is_current": entry.get("version") == current,
                "model_name": entry.get("model_name"),
                "threshold": _clean_num(entry.get("threshold")),
                "train_size": entry.get("train_size"),
                "val_size": entry.get("val_size"),
                "val_f1": _clean_num(val.get("f1")),
                "val_fpr": _clean_num(val.get("fpr")),
                "holdout_f1": _clean_num(holdout.get("f1")),
                "holdout_fpr": _clean_num(holdout.get("fpr")),
                "created_at": entry.get("created_at"),
                "promoted_at": entry.get("promoted_at"),
                "promotion_reason": entry.get("promotion_reason"),
            }
        )
    return pd.DataFrame(rows)


def build_latest_promotion(registry: dict[str, Any] | None) -> dict[str, Any] | None:
    """레지스트리에서 Champion vs Challenger 홀드아웃 비교가 있는 최신 승격을 찾는다."""
    if not registry:
        return None
    candidates = [
        entry
        for entry in (registry.get("versions") or [])
        if isinstance(entry, dict)
        and entry.get("holdout_metrics_at_promotion")
        and entry.get("previous_champion_metrics_on_holdout")
    ]
    if not candidates:
        return None
    entry = candidates[-1]
    return {
        "version": entry.get("version"),
        "previous_version": (
            (registry.get("versions") or [])[max(0, (registry.get("versions") or []).index(entry) - 1)].get("version")
            if registry.get("versions")
            else None
        ),
        "model_name": entry.get("model_name"),
        "promoted_at": entry.get("promoted_at"),
        "promotion_reason": entry.get("promotion_reason"),
        "threshold": _clean_num(entry.get("threshold")),
        "train_size": entry.get("train_size"),
        "val_metrics": entry.get("val_metrics") or {},
        "champion": entry.get("previous_champion_metrics_on_holdout") or {},
        "challenger": entry.get("holdout_metrics_at_promotion") or {},
        "drift_context": entry.get("drift_context") or {},
    }


def build_metric_diff_table(champion: dict[str, Any], challenger: dict[str, Any]) -> pd.DataFrame:
    """Champion vs Challenger 지표 비교 표 (delta = challenger - champion)."""
    rows: list[dict[str, Any]] = []
    for key in ("f1", "roc_auc", "pr_auc", "fpr", "precision", "recall", "tpr"):
        c_val = _clean_num(champion.get(key))
        ch_val = _clean_num(challenger.get(key))
        if c_val is None and ch_val is None:
            continue
        delta = None
        if c_val is not None and ch_val is not None:
            delta = round(ch_val - c_val, 4)
        rows.append(
            {
                "metric_key": key,
                "metric": METRIC_LABELS.get(key, key),
                "champion": c_val,
                "challenger": ch_val,
                "delta": delta,
            }
        )
    return pd.DataFrame(rows)


def build_retraining_steps_table(retraining_log: dict[str, Any] | None) -> pd.DataFrame:
    """retraining_log.json -> 배치별 드리프트·조치·승격 결과 표."""
    if not retraining_log:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for idx, step in enumerate(retraining_log.get("steps") or [], start=1):
        if not isinstance(step, dict):
            continue
        drift = step.get("drift") or {}
        champ = step.get("champion_metrics_on_holdout") or {}
        chall = step.get("challenger_metrics_on_holdout") or {}
        rows.append(
            {
                "step": idx,
                "batch_name": step.get("batch_name"),
                "description": step.get("description"),
                "n_rows": step.get("n_rows"),
                "positive_rate": _clean_num(step.get("positive_rate")),
                "overall_drift": bool(drift.get("overall_drift", False)),
                "drift_ratio": _clean_num(drift.get("drift_ratio")),
                "drifted_feature_count": drift.get("drifted_feature_count"),
                "champion_before": step.get("champion_version_before"),
                "action": step.get("action"),
                "promoted": bool(step.get("promoted", False)),
                "new_version": step.get("new_version"),
                "champion_after": step.get("champion_version_after"),
                "champion_holdout_f1": _clean_num(champ.get("f1")),
                "challenger_holdout_f1": _clean_num(chall.get("f1")),
                "reason": step.get("reason"),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# ④ 실시간 이상 탐지 테스트 (로컬 모델 / FastAPI)
# ---------------------------------------------------------------------------
def available_model_paths(models_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """대시보드가 선택할 수 있는 로컬 모델 파일 목록(존재하는 것만)."""
    directory = Path(models_dir) if models_dir is not None else get_models_dir()
    candidates = [
        ("production", directory / "production" / "model.joblib", "운영 승격 모델 (production)"),
        ("best", directory / "best_model.joblib", "검증 F1 최고 모델 (best_model)"),
        ("autoencoder", directory / "autoencoder.joblib", "PyTorch Autoencoder (비지도)"),
    ]
    found: list[dict[str, Any]] = []
    for key, path, label in candidates:
        if path.exists():
            found.append({"key": key, "path": path, "label": label})
    return found


def load_model_artifact(path: Path | str) -> dict[str, Any]:
    """joblib 아티팩트를 읽고 형식을 확인한다."""
    import joblib

    artifact = joblib.load(Path(path))
    if not isinstance(artifact, dict) or "model" not in artifact or "preprocessor" not in artifact:
        raise ValueError(f"모델 아티팩트 형식이 올바르지 않습니다: {path}")
    return artifact


def read_model_meta(artifact_path: Path | str) -> dict[str, Any] | None:
    """아티팩트 옆의 model_meta.json (운영 승격 메타)을 읽는다."""
    meta_path = Path(artifact_path).parent / "model_meta.json"
    return load_json(meta_path)


def build_record(
    base: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """프리셋 레코드에 사용자 조절값을 덮어써 41피처 레코드를 완성한다."""
    overrides = overrides or {}
    record: dict[str, Any] = {}
    for col in RAW_FEATURE_COLUMNS:
        value = overrides.get(col, base.get(col, 0))
        if col in RAW_CATEGORICAL_COLUMNS:
            record[col] = str(value)
            continue
        try:
            num = float(value)
        except (TypeError, ValueError):
            num = 0.0
        if np.isnan(num) or np.isinf(num):
            num = 0.0
        record[col] = int(num) if num.is_integer() else num
    return record


def predict_record(artifact: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """로컬 아티팩트(전처리기+모델+임계값)로 1건을 추론한다."""
    full_record = build_record(record)
    raw_df = pd.DataFrame([{col: full_record[col] for col in RAW_FEATURE_COLUMNS}])
    X = artifact["preprocessor"].transform(raw_df)
    model = artifact["model"]
    proba = float(np.asarray(model.predict_proba(X))[:, 1][0])
    threshold = float(artifact.get("threshold", 0.5))
    is_anomaly = bool(proba >= threshold)
    return {
        "anomaly_probability": proba,
        "threshold": threshold,
        "is_anomaly": is_anomaly,
        "prediction": int(is_anomaly),
        "model_name": artifact.get("model_name", "unknown"),
        "is_autoencoder": bool(artifact.get("is_autoencoder", False)),
    }


def get_category_options(artifact: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """범주형 피처(protocol_type/service/flag) 선택지. 아티팩트가 있으면 학습 당시 범주를 쓴다."""
    from dashboard.presets import FALLBACK_CATEGORY_OPTIONS

    options = {k: list(v) for k, v in FALLBACK_CATEGORY_OPTIONS.items()}
    if artifact:
        pre = artifact.get("preprocessor")
        cats = getattr(pre, "categories_", None) or {}
        for col in RAW_CATEGORICAL_COLUMNS:
            if cats.get(col):
                options[col] = sorted(str(c) for c in cats[col])
    return options


def check_api_health(api_url: str, timeout: float = 2.0) -> dict[str, Any]:
    """FastAPI ``GET /health`` 호출. 실패해도 예외 대신 ``ok=False`` 를 돌려준다."""
    import requests

    url = api_url.rstrip("/") + "/health"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict):
            payload["ok"] = bool(payload.get("model_loaded", payload.get("status") == "ok"))
            return payload
    except Exception as exc:  # network / JSON / timeout
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": False, "error": "unexpected response"}


def call_predict_api(
    api_url: str,
    record: dict[str, Any],
    timeout: float = 5.0,
) -> dict[str, Any]:
    """FastAPI ``POST /predict`` 호출 후 예측 결과를 반환한다(실패 시 예외)."""
    import requests

    url = api_url.rstrip("/") + "/predict"
    resp = requests.post(url, json=build_record(record), timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    payload["anomaly_probability"] = float(payload.get("anomaly_probability", 0.0))
    payload["threshold"] = float(payload.get("threshold", 0.5))
    payload["is_anomaly"] = bool(payload.get("is_anomaly", False))
    return payload
