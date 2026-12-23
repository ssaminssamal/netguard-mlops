"""NetGuard MLOps 대시보드 테스트 (Streamlit 없이도 실행되는 헤드리스 검증).

- dashboard/core.py: 리포트 로더·집계·예측 함수 단위 테스트 (리포트 누락/손상 포함)
- dashboard/app.py: Streamlit AppTest 로 4개 탭 렌더링·프리셋 전환·모델 로드 검증
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from dashboard import core
from dashboard.presets import PRESET_ORDER, PRESETS
from src.data_pipeline import RAW_FEATURE_COLUMNS, TrafficPreprocessor

APP_PATH = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


# ---------------------------------------------------------------------------
# 합성 리포트 (실제 reports/*.json 스키마와 동일한 최소 구조)
# ---------------------------------------------------------------------------
def _metrics_dict() -> dict:
    hgb_val = {"f1": 0.999, "roc_auc": 1.0, "pr_auc": 1.0, "fpr": 0.0004}
    hgb_test = {"f1": 0.776, "roc_auc": 0.961, "pr_auc": 0.966, "fpr": 0.0279}
    ae_val = {"f1": 0.948, "roc_auc": 0.983, "pr_auc": 0.966, "fpr": 0.065}
    ae_test = {"f1": 0.9074, "roc_auc": 0.963, "pr_auc": 0.963, "fpr": 0.0998}
    return {
        "generated_at": "2026-12-23T15:30:39+09:00",
        "dataset": {"name": "NSL-KDD", "n_train": 100778, "n_val": 25195, "n_test": 22544},
        "models": {
            "hist_gradient_boosting": {
                "available": True, "threshold": 0.605, "val": hgb_val, "test": hgb_test,
            },
            "random_forest": {
                "available": True, "threshold": 0.47,
                "val": {"f1": 0.998, "roc_auc": 1.0, "pr_auc": 1.0, "fpr": 0.001},
                "test": {"f1": 0.762, "roc_auc": 0.965, "pr_auc": 0.97, "fpr": 0.028},
            },
            "autoencoder": {
                "available": True, "threshold": 0.5, "val": ae_val, "test": ae_test,
            },
        },
        "best_model": {"name": "hist_gradient_boosting"},
    }


def _feature_importance_dict() -> dict:
    return {
        "model_name": "hist_gradient_boosting",
        "method": "permutation_importance_raw_features",
        "metric": "f1_drop",
        "n_rows": 2000,
        "n_repeats": 2,
        "top_features": [
            {"feature": "src_bytes", "importance_mean": 0.0844, "importance_std": 0.0035},
            {"feature": "service", "importance_mean": 0.0107, "importance_std": 0.0006},
        ],
        "all_features": [
            {"feature": "src_bytes", "importance_mean": 0.0844, "importance_std": 0.0035},
            {"feature": "service", "importance_mean": 0.0107, "importance_std": 0.0006},
        ],
    }


def _drift_section(overall: bool) -> dict:
    return {
        "overall_drift": overall,
        "drifted_feature_count": 1 if overall else 0,
        "n_features": 2,
        "drift_ratio": 0.5 if overall else 0.0,
        "n_reference": 1000,
        "n_current": 500,
        "drifted_features": ["flag"] if overall else [],
        "critical_features": ["flag"] if overall else [],
        "moderate_features": [],
        "thresholds": {"psi_moderate": 0.1, "psi_significant": 0.2, "psi_critical": 0.25},
        "rule": "test rule",
        "features": {
            "src_bytes": {
                "type": "numeric", "psi": 0.31 if overall else 0.01, "psi_level": "critical" if overall else "stable",
                "ks_statistic": 0.2 if overall else 0.01, "ks_p_value": 1e-5 if overall else 0.9,
                "chi2_statistic": None, "chi2_p_value": None, "drifted": overall,
                "reference_mean": 300.0, "current_mean": 220.0,
            },
            "flag": {
                "type": "categorical", "psi": 0.05, "psi_level": "stable",
                "ks_statistic": None, "ks_p_value": None,
                "chi2_statistic": 10.0, "chi2_p_value": 0.001, "drifted": True,
                "reference_top_category": "SF", "current_top_category": "S0",
            },
        },
    }


def _drift_dict() -> dict:
    return {
        "generated_at": "2026-12-23T15:34:02+09:00",
        "dataset": "NSL-KDD",
        "seed": 42,
        "same_distribution_batch": _drift_section(False),
        "shifted_batch_kddtest": _drift_section(True),
    }


def _holdout(f1: float, fpr: float) -> dict:
    return {"f1": f1, "roc_auc": 0.96, "pr_auc": 0.97, "fpr": fpr, "tpr": 0.69, "precision": 0.97, "recall": 0.69, "threshold": 0.2}


def _retraining_dict() -> dict:
    return {
        "generated_at": "2026-12-23T15:34:15+09:00",
        "config": {"min_f1_delta": 0.01, "max_fpr_increase": 0.01, "drift_feature_ratio_threshold": 0.2},
        "initial_production_version": "v1",
        "final_production_version": "v2",
        "steps": [
            {
                "batch_name": "batch_0_in_distribution", "description": "동일 분포", "n_rows": 3000,
                "positive_rate": 0.44, "champion_version_before": "v1",
                "drift": {"overall_drift": False, "drifted_feature_count": 0, "n_features": 41, "drift_ratio": 0.0},
                "action": "no_action", "reason": "no significant drift", "promoted": False,
            },
            {
                "batch_name": "batch_1_shifted_kddtest", "description": "KDDTest+ 구간 1/2", "n_rows": 11272,
                "positive_rate": 0.57, "champion_version_before": "v1",
                "drift": {"overall_drift": True, "drifted_feature_count": 15, "n_features": 41, "drift_ratio": 0.3659},
                "champion_metrics_on_holdout": _holdout(0.8107, 0.0234),
                "challenger_metrics_on_holdout": _holdout(0.9827, 0.0103),
                "promoted": True, "action": "promoted", "new_version": "v2",
                "champion_version_after": "v2",
                "reason": "challenger improved F1 by +0.1720",
            },
        ],
    }


def _registry_dict() -> dict:
    return {
        "updated_at": "2026-12-23T15:34:15+09:00",
        "production_version": "v2",
        "versions": [
            {
                "version": "v1", "created_at": "2026-12-23T15:34:11+09:00",
                "promoted_at": "2026-12-23T15:34:11+09:00",
                "promotion_reason": "initial production model",
                "model_name": "hist_gradient_boosting", "threshold": 0.18,
                "train_size": 85661, "val_size": 21416,
                "val_metrics": {"f1": 0.999, "roc_auc": 1.0, "pr_auc": 1.0, "fpr": 0.0008},
                "holdout_metrics_at_promotion": None,
                "previous_champion_metrics_on_holdout": None,
                "drift_context": None,
            },
            {
                "version": "v2", "created_at": "2026-12-23T15:34:15+09:00",
                "promoted_at": "2026-12-23T15:34:15+09:00",
                "promotion_reason": "challenger improved F1 by +0.1720 (>= 0.01)",
                "model_name": "hist_gradient_boosting", "threshold": 0.67,
                "train_size": 91860, "val_size": 1692,
                "val_metrics": {"f1": 0.9801, "roc_auc": 0.9983, "pr_auc": 0.9988, "fpr": 0.011},
                "holdout_metrics_at_promotion": _holdout(0.9827, 0.0103),
                "previous_champion_metrics_on_holdout": _holdout(0.8107, 0.0234),
                "drift_context": {
                    "batch_name": "batch_1_shifted_kddtest", "overall_drift": True,
                    "drift_ratio": 0.3659, "drifted_features": ["flag", "service"],
                },
            },
        ],
    }


def _write_reports(reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "metrics.json": _metrics_dict(),
        "feature_importance.json": _feature_importance_dict(),
        "drift_demo.json": _drift_dict(),
        "retraining_log.json": _retraining_dict(),
        "registry.json": _registry_dict(),
    }
    for filename, payload in payloads.items():
        (reports_dir / filename).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _build_tiny_artifact(models_dir: Path) -> Path:
    """프리셋 레코드로 아주 작은 LogisticRegression 아티팩트를 학습해 저장한다."""
    normal = PRESETS["normal_http"]["record"]
    attack = PRESETS["dos_neptune"]["record"]
    rows, labels = [], []
    for i in range(40):
        rows.append(core.build_record(normal, {"src_bytes": 200 + i, "serror_rate": 0.0}))
        labels.append(0)
        rows.append(core.build_record(attack, {"serror_rate": 1.0, "count": 100 + i}))
        labels.append(1)
    raw_df = pd.DataFrame(rows, columns=RAW_FEATURE_COLUMNS)
    pre = TrafficPreprocessor().fit(raw_df)
    X = pre.transform(raw_df)
    model = LogisticRegression(max_iter=1000).fit(X, labels)

    prod_dir = models_dir / "production"
    prod_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "model_name": "logistic_regression",
        "threshold": 0.5,
        "preprocessor": pre,
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "trained_at": "2026-12-23T15:30:39+09:00",
        "val_metrics": {"f1": 0.99, "roc_auc": 1.0, "pr_auc": 1.0, "fpr": 0.01},
        "test_metrics": {"f1": 0.9, "roc_auc": 0.95, "pr_auc": 0.95, "fpr": 0.05},
        "is_autoencoder": False,
    }
    path = prod_dir / "model.joblib"
    joblib.dump(artifact, path)
    (prod_dir / "model_meta.json").write_text(
        json.dumps({"version": "v2", "model_name": "logistic_regression"}), encoding="utf-8"
    )
    return path


# ---------------------------------------------------------------------------
# 1) core.py — 리포트 로더 / 집계
# ---------------------------------------------------------------------------
def test_load_reports_missing_and_corrupt(tmp_path):
    reports = core.load_reports(tmp_path)
    assert set(reports) == set(core.REPORT_FILES)
    assert all(v is None for v in reports.values())

    (tmp_path / "metrics.json").write_text("{not valid json", encoding="utf-8")
    (tmp_path / "registry.json").write_text("[1, 2, 3]", encoding="utf-8")  # dict 아님
    reports = core.load_reports(tmp_path)
    assert reports["metrics"] is None
    assert reports["registry"] is None


def test_build_model_comparison_and_tradeoff():
    metrics = _metrics_dict()
    df = core.build_model_comparison(metrics)
    assert list(df["model"]) == ["hist_gradient_boosting", "random_forest", "autoencoder"]
    assert df.loc[df["model"] == "hist_gradient_boosting", "is_best"].item() is True
    assert df.loc[df["model"] == "autoencoder", "kind"].item() == "Autoencoder (비지도)"

    long_df = core.build_performance_long(df)
    assert set(long_df["metric"]) == {"F1", "ROC-AUC", "PR-AUC", "FPR"}
    assert set(long_df["split"]) == {"Val", "Test"}
    assert len(long_df) == len(df) * 4 * 2

    tradeoff = core.build_tradeoff_summary(metrics)
    assert tradeoff["autoencoder_available"] is True
    assert tradeoff["supervised_best_name"] == "hist_gradient_boosting"
    assert tradeoff["autoencoder_test_f1"] == pytest.approx(0.9074)
    assert tradeoff["autoencoder_gain_vs_supervised"] == pytest.approx(0.9074 - 0.776)


def test_build_importance_table():
    imp = core.build_importance_table(_feature_importance_dict())
    assert list(imp["rank"]) == [1, 2]
    assert imp.iloc[0]["feature"] == "src_bytes"
    assert core.build_importance_table(None).empty


def test_drift_summary_and_table():
    drift = _drift_dict()
    shifted = core.drift_summary(drift, core.DRIFT_SHIFTED_BATCH)
    assert shifted["overall_drift"] is True
    assert shifted["drifted_feature_count"] == 1
    stable = core.drift_summary(drift, core.DRIFT_SAME_BATCH)
    assert stable["overall_drift"] is False

    table = core.build_drift_table(drift, core.DRIFT_SHIFTED_BATCH)
    assert len(table) == 2
    assert table.iloc[0]["feature"] == "src_bytes"  # 드리프트 + PSI 높은 순
    assert bool(table.iloc[0]["drifted"]) is True


def test_registry_and_retraining_tables():
    registry = _registry_dict()
    reg_df = core.build_registry_table(registry)
    assert list(reg_df["version"]) == ["v1", "v2"]
    assert bool(reg_df.loc[reg_df["version"] == "v2", "is_current"].item()) is True

    promo = core.build_latest_promotion(registry)
    assert promo is not None
    assert promo["version"] == "v2" and promo["previous_version"] == "v1"
    diff = core.build_metric_diff_table(promo["champion"], promo["challenger"])
    f1_row = diff[diff["metric"] == "F1"].iloc[0]
    assert f1_row["delta"] == pytest.approx(0.172)

    steps = core.build_retraining_steps_table(_retraining_dict())
    assert len(steps) == 2
    assert steps.iloc[0]["action"] == "no_action"
    assert bool(steps.iloc[1]["promoted"]) is True
    assert steps.iloc[1]["challenger_holdout_f1"] == pytest.approx(0.9827)


# ---------------------------------------------------------------------------
# 2) core.py — 레코드 생성 / 로컬 추론 / FastAPI 래퍼
# ---------------------------------------------------------------------------
def test_build_record_completes_and_casts_features():
    record = core.build_record(
        PRESETS["normal_http"]["record"], {"src_bytes": "1024", "serror_rate": 0.5, "flag": "S0"}
    )
    assert list(record) == RAW_FEATURE_COLUMNS
    assert record["src_bytes"] == 1024
    assert record["serror_rate"] == 0.5
    assert record["flag"] == "S0"
    assert isinstance(record["service"], str)

    partial = core.build_record({}, None)
    assert len(partial) == len(RAW_FEATURE_COLUMNS)
    assert partial["src_bytes"] == 0


def test_predict_record_normal_vs_attack(tmp_path):
    path = _build_tiny_artifact(tmp_path / "models")
    artifact = core.load_model_artifact(path)
    normal = core.predict_record(artifact, PRESETS["normal_http"]["record"])
    attack = core.predict_record(artifact, PRESETS["dos_neptune"]["record"])
    assert 0.0 <= normal["anomaly_probability"] <= 1.0
    assert attack["anomaly_probability"] > normal["anomaly_probability"]
    assert normal["is_anomaly"] is False
    assert attack["is_anomaly"] is True
    assert attack["threshold"] == pytest.approx(0.5)
    assert attack["prediction"] == int(attack["is_anomaly"])

    meta = core.read_model_meta(path)
    assert meta["version"] == "v2"
    assert core.available_model_paths(tmp_path / "models")[0]["key"] == "production"


def test_api_helpers_handle_failure_and_success(monkeypatch):
    import requests

    def _fail(*args, **kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "get", _fail)
    monkeypatch.setattr(requests, "post", _fail)
    health = core.check_api_health("http://localhost:8000")
    assert health["ok"] is False and "ConnectionError" in health["error"]
    with pytest.raises(requests.ConnectionError):
        core.call_predict_api("http://localhost:8000", PRESETS["normal_http"]["record"])

    class _Resp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp({"status": "ok", "model_loaded": True, "model_name": "hgb"}))
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _Resp({"prediction": 1, "is_anomaly": True, "anomaly_probability": 0.93, "threshold": 0.6}),
    )
    assert core.check_api_health("http://localhost:8000", timeout=1.0)["ok"] is True
    result = core.call_predict_api("http://localhost:8000/", PRESETS["dos_neptune"]["record"])
    assert result["anomaly_probability"] == 0.93 and result["is_anomaly"] is True


# ---------------------------------------------------------------------------
# 3) Streamlit AppTest — 헤드리스 렌더링 / 탭 / 프리셋 전환
# ---------------------------------------------------------------------------
def _apptest():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(APP_PATH, default_timeout=120)


def test_dashboard_renders_without_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("NETGUARD_REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("NETGUARD_MODELS_DIR", str(tmp_path / "models"))
    at = _apptest().run()
    assert not list(at.exception)
    assert len(at.tabs) == 4
    warnings = "\n".join(w.value for w in at.warning)
    codes = "\n".join(c.value for c in at.code)
    assert "metrics.json" in warnings
    assert "python src/train.py" in codes
    assert "python src/drift_detector.py" in codes
    assert "python src/retrain_pipeline.py --fresh" in codes
    # 모델 아티팩트가 없으면 시뮬레이터는 학습 명령을 안내한다
    assert any("python src/train.py" in e.value for e in at.error)


def test_dashboard_renders_full_reports_and_simulator(tmp_path, monkeypatch):
    reports_dir = tmp_path / "reports"
    models_dir = tmp_path / "models"
    _write_reports(reports_dir)
    _build_tiny_artifact(models_dir)
    monkeypatch.setenv("NETGUARD_REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("NETGUARD_MODELS_DIR", str(models_dir))

    at = _apptest().run()
    assert not list(at.exception)
    assert [t.label for t in at.tabs] == [
        "📊 모델 성능 비교",
        "📡 데이터 드리프트 감시",
        "🔄 자동 재학습 & 레지스트리",
        "🧪 실시간 이상 탐지 테스트",
    ]
    # 탭 ①: 지도학습 vs Autoencoder 카드 / 피처 중요도
    metric_labels = [m.label for m in at.metric]
    assert "Autoencoder Test F1" in metric_labels
    assert "지도학습 최고 Test F1" in metric_labels
    # 탭 ②: 드리프트 배지(14/41 같은 지표) 및 배치 전환
    assert any("드리프트 피처" == m.label for m in at.metric)
    # 탭 ③: Champion vs Challenger (현재 운영 버전 v2 + 승격 사유)
    assert any(m.label == "현재 운영 버전 (production)" and m.value == "v2" for m in at.metric)
    assert any("승격 사유" in s.value for s in at.success)
    # 탭 ④: 프리셋 전환 → 정상 판정 → DoS 공격 판정
    assert any("정상" in s.value for s in at.success)
    assert at.selectbox(key="sim_preset").value == "normal_http"
    for preset_key in PRESET_ORDER:
        at.selectbox(key="sim_preset").select(preset_key).run()
        assert not list(at.exception), preset_key
        if preset_key == "normal_http":
            assert any("정상" in s.value for s in at.success)
        if preset_key == "dos_neptune":
            # 공격 프리셋에서는 st.error 배너로 이상 판정이 표시된다
            assert any("이상(공격) 의심" in e.value for e in at.error)

    # 드리프트 배치 라디오 전환도 예외 없이 렌더링
    at.radio(key="drift_batch_select").set_value("동일 분포 배치 (기준선)").run()
    assert not list(at.exception)

    # 모델 선택을 바꿔도 예외가 없다
    model_select = at.selectbox(key="sim_model_path")
    assert model_select.options
    model_select.select_index(0).run()
    assert not list(at.exception)

    # FastAPI 모드로 전환하면 연결 실패를 안내하되 렌더링은 계속된다
    at.radio(key="sim_source").set_value("FastAPI 호출 (HTTP)").run()
    assert not list(at.exception)
    assert any("FastAPI" in w.value for w in at.warning)
