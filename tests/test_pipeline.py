"""NetGuard MLOps 통합 테스트.

- 데이터 파이프라인 (NSL-KDD 로더/전처리)
- 정형 ML + PyTorch Autoencoder 학습·평가·피처 중요도
- 드리프트 감지 (PSI/KS/카이제곱)
- 드리프트 기반 자동 재학습·승격 파이프라인
- FastAPI 엔드포인트
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import app as app_module
from src import retrain_pipeline as rp
from src import train as train_module
from src.app import app
from src.data_pipeline import (
    ATTACK_CATEGORY_COLUMN,
    ATTACK_TYPE_COLUMN,
    DRIFT_ALL_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TrafficPreprocessor,
    get_drift_features,
    load_nsl_kdd,
    prepare_ml_data,
    split_train_val,
)
from src.deep_model import AutoencoderDetector
from src.drift_detector import (
    classify_psi,
    compute_categorical_psi,
    compute_psi,
    detect_drift,
)
from src.train import evaluate_predictions  # noqa: F401


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def train_sample() -> pd.DataFrame:
    return load_nsl_kdd("train", n_rows=4000, seed=42)


@pytest.fixture(scope="session")
def test_sample() -> pd.DataFrame:
    return load_nsl_kdd("test", n_rows=2000, seed=43)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("models")
    report_dir = tmp_path_factory.mktemp("reports")
    report = train_module.train_pipeline(
        n_rows=4000,
        seed=42,
        model_dir=model_dir,
        report_dir=report_dir,
        include_deep=True,
        ae_epochs=3,
        compute_importance=True,
        importance_max_rows=400,
        verbose=False,
    )
    return {"report": report, "model_dir": model_dir, "report_dir": report_dir}


@pytest.fixture()
def client(trained, monkeypatch):
    monkeypatch.setenv("NETGUARD_MODEL_PATH", str(trained["model_dir"] / "best_model.joblib"))
    monkeypatch.setenv("NETGUARD_METRICS_PATH", str(trained["report_dir"] / "metrics.json"))
    app_module.clear_cache()
    with TestClient(app) as test_client:
        yield test_client
    app_module.clear_cache()


def _record_from_row(row: pd.Series) -> dict:
    return {col: (str(row[col]) if col in ("protocol_type", "service", "flag") else float(row[col])) for col in RAW_FEATURE_COLUMNS}


# ---------------------------------------------------------------------------
# 1) 데이터 파이프라인
# ---------------------------------------------------------------------------
def test_nsl_kdd_loader_schema_and_labels(train_sample):
    df = train_sample
    assert len(df) == 4000
    for col in [*RAW_FEATURE_COLUMNS, TARGET_COLUMN, ATTACK_TYPE_COLUMN, ATTACK_CATEGORY_COLUMN]:
        assert col in df.columns
    assert set(df[TARGET_COLUMN].unique()) == {0, 1}
    assert 0.35 < df[TARGET_COLUMN].mean() < 0.60
    categories = set(df[ATTACK_CATEGORY_COLUMN].astype(str).unique())
    assert "Normal" in categories
    assert categories <= {"Normal", "DoS", "Probe", "R2L", "U2R"}


def test_loader_reproducible_and_seed_dependent():
    a = load_nsl_kdd("train", n_rows=400, seed=7)
    b = load_nsl_kdd("train", n_rows=400, seed=7)
    c = load_nsl_kdd("train", n_rows=400, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_preprocessor_handles_unknown_category(train_sample):
    train_df, val_df = split_train_val(train_sample, val_ratio=0.25, seed=1)
    X_train, y_train, pre = prepare_ml_data(train_df)
    X_val, y_val, _ = prepare_ml_data(val_df, pre)

    assert X_train.shape[1] == pre.n_features == len(pre.feature_names_)
    assert list(X_val.columns) == list(X_train.columns)
    assert len(y_train) == len(train_df)
    assert np.isfinite(X_val.to_numpy()).all()

    unseen = val_df.iloc[[0]].copy()
    unseen["service"] = "totally_new_service_xyz"
    X_unseen = pre.transform(unseen)
    assert X_unseen.shape[1] == X_train.shape[1]
    service_cols = [c for c in X_train.columns if c.startswith("service=")]
    assert X_unseen[service_cols].to_numpy().sum() == 0.0


def test_get_drift_features_columns(train_sample):
    feats = get_drift_features(train_sample)
    assert list(feats.columns) == DRIFT_ALL_COLUMNS
    assert feats["service"].dtype == object or str(feats["service"].dtype) == "str"
    assert np.issubdtype(feats["src_bytes"].dtype, np.floating)


# ---------------------------------------------------------------------------
# 2) 드리프트 감지
# ---------------------------------------------------------------------------
def test_compute_psi_identical_and_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    same = rng.normal(0, 1, 5000)
    shifted = rng.normal(1.5, 1, 5000)
    assert compute_psi(ref, ref) == pytest.approx(0.0, abs=1e-12)
    psi_same = compute_psi(ref, same)
    psi_shift = compute_psi(ref, shifted)
    assert psi_same < 0.1
    assert psi_shift > 0.2
    assert classify_psi(psi_same) == "stable"
    assert classify_psi(psi_shift) == "significant"


def test_categorical_psi_detects_new_category():
    ref = pd.Series(["http"] * 800 + ["dns"] * 200)
    same = pd.Series(["http"] * 790 + ["dns"] * 210)
    shifted = pd.Series(["http"] * 300 + ["dns"] * 100 + ["ssh"] * 600)
    psi_same, _ = compute_categorical_psi(ref, same)
    psi_shift, cats = compute_categorical_psi(ref, shifted)
    assert psi_same < 0.05
    assert psi_shift > 0.2
    # 기준 분포에 없던 신규 범주(ssh)는 __OTHER__ 버킷으로 합산된다
    assert cats == ["__OTHER__", "dns", "http"]


def test_detect_drift_stable_vs_shifted(train_sample, test_sample):
    ref_df, same_df = train_sample.iloc[:2000], train_sample.iloc[2000:]
    stable_report = detect_drift(get_drift_features(ref_df), get_drift_features(same_df))
    assert stable_report["overall_drift"] is False
    assert stable_report["n_features"] == 41

    shifted_report = detect_drift(
        get_drift_features(ref_df), get_drift_features(test_sample)
    )
    assert shifted_report["overall_drift"] is True
    assert shifted_report["drifted_feature_count"] >= 4
    assert "service" in shifted_report["drifted_features"]
    assert shifted_report["features"]["service"]["type"] == "categorical"
    assert shifted_report["features"]["src_bytes"]["type"] == "numeric"
    assert shifted_report["features"]["src_bytes"]["ks_p_value"] is not None


def test_detect_drift_missing_columns_raises(train_sample):
    with pytest.raises(ValueError, match="누락"):
        detect_drift(train_sample.drop(columns=["src_bytes"]), train_sample)


# ---------------------------------------------------------------------------
# 3) 학습 · 평가 · Autoencoder · 피처 설명
# ---------------------------------------------------------------------------
def test_evaluate_predictions_metrics():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.3, 0.9, 0.7, 0.2])
    m = evaluate_predictions(y_true, y_score, threshold=0.5)
    assert set(["f1", "roc_auc", "pr_auc", "fpr", "precision", "recall"]) <= set(m)
    assert 0.0 <= m["f1"] <= 1.0 and 0.0 <= m["fpr"] <= 1.0
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 1 and m["tn"] == 3
    assert m["fpr"] == pytest.approx(1 / 4)


def test_train_pipeline_report_and_artifacts(trained):
    report = trained["report"]
    model_dir, report_dir = trained["model_dir"], trained["report_dir"]

    assert "models" in report and "best_model" in report
    assert report["dataset"]["n_features_raw"] == 41
    assert {"logistic_regression", "random_forest", "hist_gradient_boosting", "autoencoder"} <= set(report["models"])
    assert "lightgbm" in report["models"] or "lightgbm" in report["skipped_models"]
    assert "xgboost" in report["models"] or "xgboost" in report["skipped_models"]

    for name, res in report["models"].items():
        for split in ("val", "test"):
            m = res[split]
            for key in ("f1", "roc_auc", "pr_auc", "fpr"):
                assert 0.0 <= m[key] <= 1.0, (name, split, key, m[key])

    best_name = report["best_model"]["name"]
    best_val_f1 = max(r["val"]["f1"] for r in report["models"].values())
    assert report["models"][best_name]["val"]["f1"] == best_val_f1
    assert report["models"][best_name]["val"]["f1"] > 0.8

    assert (model_dir / "best_model.joblib").exists()
    assert (model_dir / "autoencoder.joblib").exists()
    assert (report_dir / "metrics.json").exists()

    artifact = joblib.load(model_dir / "best_model.joblib")
    for key in ("model", "model_name", "threshold", "preprocessor", "processed_feature_columns"):
        assert key in artifact
    assert artifact["model_name"] == best_name
    assert len(artifact["raw_feature_columns"]) == 41

    fi_path = report_dir / "feature_importance.json"
    assert fi_path.exists()
    fi = json.loads(fi_path.read_text(encoding="utf-8"))
    assert len(fi["all_features"]) == 41
    assert len(fi["top_features"]) == 10
    assert fi["all_features"][0]["importance_mean"] >= fi["all_features"][-1]["importance_mean"]


def test_autoencoder_trained_normal_only_scores_higher(train_sample, trained):
    artifact = joblib.load(trained["model_dir"] / "autoencoder.joblib")
    detector: AutoencoderDetector = artifact["model"]
    assert isinstance(detector, AutoencoderDetector)
    assert detector.input_dim_ == artifact["n_features_processed"]
    assert detector.threshold_ is not None and detector.threshold_ > 0

    pre: TrafficPreprocessor = artifact["preprocessor"]
    normal_df = train_sample[train_sample[TARGET_COLUMN] == 0].iloc[:400]
    attack_df = train_sample[train_sample[TARGET_COLUMN] == 1].iloc[:400]
    normal_scores = detector.score_samples(pre.transform(normal_df))
    attack_scores = detector.score_samples(pre.transform(attack_df))
    assert attack_scores.mean() > normal_scores.mean()

    proba = detector.predict_proba(pre.transform(attack_df.iloc[:20]))
    assert proba.shape == (20, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    pred = detector.predict(pre.transform(attack_df.iloc[:20]))
    assert set(np.unique(pred)) <= {0, 1}


# ---------------------------------------------------------------------------
# 4) 드리프트 기반 자동 재학습 · 승격
# ---------------------------------------------------------------------------
def test_should_promote_gate():
    champion = {"f1": 0.80, "fpr": 0.02}
    better = {"f1": 0.85, "fpr": 0.02}
    tiny_gain = {"f1": 0.805, "fpr": 0.02}
    high_fpr = {"f1": 0.90, "fpr": 0.05}

    ok, _ = rp.should_promote(better, champion, min_f1_delta=0.01, max_fpr_increase=0.01)
    assert ok is True
    ok, reason = rp.should_promote(tiny_gain, champion, min_f1_delta=0.01, max_fpr_increase=0.01)
    assert ok is False and "F1" in reason
    ok, reason = rp.should_promote(high_fpr, champion, min_f1_delta=0.01, max_fpr_increase=0.01)
    assert ok is False and "FPR" in reason


def test_retraining_end_to_end(tmp_path):
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    log = rp.run_retraining_demo(
        n_rows=2500,
        seed=42,
        batches=2,
        model_name="hist_gradient_boosting",
        min_f1_delta=0.01,
        max_fpr_increase=0.01,
        models_dir=models_dir,
        reports_dir=reports_dir,
        verbose=False,
    )

    assert (models_dir / "production" / "model.joblib").exists()
    assert (models_dir / "production" / "model_meta.json").exists()
    assert (reports_dir / "retraining_log.json").exists()
    assert (reports_dir / "registry.json").exists()

    steps = log["steps"]
    assert len(steps) == 2
    assert steps[0]["batch_name"] == "batch_0_in_distribution"
    assert steps[0]["drift"]["overall_drift"] is False
    assert steps[0]["action"] == "no_action"

    registry = json.loads((reports_dir / "registry.json").read_text(encoding="utf-8"))
    assert registry["production_version"] == log["final_production_version"]
    assert len(registry["versions"]) >= 1

    # 변화 배치에서 드리프트가 감지되면 승격 규칙을 정확히 따랐는지 검증
    shifted = steps[1]
    if shifted["drift"]["overall_drift"]:
        champ = shifted["champion_metrics_on_holdout"]
        chall = shifted["challenger_metrics_on_holdout"]
        expected, _ = rp.should_promote(chall, champ, 0.01, 0.01)
        assert shifted["promoted"] is expected
        if expected:
            assert shifted["action"] == "promoted"
            assert registry["production_version"] == shifted["new_version"]
        else:
            assert shifted["action"] == "retrain_rejected"
    else:
        assert shifted["action"] == "no_action"

    assert rp.load_production(models_dir) is not None


# ---------------------------------------------------------------------------
# 5) FastAPI
# ---------------------------------------------------------------------------
def test_health_and_model_info(client, trained):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == trained["report"]["best_model"]["name"]

    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    info = info_resp.json()
    assert info["model_name"] == trained["report"]["best_model"]["name"]
    assert info["n_features_raw"] == 41
    assert len(info["raw_feature_columns"]) == 41
    assert "val_metrics" in info and "test_metrics" in info
    assert info["available_models"]


def test_predict_normal_vs_anomaly(client, train_sample):
    normal_row = train_sample[train_sample[TARGET_COLUMN] == 0].iloc[0]
    attack_row = train_sample[train_sample[TARGET_COLUMN] == 1].iloc[0]

    resp_normal = client.post("/predict", json=_record_from_row(normal_row))
    resp_attack = client.post("/predict", json=_record_from_row(attack_row))
    assert resp_normal.status_code == 200
    assert resp_attack.status_code == 200

    normal = resp_normal.json()
    attack = resp_attack.json()
    for key in ("prediction", "is_anomaly", "anomaly_probability", "threshold", "model_name"):
        assert key in normal
    assert attack["anomaly_probability"] >= normal["anomaly_probability"]
    assert attack["prediction"] == int(attack["is_anomaly"])
    assert normal["is_anomaly"] == (normal["anomaly_probability"] >= normal["threshold"])


def test_predict_validation_and_missing_model(client, train_sample, monkeypatch):
    bad = _record_from_row(train_sample.iloc[0])
    bad["serror_rate"] = 2.5  # 허용 범위(0~1) 위반 -> 422
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422

    missing = {k: v for k, v in _record_from_row(train_sample.iloc[0]).items() if k != "src_bytes"}
    assert client.post("/predict", json=missing).status_code == 422

    monkeypatch.setenv("NETGUARD_MODEL_PATH", "/nonexistent/model.joblib")
    app_module.clear_cache()
    assert client.post("/predict", json=_record_from_row(train_sample.iloc[0])).status_code == 503
    assert client.get("/health").json()["status"] == "degraded"
    assert client.get("/model-info").status_code == 503
    app_module.clear_cache()
