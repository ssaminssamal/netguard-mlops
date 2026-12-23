"""NetGuard MLOps 데이터 드리프트 감지기 (혼합형: 수치형 + 범주형).

기준(reference) 분포 대비 신규 배치(current)의 피처별 드리프트를 계산한다.

- 수치형 피처 (38개): PSI (Population Stability Index) + KS-Test (2-sample)
- 범주형 피처 (protocol_type, service, flag): 범주형 PSI + 카이제곱 동질성 검정

판정 규칙
---------
[수치형 피처]
- PSI < 0.10            : stable
- 0.10 <= PSI < 0.20    : moderate
- PSI >= 0.20           : significant
- drifted = PSI >= 0.20 OR (KS p < 0.05 AND KS statistic >= 0.10) OR (KS p < 0.05 AND PSI >= 0.10)
  * 대용량 데이터에서 KS 유의성만으로 미세한 차이를 과탐하지 않도록 실효 크기(PSI 또는 KS statistic)와
    함께 판단한다.

[범주형 피처]
- 동일한 PSI 척도(범주 비율) + 카이제곱 p-value
- drifted = PSI >= 0.20 OR (chi2 p < 0.05 AND PSI >= 0.10)

[전체 배치]
- overall_drift = 드리프트 피처 비율 >= 10%  OR  임계(0.25) 이상의 강한 PSI 피처 존재
  * 오탐 비용이 큰 보안 도메인 특성을 반영해 다소 민감하게(10%) 재학습 트리거를 설정.

데모 실행
---------
    python src/drift_detector.py                # KDDTrain+ 동일 분포 vs 공식 KDDTest+ 실제 변화
    python src/drift_detector.py --reference-csv ref.csv --current-csv cur.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_pipeline import (  # noqa: E402
    DRIFT_ALL_COLUMNS,
    DRIFT_CATEGORICAL_COLUMNS,
    DRIFT_FEATURE_COLUMNS,
    load_nsl_kdd,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT_DIR / "reports"
KST = timezone(timedelta(hours=9))

PSI_MODERATE_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.20
PSI_CRITICAL_THRESHOLD = 0.25
KS_ALPHA = 0.05
KS_STATISTIC_MIN = 0.10
CHI2_ALPHA = 0.05
DRIFT_FEATURE_RATIO_THRESHOLD = 0.10
DEFAULT_PSI_BINS = 10
EPSILON = 1e-6


def _now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# PSI & 통계 검정
# ---------------------------------------------------------------------------
def compute_psi(
    reference: Any,
    current: Any,
    bins: int = DEFAULT_PSI_BINS,
    eps: float = EPSILON,
) -> float:
    """수치형 PSI. 기준 분포의 분위수(bins 개)로 구간을 나눠 비율 차이를 합산한다."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("PSI 계산에는 양쪽 모두 비어 있지 않은 배열이 필요합니다.")
    if bins < 2:
        raise ValueError("bins 는 2 이상이어야 합니다.")

    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.unique(np.percentile(ref, quantiles)).astype(float)
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / ref.size, eps, None)
    cur_pct = np.clip(cur_counts / cur.size, eps, None)
    return float(np.sum((ref_pct - cur_pct) * np.log(ref_pct / cur_pct)))


CATEGORY_POOL_LABEL = "__OTHER__"


def _pool_rare_categories(
    reference: pd.Series,
    current: pd.Series,
    min_category_share: float,
) -> tuple[pd.Series, pd.Series]:
    """기준 분포에서 비중이 min_category_share 미만인 희소 범주를 __OTHER__ 로 묶는다.

    고카디널리티 범주형(예: NSL-KDD service 66종)에서 소표본 변동으로 PSI 가
    폭등하는 것을 막기 위한 표준적 전처리다.
    """
    if min_category_share <= 0.0:
        return reference, current
    shares = reference.value_counts(normalize=True)
    keep = set(shares[shares >= min_category_share].index)
    ref_pooled = reference.where(reference.isin(keep), CATEGORY_POOL_LABEL)
    cur_pooled = current.where(current.isin(keep), CATEGORY_POOL_LABEL)
    return ref_pooled, cur_pooled


def compute_categorical_psi(
    reference: pd.Series,
    current: pd.Series,
    eps: float = EPSILON,
    min_category_share: float = 0.01,
) -> tuple[float, list[str]]:
    """범주형 PSI.

    기준 분포 비중이 min_category_share 미만인 희소 범주와 신규 범주는 __OTHER__ 로
    합산한 뒤, 범주별 비율 차이를 합산한다.
    """
    ref = reference.astype(str)
    cur = current.astype(str)
    ref, cur = _pool_rare_categories(ref, cur, min_category_share)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    if not categories:
        return 0.0, []
    ref_pct = np.clip(
        np.array([(ref == c).mean() for c in categories], dtype=float), eps, None
    )
    cur_pct = np.clip(
        np.array([(cur == c).mean() for c in categories], dtype=float), eps, None
    )
    psi = float(np.sum((ref_pct - cur_pct) * np.log(ref_pct / cur_pct)))
    return psi, categories


def classify_psi(
    psi: float,
    moderate_threshold: float = PSI_MODERATE_THRESHOLD,
    significant_threshold: float = PSI_SIGNIFICANT_THRESHOLD,
) -> str:
    if psi >= significant_threshold:
        return "significant"
    if psi >= moderate_threshold:
        return "moderate"
    return "stable"


def _numeric_feature_drift(
    reference: np.ndarray,
    current: np.ndarray,
    psi_moderate: float,
    psi_significant: float,
    ks_alpha: float,
    ks_stat_min: float,
    bins: int,
) -> dict[str, Any]:
    ref = reference[np.isfinite(reference)]
    cur = current[np.isfinite(current)]
    psi = compute_psi(ref, cur, bins=bins) if ref.size and cur.size else 0.0
    if ref.size >= 2 and cur.size >= 2:
        ks = ks_2samp(ref, cur, alternative="two-sided", method="asymp")
        ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        if not np.isfinite(ks_p):
            ks_stat, ks_p = 0.0, 1.0
    else:
        ks_stat, ks_p = 0.0, 1.0

    psi_level = classify_psi(psi, psi_moderate, psi_significant)
    ks_significant = bool(ks_p < ks_alpha)
    drifted = bool(
        psi >= psi_significant
        or (ks_significant and (ks_stat >= ks_stat_min or psi >= psi_moderate))
    )
    return {
        "type": "numeric",
        "psi": round(float(psi), 4),
        "psi_level": psi_level,
        "ks_statistic": round(ks_stat, 4),
        "ks_p_value": float(f"{ks_p:.6g}"),
        "ks_significant": ks_significant,
        "chi2_p_value": None,
        "drifted": drifted,
        "reference_mean": round(float(np.mean(ref)), 4) if ref.size else None,
        "current_mean": round(float(np.mean(cur)), 4) if cur.size else None,
        "reference_std": round(float(np.std(ref)), 4) if ref.size else None,
        "current_std": round(float(np.std(cur)), 4) if cur.size else None,
    }


def _categorical_feature_drift(
    reference: pd.Series,
    current: pd.Series,
    psi_moderate: float,
    psi_significant: float,
    chi2_alpha: float,
    min_category_share: float = 0.01,
) -> dict[str, Any]:
    raw_ref = reference.astype(str).reset_index(drop=True)
    raw_cur = current.astype(str).reset_index(drop=True)
    unseen_categories = sorted(set(raw_cur.unique()) - set(raw_ref.unique()))

    # 희소 범주·신규 범주는 __OTHER__ 로 합산해 소표본 PSI 폭등을 방지
    ref, cur = _pool_rare_categories(raw_ref, raw_cur, min_category_share)
    psi, categories = compute_categorical_psi(raw_ref, raw_cur, min_category_share=min_category_share)
    psi_level = classify_psi(psi, psi_moderate, psi_significant)

    chi2_stat, chi2_p = 0.0, 1.0
    if ref.size >= 2 and cur.size >= 2 and len(categories) >= 2:
        table = np.array(
            [
                [int((ref == c).sum()) for c in categories],
                [int((cur == c).sum()) for c in categories],
            ],
            dtype=float,
        )
        table = table[:, table.sum(axis=0) > 0]
        if table.shape[1] >= 2:
            try:
                chi2_stat, chi2_p, _, _ = chi2_contingency(table, correction=False)
                chi2_stat, chi2_p = float(chi2_stat), float(chi2_p)
                if not np.isfinite(chi2_p):
                    chi2_p = 1.0
            except ValueError:
                chi2_stat, chi2_p = 0.0, 1.0

    chi2_significant = bool(chi2_p < chi2_alpha)
    drifted = bool(psi >= psi_significant or (chi2_significant and psi >= psi_moderate))

    common = raw_ref.value_counts()
    common_cur = raw_cur.value_counts()
    return {
        "type": "categorical",
        "psi": round(float(psi), 4),
        "psi_level": psi_level,
        "ks_statistic": None,
        "ks_p_value": None,
        "ks_significant": None,
        "chi2_statistic": round(chi2_stat, 4),
        "chi2_p_value": float(f"{chi2_p:.6g}"),
        "chi2_significant": chi2_significant,
        "drifted": drifted,
        "n_categories_reference": int(raw_ref.nunique()),
        "n_categories_current": int(raw_cur.nunique()),
        "n_categories_after_pooling": len(categories),
        "min_category_share": min_category_share,
        "unseen_categories": unseen_categories,
        "reference_top_category": str(common.index[0]) if len(common) else None,
        "current_top_category": str(common_cur.index[0]) if len(common_cur) else None,
        "reference_mean": None,
        "current_mean": None,
        "reference_std": None,
        "current_std": None,
    }


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    psi_moderate: float = PSI_MODERATE_THRESHOLD,
    psi_significant: float = PSI_SIGNIFICANT_THRESHOLD,
    ks_alpha: float = KS_ALPHA,
    ks_stat_min: float = KS_STATISTIC_MIN,
    chi2_alpha: float = CHI2_ALPHA,
    drift_ratio_threshold: float = DRIFT_FEATURE_RATIO_THRESHOLD,
    critical_psi_threshold: float = PSI_CRITICAL_THRESHOLD,
    bins: int = DEFAULT_PSI_BINS,
    min_category_share: float = 0.01,
) -> dict[str, Any]:
    """배치 전체 드리프트 판정 (수치형 + 범주형 자동 구분)."""
    features = list(feature_columns) if feature_columns is not None else list(DRIFT_ALL_COLUMNS)
    missing_ref = [c for c in features if c not in reference_df.columns]
    missing_cur = [c for c in features if c not in current_df.columns]
    if missing_ref or missing_cur:
        raise ValueError(
            f"드리프트 피처 누락 - reference: {missing_ref}, current: {missing_cur}"
        )
    if len(reference_df) == 0 or len(current_df) == 0:
        raise ValueError("reference/current 배치가 비어 있습니다.")

    categorical_set = set(DRIFT_CATEGORICAL_COLUMNS)
    per_feature: dict[str, dict[str, Any]] = {}
    for col in features:
        is_categorical = col in categorical_set or not pd.api.types.is_numeric_dtype(
            reference_df[col]
        )
        if is_categorical:
            per_feature[col] = _categorical_feature_drift(
                reference_df[col],
                current_df[col],
                psi_moderate=psi_moderate,
                psi_significant=psi_significant,
                chi2_alpha=chi2_alpha,
                min_category_share=min_category_share,
            )
        else:
            per_feature[col] = _numeric_feature_drift(
                reference_df[col].to_numpy(dtype=float),
                current_df[col].to_numpy(dtype=float),
                psi_moderate=psi_moderate,
                psi_significant=psi_significant,
                ks_alpha=ks_alpha,
                ks_stat_min=ks_stat_min,
                bins=bins,
            )

    drifted_features = [c for c in features if per_feature[c]["drifted"]]
    critical_features = [
        c for c in features if per_feature[c]["psi"] >= critical_psi_threshold
    ]
    n_features = len(features)
    drift_ratio = len(drifted_features) / n_features if n_features else 0.0
    overall_drift = bool(
        drift_ratio >= drift_ratio_threshold or len(critical_features) > 0
    )

    return {
        "overall_drift": overall_drift,
        "drifted_feature_count": len(drifted_features),
        "n_features": n_features,
        "drift_ratio": round(float(drift_ratio), 4),
        "drifted_features": drifted_features,
        "critical_features": critical_features,
        "moderate_features": [
            c for c in features if per_feature[c]["psi_level"] == "moderate"
        ],
        "n_reference": int(len(reference_df)),
        "n_current": int(len(current_df)),
        "thresholds": {
            "psi_moderate": psi_moderate,
            "psi_significant": psi_significant,
            "psi_critical": critical_psi_threshold,
            "ks_alpha": ks_alpha,
            "ks_statistic_min": ks_stat_min,
            "chi2_alpha": chi2_alpha,
            "min_category_share": min_category_share,
            "drift_ratio": drift_ratio_threshold,
        },
        "rule": (
            "numeric drifted = PSI>=0.20 OR (KS p<alpha AND (KS stat>=0.10 OR PSI>=0.10)); "
            "categorical drifted = PSI>=0.20 OR (chi2 p<alpha AND PSI>=0.10); "
            "overall_drift = drifted_ratio>=0.10 OR any PSI>=0.25"
        ),
        "features": per_feature,
    }


def _print_report(title: str, report: dict[str, Any], top_n: int | None = None) -> None:
    print(f"\n=== {title} ===")
    print(
        f"reference={report['n_reference']:,} rows | current={report['n_current']:,} rows | "
        f"overall_drift={report['overall_drift']} "
        f"({report['drifted_feature_count']}/{report['n_features']} features, "
        f"ratio={report['drift_ratio']:.2%})"
    )
    feats = list(report["features"].items())
    feats.sort(key=lambda kv: kv[1]["psi"], reverse=True)
    if top_n:
        feats = feats[:top_n]
    print(f"{'feature':<28}{'type':<12}{'PSI':>8}{'level':>13}{'stat':>10}{'p-value':>11}{'drifted':>8}")
    print("-" * 90)
    for name, info in feats:
        if info["type"] == "numeric":
            stat, pv = info["ks_statistic"], info["ks_p_value"]
        else:
            stat, pv = info["chi2_statistic"], info["chi2_p_value"]
        stat_str = f"{stat:.4f}" if stat is not None else "-"
        pv_str = f"{pv:.3g}" if pv is not None else "-"
        print(
            f"{name:<28}{info['type']:<12}{info['psi']:>8.4f}{info['psi_level']:>13}"
            f"{stat_str:>10}{pv_str:>11}{str(info['drifted']):>8}"
        )
    print(f"drifted features: {report['drifted_features']}")


def run_demo(
    n_rows: int | None = None,
    seed: int = 42,
    report_path: Path | None = REPORTS_DIR / "drift_demo.json",
    verbose: bool = True,
) -> dict[str, Any]:
    """NSL-KDD 기반 데모.

    1) 동일 분포 배치: KDDTrain+ 를 반으로 나눈 기준/신규 배치 -> 드리프트 없음 기대
    2) 실제 분포 변화 배치: KDDTrain+ 기준 vs 공식 KDDTest+ (시기·공격 구성 변화) -> 드리프트 탐지 기대
    """
    train_df = load_nsl_kdd("train", n_rows=n_rows, seed=seed)
    test_df = load_nsl_kdd(
        "test",
        n_rows=None if n_rows is None else max(2000, min(n_rows // 4, 6000)),
        seed=seed + 1,
    )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_df))
    half = len(train_df) // 2
    ref_df = train_df.iloc[np.sort(perm[:half])][DRIFT_ALL_COLUMNS].reset_index(drop=True)
    same_df = train_df.iloc[np.sort(perm[half:])][DRIFT_ALL_COLUMNS].reset_index(drop=True)
    test_feat_df = test_df[DRIFT_ALL_COLUMNS].reset_index(drop=True)

    same_report = detect_drift(ref_df, same_df)
    drifted_report = detect_drift(ref_df, test_feat_df)

    if verbose:
        _print_report("1) 동일 분포 신규 배치 (KDDTrain+ 분할)", same_report, top_n=8)
        _print_report("2) 시기·공격 구성 변화 배치 (KDDTest+, 미지 공격 포함)", drifted_report, top_n=15)

    payload = {
        "generated_at": _now_iso(),
        "dataset": "NSL-KDD",
        "seed": seed,
        "same_distribution_batch": same_report,
        "shifted_batch_kddtest": drifted_report,
    }
    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        if verbose:
            print(f"\n[saved] {report_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="NetGuard MLOps 드리프트 감지 (PSI + KS / 카이제곱)")
    parser.add_argument("--reference-csv", type=Path, default=None)
    parser.add_argument("--current-csv", type=Path, default=None)
    parser.add_argument("--n-rows", type=int, default=None, help="데모 데이터 샘플 행 수")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "drift_demo.json")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()

    if (args.reference_csv is None) != (args.current_csv is None):
        parser.error("--reference-csv 와 --current-csv 는 함께 지정해야 합니다.")

    if args.reference_csv is not None:
        ref_df = pd.read_csv(args.reference_csv)
        cur_df = pd.read_csv(args.current_csv)
        report = detect_drift(ref_df, cur_df)
        _print_report("CSV 배치 드리프트 비교", report, top_n=20)
        payload = {"generated_at": _now_iso(), "report": report}
        if not args.no_report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with open(args.report, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        return

    run_demo(
        n_rows=args.n_rows,
        seed=args.seed,
        report_path=None if args.no_report else args.report,
    )


if __name__ == "__main__":
    main()
