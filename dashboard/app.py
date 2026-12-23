"""NetGuard MLOps 실시간 모니터링 대시보드 (Streamlit).

실행:
    streamlit run dashboard/app.py
    # Docker Compose: docker compose up dashboard  → http://localhost:8501

탭 구성
-------
① 모델 성능 비교            — reports/metrics.json, reports/feature_importance.json
② 데이터 드리프트 감시      — reports/drift_demo.json
③ 자동 재학습 & 레지스트리  — reports/retraining_log.json, reports/registry.json
④ 실시간 이상 탐지 테스트   — models/production/model.joblib (또는 best_model) 로컬 추론
                              또는 FastAPI /predict 호출
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import core  # noqa: E402
from dashboard.presets import PRESET_ORDER, PRESETS  # noqa: E402

st.set_page_config(
    page_title="NetGuard MLOps · 모니터링 대시보드",
    page_icon="🛡️",
    layout="wide",
)

# 시뮬레이터에서 조절할 주요 트래픽 피처
COUNT_FIELDS: list[tuple[str, str]] = [
    ("src_bytes", "src_bytes — 출발지→목적지 바이트"),
    ("dst_bytes", "dst_bytes — 목적지→출발지 바이트"),
    ("duration", "duration — 연결 지속 시간(초)"),
    ("count", "count — 최근 2초 동일 호스트 연결 수"),
    ("srv_count", "srv_count — 최근 2초 동일 서비스 연결 수"),
    ("dst_host_count", "dst_host_count — 목적지 호스트 연결 수"),
    ("dst_host_srv_count", "dst_host_srv_count — 목적지 호스트 서비스 연결 수"),
    ("hot", "hot — 민감 접근 지표"),
    ("num_failed_logins", "num_failed_logins — 로그인 실패 수"),
    ("logged_in", "logged_in — 로그인 성공(0/1)"),
]
RATE_FIELDS: list[tuple[str, str]] = [
    ("serror_rate", "serror_rate — SYN 오류 비율"),
    ("srv_serror_rate", "srv_serror_rate — 동일 서비스 SYN 오류 비율"),
    ("rerror_rate", "rerror_rate — REJ 오류 비율"),
    ("srv_rerror_rate", "srv_rerror_rate — 동일 서비스 REJ 오류 비율"),
    ("same_srv_rate", "same_srv_rate — 동일 서비스 비율"),
    ("diff_srv_rate", "diff_srv_rate — 다른 서비스 비율"),
    ("dst_host_same_srv_rate", "dst_host_same_srv_rate"),
    ("dst_host_diff_srv_rate", "dst_host_diff_srv_rate"),
    ("dst_host_same_src_port_rate", "dst_host_same_src_port_rate"),
    ("dst_host_serror_rate", "dst_host_serror_rate"),
    ("dst_host_rerror_rate", "dst_host_rerror_rate"),
]
CATEGORY_FIELDS: list[tuple[str, str]] = [
    ("protocol_type", "protocol_type — 프로토콜"),
    ("service", "service — 대상 서비스"),
    ("flag", "flag — 연결 상태 플래그"),
]
VAL_COLOR = "#4C78A8"
TEST_COLOR = "#E45756"
PSI_COLOR_DOMAIN = ["stable", "moderate", "significant", "critical"]
PSI_COLOR_RANGE = ["#4C78A8", "#F2C14E", "#F28E2B", "#E45756"]


# ---------------------------------------------------------------------------
# 공통 헬퍼
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_artifact_cached(path_str: str, mtime: float) -> dict[str, Any]:
    """모델 아티팩트 캐시 (경로+수정시간 키)."""
    return core.load_model_artifact(path_str)


def _missing_guide(report_key: str, title: str) -> None:
    label, command = core.GENERATION_COMMANDS[report_key]
    filename = core.REPORT_FILES[report_key]
    st.warning(
        f"**{title} 리포트(`reports/{filename}`)가 아직 없습니다.**\n\n"
        f"저장소 루트에서 아래 명령을 실행한 뒤 **🔄 리포트 다시 불러오기**를 누르세요."
    )
    st.code(command, language="bash")


def _display_name(name: str | None) -> str:
    if not name:
        return "-"
    return core.MODEL_DISPLAY_NAMES.get(name, name)


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if pd.isna(number):
        return "-"
    return f"{number:.{digits}f}"


def _badge_html(overall_drift: bool, title: str, subtitle: str) -> str:
    color = "#c0392b" if overall_drift else "#1e8449"
    background = "#fdecea" if overall_drift else "#e8f8ee"
    label = "🚨 DRIFT DETECTED · 드리프트 감지" if overall_drift else "✅ STABLE · 안정"
    return (
        f'<div style="border:1px solid {color}; background:{background}; border-radius:10px;'
        f' padding:12px 14px; margin-bottom:8px;">'
        f'<div style="font-size:13px; color:{color}; font-weight:700; letter-spacing:.3px;">{label}</div>'
        f'<div style="font-size:16px; font-weight:700; color:#222; margin-top:2px;">{title}</div>'
        f'<div style="font-size:12px; color:#555; margin-top:2px;">{subtitle}</div>'
        f"</div>"
    )


def _grouped_bar_chart(long_df: pd.DataFrame, metric_key: str, model_order: list[str]) -> alt.Chart:
    sub = long_df[(long_df["metric_key"] == metric_key) & long_df["value"].notna()].copy()
    metric_label = core.METRIC_LABELS[metric_key]
    return (
        alt.Chart(sub)
        .mark_bar()
        .encode(
            x=alt.X(
                "model_label:N",
                sort=model_order,
                axis=alt.Axis(labelAngle=-30, labelLimit=140, title=None),
            ),
            y=alt.Y("value:Q", title=metric_label, scale=alt.Scale(zero=True)),
            xOffset=alt.XOffset("split:N"),
            color=alt.Color(
                "split:N",
                scale=alt.Scale(domain=["Val", "Test"], range=[VAL_COLOR, TEST_COLOR]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("model_label:N", title="모델"),
                alt.Tooltip("split:N", title="분할"),
                alt.Tooltip("value:Q", title=metric_label, format=".4f"),
            ],
        )
        .properties(height=270, title=f"{metric_label} — Val(동일 분포) vs Test(KDDTest+)")
    )


# ---------------------------------------------------------------------------
# 탭 ① 모델 성능 비교
# ---------------------------------------------------------------------------
def render_performance_tab(
    metrics: dict[str, Any] | None,
    feature_importance: dict[str, Any] | None,
) -> None:
    st.markdown("### 📊 모델 성능 비교 — Validation(동일 분포) vs KDDTest+(미지 공격)")
    if not metrics:
        _missing_guide("metrics", "모델 성능")
        st.caption("같은 `python src/train.py` 명령이 `feature_importance.json` 도 함께 만듭니다.")
        return

    df = core.build_model_comparison(metrics)
    if df.empty:
        st.info("`metrics.json` 에 비교 가능한 모델 결과가 없습니다.")
        return

    dataset = metrics.get("dataset") or {}
    best_name = (metrics.get("best_model") or {}).get("name")
    top = st.columns(4)
    top[0].metric(
        "학습 데이터 (KDDTrain+ train / val)",
        f"{int(dataset.get('n_train') or 0):,} / {int(dataset.get('n_val') or 0):,}",
    )
    top[1].metric("홀드아웃 테스트 (KDDTest+)", f"{int(dataset.get('n_test') or 0):,}행")
    top[2].metric("최고 검증 모델 (Val F1)", _display_name(best_name))
    top[3].metric("리포트 생성 시각", str(metrics.get("generated_at", "-"))[:16].replace("T", " "))

    # --- 지도학습 vs Autoencoder 트레이드오프 카드 -------------------------
    st.markdown("#### 지도학습(KDDTest+ 급락) vs PyTorch Autoencoder(미지 공격 강세) 트레이드오프")
    tradeoff = core.build_tradeoff_summary(metrics)
    if tradeoff["autoencoder_available"] and tradeoff["supervised_best_test_f1"] is not None:
        cards = st.columns(4)
        cards[0].metric(
            "지도학습 최고 Test F1",
            _fmt(tradeoff["supervised_best_test_f1"]),
            tradeoff["supervised_best_label"],
            delta_color="off",
        )
        cards[1].metric(
            "지도학습 평균 F1 (Val → Test)",
            f"{_fmt(tradeoff['supervised_mean_val_f1'])} → {_fmt(tradeoff['supervised_mean_test_f1'])}",
            f"Val 대비 {_fmt(tradeoff['supervised_mean_f1_drop'])} 하락",
            delta_color="off",
        )
        cards[2].metric(
            "Autoencoder Test F1",
            _fmt(tradeoff["autoencoder_test_f1"]),
            f"{tradeoff['autoencoder_gain_vs_supervised']:+.4f} vs 지도 최고",
        )
        cards[3].metric(
            "Autoencoder Test FPR",
            _fmt(tradeoff["autoencoder_test_fpr"]),
            f"{tradeoff['autoencoder_fpr_gap']:+.4f} vs 지도 평균",
            delta_color="inverse",
        )
        st.info(
            "동일 분포(Val)에서는 지도학습이 포화 성능(≈0.999)이지만, 학습에 없던 공격 유형이 포함된 "
            "KDDTest+ 에서는 지도학습 F1 이 크게 하락합니다. 정상 트래픽만 배운 Autoencoder 는 미지 공격에서 "
            "더 높은 F1 을 유지하는 대신 FPR(오탐)이 높아, 오탐 비용과의 트레이드오프를 함께 봐야 합니다."
        )
    else:
        st.caption("지도학습·Autoencoder 비교에 필요한 모델 결과가 일부 없습니다.")

    # --- 성능 비교 표 -------------------------------------------------------
    st.markdown("#### 전체 모델 성능 비교 표")
    display = df.copy()
    display["모델"] = display["label"] + display["is_best"].map({True: " ★", False: ""})
    display = display.rename(
        columns={
            "kind": "유형",
            "threshold": "임계값",
            "val_f1": "Val F1",
            "test_f1": "Test F1",
            "val_roc_auc": "Val ROC-AUC",
            "test_roc_auc": "Test ROC-AUC",
            "val_pr_auc": "Val PR-AUC",
            "test_pr_auc": "Test PR-AUC",
            "val_fpr": "Val FPR",
            "test_fpr": "Test FPR",
            "f1_drop": "F1 하락(Val-Test)",
        }
    )
    show_cols = [
        "모델", "유형", "Val F1", "Test F1", "Val ROC-AUC", "Test ROC-AUC",
        "Val PR-AUC", "Test PR-AUC", "Val FPR", "Test FPR", "임계값", "F1 하락(Val-Test)",
    ]
    number_cols = [c for c in show_cols if c not in ("모델", "유형")]
    st.dataframe(
        display[show_cols],
        width="stretch",
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.4f") for c in number_cols},
    )
    st.caption("★ = validation F1 최고 모델(동률 시 FPR 최소). Test 는 공식 KDDTest+(미지 공격 17종 포함).")

    # --- Val vs Test 그룹 막대 차트 (2x2) ----------------------------------
    st.markdown("#### Val vs Test 지표 비교 (막대 차트)")
    long_df = core.build_performance_long(df)
    model_order = list(df["label"])
    grid = st.columns(2)
    for idx, metric_key in enumerate(("f1", "roc_auc", "pr_auc", "fpr")):
        chart = _grouped_bar_chart(long_df, metric_key, model_order)
        with grid[idx % 2]:
            st.altair_chart(chart, width="stretch")

    # --- Test F1 vs FPR 트레이드오프 산점도 --------------------------------
    st.markdown("#### KDDTest+ 성능 트레이드오프 — F1(높을수록 좋음) vs FPR(낮을수록 좋음)")
    scatter_df = df.dropna(subset=["test_f1", "test_fpr"]).copy()
    if not scatter_df.empty:
        base = (
            alt.Chart(scatter_df)
            .mark_circle(size=260, opacity=0.85)
            .encode(
                x=alt.X(
                    "test_fpr:Q",
                    title="KDDTest+ FPR (오탐률)",
                    scale=alt.Scale(zero=False),
                ),
                y=alt.Y(
                    "test_f1:Q",
                    title="KDDTest+ F1",
                    scale=alt.Scale(zero=False),
                ),
                color=alt.Color(
                    "kind:N",
                    title=None,
                    scale=alt.Scale(
                        domain=["지도학습", "Autoencoder (비지도)"],
                        range=[VAL_COLOR, TEST_COLOR],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("label:N", title="모델"),
                    alt.Tooltip("test_f1:Q", title="Test F1", format=".4f"),
                    alt.Tooltip("test_fpr:Q", title="Test FPR", format=".4f"),
                    alt.Tooltip("val_f1:Q", title="Val F1", format=".4f"),
                ],
            )
        )
        labels = (
            alt.Chart(scatter_df)
            .mark_text(dy=-14, fontSize=11)
            .encode(x="test_fpr:Q", y="test_f1:Q", text="label:N")
        )
        st.altair_chart((base + labels).properties(height=320), width="stretch")

    # --- Permutation Importance --------------------------------------------
    st.markdown("#### Permutation Importance — 원인 피처 Top (F1 감소량)")
    if not feature_importance:
        _missing_guide("feature_importance", "피처 중요도")
    else:
        imp = core.build_importance_table(feature_importance)
        if imp.empty:
            st.info("`feature_importance.json` 에 피처 중요도 항목이 없습니다.")
        else:
            st.caption(
                f"모델: {_display_name(feature_importance.get('model_name'))} · "
                f"방식: {feature_importance.get('method')} · "
                f"검증 {int(feature_importance.get('n_rows') or 0):,}행 × "
                f"{feature_importance.get('n_repeats')}회 반복 · "
                f"지표: {feature_importance.get('metric')}"
            )
            top_imp = imp.head(15)
            imp_chart = (
                alt.Chart(top_imp)
                .mark_bar(color=VAL_COLOR)
                .encode(
                    x=alt.X("importance_mean:Q", title="F1 감소량 (importance_mean)"),
                    y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                    tooltip=[
                        alt.Tooltip("rank:O", title="순위"),
                        alt.Tooltip("feature:N", title="피처"),
                        alt.Tooltip("importance_mean:Q", title="F1 감소량", format=".5f"),
                        alt.Tooltip("importance_std:Q", title="표준편차", format=".5f"),
                    ],
                )
                .properties(height=420, title="Permutation Importance Top 15")
            )
            st.altair_chart(imp_chart, width="stretch")
            imp_table = imp[["rank", "feature", "importance_mean", "importance_std"]].rename(
                columns={
                    "rank": "순위",
                    "feature": "피처",
                    "importance_mean": "F1 감소량(평균)",
                    "importance_std": "표준편차",
                }
            )
            st.dataframe(
                imp_table,
                width="stretch",
                hide_index=True,
                column_config={
                    "F1 감소량(평균)": st.column_config.NumberColumn(format="%.5f"),
                    "표준편차": st.column_config.NumberColumn(format="%.5f"),
                },
            )


# ---------------------------------------------------------------------------
# 탭 ② 데이터 드리프트 감시
# ---------------------------------------------------------------------------
def render_drift_tab(drift: dict[str, Any] | None) -> None:
    st.markdown("### 📡 데이터 드리프트 감시 — 동일 분포 vs KDDTest+")
    if not drift:
        _missing_guide("drift", "데이터 드리프트")
        return

    same = core.drift_summary(drift, core.DRIFT_SAME_BATCH)
    shifted = core.drift_summary(drift, core.DRIFT_SHIFTED_BATCH)

    cols = st.columns(2)
    specs = [
        (cols[0], same, "동일 분포 배치 (KDDTrain+ 홀드아웃)", "기준 분포와 같은 분포 — 드리프트가 없어야 정상"),
        (cols[1], shifted, "KDDTest+ 배치 (미지 공격 포함)", "분포 이동 발생 — 재학습 트리거 대상"),
    ]
    for col, summary, title, subtitle in specs:
        with col:
            st.markdown(
                _badge_html(summary["overall_drift"], title, subtitle),
                unsafe_allow_html=True,
            )
            inner = st.columns(3)
            inner[0].metric(
                "드리프트 피처",
                f"{summary['drifted_feature_count']} / {summary['n_features']}",
                f"{summary['drift_ratio'] * 100:.1f}%",
                delta_color="off",
            )
            inner[1].metric(
                "reference → current",
                f"{summary['n_reference']:,} → {summary['n_current']:,}",
            )
            inner[2].metric(
                "PSI 경보 임계",
                f"≥ {summary['thresholds'].get('psi_significant', 0.2)}",
                f"critical {summary['thresholds'].get('psi_critical', 0.25)}",
                delta_color="off",
            )

    st.divider()
    batch_label = st.radio(
        "차트로 볼 배치 선택",
        ["KDDTest+ 배치 (분포 변화)", "동일 분포 배치 (기준선)"],
        horizontal=True,
        key="drift_batch_select",
    )
    batch_key = (
        core.DRIFT_SHIFTED_BATCH
        if batch_label.startswith("KDDTest+")
        else core.DRIFT_SAME_BATCH
    )
    table = core.build_drift_table(drift, batch_key)
    if table.empty:
        st.info("선택한 배치의 피처별 드리프트 결과가 없습니다.")
        return

    top_psi = table.sort_values("psi", ascending=False).head(20).copy()
    psi_bars = (
        alt.Chart(top_psi)
        .mark_bar()
        .encode(
            x=alt.X("psi:Q", title="PSI (Population Stability Index)"),
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            color=alt.Color(
                "psi_level:N",
                title="PSI 등급",
                scale=alt.Scale(domain=PSI_COLOR_DOMAIN, range=PSI_COLOR_RANGE),
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="피처"),
                alt.Tooltip("type:N", title="유형"),
                alt.Tooltip("psi:Q", title="PSI", format=".4f"),
                alt.Tooltip("psi_level:N", title="등급"),
                alt.Tooltip("drifted:N", title="드리프트"),
            ],
        )
        .properties(height=430, title="피처별 PSI Top 20 (점선: 0.1 moderate / 0.2 significant / 0.25 critical)")
    )
    psi_rules = (
        alt.Chart(pd.DataFrame({"threshold": [0.1, 0.2, 0.25]}))
        .mark_rule(strokeDash=[4, 4], color="#888888")
        .encode(x="threshold:Q")
    )
    st.altair_chart(psi_bars + psi_rules, width="stretch")

    numeric = table[table["type"] == "numeric"].dropna(subset=["ks_statistic"])
    if not numeric.empty:
        top_ks = numeric.sort_values("ks_statistic", ascending=False).head(20).copy()
        ks_bars = (
            alt.Chart(top_ks)
            .mark_bar()
            .encode(
                x=alt.X("ks_statistic:Q", title="KS Statistic (두 분포의 최대 누적 차이)"),
                y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                color=alt.Color(
                    "drifted:N",
                    title="드리프트",
                    scale=alt.Scale(domain=[True, False], range=[TEST_COLOR, VAL_COLOR]),
                ),
                tooltip=[
                    alt.Tooltip("feature:N", title="피처"),
                    alt.Tooltip("ks_statistic:Q", title="KS Statistic", format=".4f"),
                    alt.Tooltip("ks_p_value:Q", title="KS p-value", format=".3e"),
                    alt.Tooltip("drifted:N", title="드리프트"),
                ],
            )
            .properties(height=430, title="수치형 피처 KS-Test Statistic Top 20 (점선: 0.10)")
        )
        ks_rule = (
            alt.Chart(pd.DataFrame({"threshold": [0.1]}))
            .mark_rule(strokeDash=[4, 4], color="#888888")
            .encode(x="threshold:Q")
        )
        st.altair_chart(ks_bars + ks_rule, width="stretch")

    st.markdown("#### 피처별 드리프트 상세 표")
    detail = table.rename(
        columns={
            "rank": "순위",
            "feature": "피처",
            "type": "유형",
            "drifted": "드리프트",
            "psi": "PSI",
            "psi_level": "PSI 등급",
            "ks_statistic": "KS Statistic",
            "ks_p_value": "KS p-value",
            "chi2_statistic": "Chi2 Statistic",
            "chi2_p_value": "Chi2 p-value",
            "reference_mean": "기준 평균",
            "current_mean": "현재 평균",
            "reference_top_category": "기준 최빈 범주",
            "current_top_category": "현재 최빈 범주",
        }
    )
    st.dataframe(
        detail[
            [
                "순위", "피처", "유형", "드리프트", "PSI", "PSI 등급", "KS Statistic", "KS p-value",
                "Chi2 Statistic", "Chi2 p-value", "기준 평균", "현재 평균", "기준 최빈 범주", "현재 최빈 범주",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "PSI": st.column_config.NumberColumn(format="%.4f"),
            "KS Statistic": st.column_config.NumberColumn(format="%.4f"),
            "KS p-value": st.column_config.NumberColumn(format="%.3e"),
            "Chi2 Statistic": st.column_config.NumberColumn(format="%.2f"),
            "Chi2 p-value": st.column_config.NumberColumn(format="%.3e"),
            "기준 평균": st.column_config.NumberColumn(format="%.2f"),
            "현재 평균": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    thresholds = (drift.get(batch_key) or {}).get("thresholds") or {}
    st.caption(
        f"판정 규칙: {drift.get(batch_key, {}).get('rule', '-')} "
        f"| 임계값: {thresholds}"
    )


# ---------------------------------------------------------------------------
# 탭 ③ 자동 재학습 & 모델 레지스트리
# ---------------------------------------------------------------------------
def _render_version_cards(versions: list[dict[str, Any]], current: str | None) -> None:
    for entry in versions:
        if not isinstance(entry, dict):
            continue
        version = entry.get("version")
        icon = "🏆" if version == current else "📦"
        title = f"{icon} {version}" + (" · 현재 운영(production)" if version == current else "")
        with st.container(border=True):
            st.markdown(f"**{title}** — {_display_name(entry.get('model_name'))}")
            cols = st.columns(4)
            val = entry.get("val_metrics") or {}
            cols[0].metric("Val F1 / FPR", f"{_fmt(val.get('f1'))} / {_fmt(val.get('fpr'))}")
            cols[1].metric("임계값", _fmt(entry.get("threshold"), 2))
            cols[2].metric("train / val", f"{int(entry.get('train_size') or 0):,} / {int(entry.get('val_size') or 0):,}")
            cols[3].metric("승격 시각", str(entry.get("promoted_at", "-"))[:19].replace("T", " "))
            st.caption(f"승격 사유: {entry.get('promotion_reason', '-')}")
            drift_ctx = entry.get("drift_context") or {}
            if drift_ctx:
                st.caption(
                    f"드리프트 컨텍스트 — 배치 `{drift_ctx.get('batch_name')}` · "
                    f"overall_drift={drift_ctx.get('overall_drift')} · "
                    f"drift_ratio={drift_ctx.get('drift_ratio')} · "
                    f"드리프트 피처 {len(drift_ctx.get('drifted_features') or [])}개"
                )


def render_retraining_tab(
    retraining: dict[str, Any] | None,
    registry: dict[str, Any] | None,
) -> None:
    st.markdown("### 🔄 자동 재학습 & 모델 레지스트리")
    if not registry and not retraining:
        _missing_guide("registry", "모델 레지스트리")
        _missing_guide("retraining", "자동 재학습 로그")
        return

    if registry:
        versions = registry.get("versions") or []
        current = registry.get("production_version")
        top = st.columns(4)
        top[0].metric("현재 운영 버전 (production)", str(current))
        current_entry = next(
            (v for v in versions if isinstance(v, dict) and v.get("version") == current), None
        )
        if current_entry:
            top[1].metric("운영 모델", _display_name(current_entry.get("model_name")))
            top[2].metric("운영 임계값", _fmt(current_entry.get("threshold"), 2))
            top[3].metric("등록 버전 수", f"{len(versions)}개")

        st.markdown("#### 버전 승격 이력 (Model Registry)")
        reg_df = core.build_registry_table(registry)
        if not reg_df.empty:
            reg_display = reg_df.rename(
                columns={
                    "version": "버전",
                    "is_current": "운영 중",
                    "model_name": "모델",
                    "threshold": "임계값",
                    "train_size": "학습 행 수",
                    "val_size": "Val 행 수",
                    "val_f1": "Val F1",
                    "val_fpr": "Val FPR",
                    "holdout_f1": "홀드아웃 F1",
                    "holdout_fpr": "홀드아웃 FPR",
                    "created_at": "생성",
                    "promoted_at": "승격",
                    "promotion_reason": "승격 사유",
                }
            )
            st.dataframe(
                reg_display,
                width="stretch",
                hide_index=True,
                column_config={
                    c: st.column_config.NumberColumn(format="%.4f")
                    for c in ("임계값", "Val F1", "Val FPR", "홀드아웃 F1", "홀드아웃 FPR")
                },
            )

        promo = core.build_latest_promotion(registry)
        if promo:
            st.markdown(
                f"#### 🥊 Champion vs Challenger — `{promo['previous_version']}` → `{promo['version']}` 승격 비교"
            )
            champion = promo["champion"]
            challenger = promo["challenger"]
            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    st.markdown(f"**🥊 Champion (이전 운영 모델 · {promo['previous_version']})**")
                    m = st.columns(3)
                    m[0].metric("홀드아웃 F1", _fmt(champion.get("f1")))
                    m[1].metric("ROC-AUC", _fmt(champion.get("roc_auc")))
                    m[2].metric("FPR", _fmt(champion.get("fpr")))
                    st.caption(
                        f"PR-AUC {_fmt(champion.get('pr_auc'))} · TPR {_fmt(champion.get('tpr'))} · "
                        f"Precision {_fmt(champion.get('precision'))} · 임계값 {_fmt(champion.get('threshold'), 2)}"
                    )
            with right:
                with st.container(border=True):
                    st.markdown(f"**🏆 Challenger (승격된 신규 모델 · {promo['version']})**")
                    m = st.columns(3)
                    m[0].metric(
                        "홀드아웃 F1",
                        _fmt(challenger.get("f1")),
                        f"{_diff(champion, challenger, 'f1'):+.4f}",
                    )
                    m[1].metric(
                        "ROC-AUC",
                        _fmt(challenger.get("roc_auc")),
                        f"{_diff(champion, challenger, 'roc_auc'):+.4f}",
                    )
                    m[2].metric(
                        "FPR",
                        _fmt(challenger.get("fpr")),
                        f"{_diff(champion, challenger, 'fpr'):+.4f}",
                        delta_color="inverse",
                    )
                    st.caption(
                        f"PR-AUC {_fmt(challenger.get('pr_auc'))} · TPR {_fmt(challenger.get('tpr'))} · "
                        f"Precision {_fmt(challenger.get('precision'))} · 임계값 {_fmt(challenger.get('threshold'), 2)}"
                    )
            diff = core.build_metric_diff_table(champion, challenger)
            if not diff.empty:
                diff_display = diff.rename(
                    columns={
                        "metric": "지표",
                        "champion": "Champion (이전)",
                        "challenger": "Challenger (신규)",
                        "delta": "변화 (신규-이전)",
                    }
                )[["지표", "Champion (이전)", "Challenger (신규)", "변화 (신규-이전)"]]
                st.dataframe(
                    diff_display,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        c: st.column_config.NumberColumn(format="%.4f")
                        for c in ("Champion (이전)", "Challenger (신규)", "변화 (신규-이전)")
                    },
                )
            st.success(f"승격 사유: {promo['promotion_reason']}")
            drift_ctx = promo["drift_context"]
            if drift_ctx:
                st.caption(
                    f"트리거 배치 `{drift_ctx.get('batch_name')}` · overall_drift={drift_ctx.get('overall_drift')} · "
                    f"drift_ratio={drift_ctx.get('drift_ratio')} · "
                    f"드리프트 피처: {', '.join(drift_ctx.get('drifted_features') or []) or '-'}"
                )

        st.markdown("#### 등록 버전 상세")
        _render_version_cards(versions, current)

    if retraining:
        st.divider()
        st.markdown("#### 자동 재학습 파이프라인 단계 (모니터링 배치 시뮬레이션)")
        config = retraining.get("config") or {}
        st.caption(
            f"초기 버전 {retraining.get('initial_production_version')} → 최종 버전 "
            f"{retraining.get('final_production_version')} · 승격 게이트: F1 개선 ≥ {config.get('min_f1_delta')} "
            f"그리고 FPR 악화 ≤ {config.get('max_fpr_increase')} · 드리프트 피처 비율 임계 "
            f"{config.get('drift_feature_ratio_threshold')}"
        )
        steps_df = core.build_retraining_steps_table(retraining)
        if not steps_df.empty:
            steps_display = steps_df.rename(
                columns={
                    "step": "단계",
                    "batch_name": "배치",
                    "description": "설명",
                    "n_rows": "행 수",
                    "positive_rate": "공격 비율",
                    "overall_drift": "전체 드리프트",
                    "drift_ratio": "드리프트 비율",
                    "drifted_feature_count": "드리프트 피처 수",
                    "champion_before": "이전 챔피언",
                    "action": "조치",
                    "promoted": "승격",
                    "new_version": "새 버전",
                    "champion_after": "이후 챔피언",
                    "champion_holdout_f1": "챔피언 홀드아웃 F1",
                    "challenger_holdout_f1": "챌린저 홀드아웃 F1",
                    "reason": "사유",
                }
            )
            st.dataframe(
                steps_display[
                    [
                        "단계", "배치", "행 수", "공격 비율", "전체 드리프트", "드리프트 비율",
                        "드리프트 피처 수", "이전 챔피언", "조치", "승격", "새 버전",
                        "챔피언 홀드아웃 F1", "챌린저 홀드아웃 F1", "사유",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    c: st.column_config.NumberColumn(format="%.4f")
                    for c in ("공격 비율", "드리프트 비율", "챔피언 홀드아웃 F1", "챌린저 홀드아웃 F1")
                },
            )

        for idx, step in enumerate(retraining.get("steps") or [], start=1):
            if not isinstance(step, dict):
                continue
            drift = step.get("drift") or {}
            action_icon = {
                "promoted": "🏆",
                "retrain_rejected": "⛔",
                "no_action": "⏸️",
            }.get(str(step.get("action")), "•")
            drift_text = "🚨 드리프트 감지" if drift.get("overall_drift") else "✅ 안정"
            header = (
                f"{action_icon} 단계 {idx} · {step.get('batch_name')} · {drift_text} · "
                f"조치: {step.get('action')}"
                + (f" → {step.get('new_version')}" if step.get("promoted") else "")
            )
            with st.expander(header, expanded=bool(step.get("promoted"))):
                st.write(step.get("description") or "")
                cols = st.columns(4)
                cols[0].metric("배치 행 수", f"{int(step.get('n_rows') or 0):,}")
                cols[1].metric(
                    "드리프트 피처",
                    f"{drift.get('drifted_feature_count', 0)} / {drift.get('n_features', 0)}",
                    f"{float(drift.get('drift_ratio') or 0) * 100:.1f}%",
                    delta_color="off",
                )
                cols[2].metric("이전 챔피언", str(step.get("champion_version_before") or "-"))
                cols[3].metric(
                    "결과",
                    str(step.get("new_version") or step.get("champion_version_after") or "-")
                    if step.get("promoted") else "유지",
                )
                st.caption(f"사유: {step.get('reason', '-')}")
                champion = step.get("champion_metrics_on_holdout")
                challenger = step.get("challenger_metrics_on_holdout")
                if champion and challenger:
                    diff = core.build_metric_diff_table(champion, challenger).rename(
                        columns={
                            "metric": "지표",
                            "champion": "Champion (홀드아웃)",
                            "challenger": "Challenger (홀드아웃)",
                            "delta": "변화",
                        }
                    )[["지표", "Champion (홀드아웃)", "Challenger (홀드아웃)", "변화"]]
                    st.dataframe(
                        diff,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            c: st.column_config.NumberColumn(format="%.4f")
                            for c in ("Champion (홀드아웃)", "Challenger (홀드아웃)", "변화")
                        },
                    )


def _diff(champion: dict[str, Any], challenger: dict[str, Any], key: str) -> float:
    try:
        return float(challenger.get(key)) - float(champion.get(key))
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------
# 탭 ④ 실시간 이상 탐지 테스트
# ---------------------------------------------------------------------------
def _render_prediction_result(result: dict[str, Any]) -> None:
    prob = float(result.get("anomaly_probability", 0.0))
    threshold = float(result.get("threshold", 0.5))
    is_anomaly = bool(result.get("is_anomaly", prob >= threshold))
    if is_anomaly:
        st.error(f"🚨 **이상(공격) 의심** — 이상 확률 {prob * 100:.1f}% ≥ 임계값 {threshold * 100:.1f}%")
    else:
        st.success(f"✅ **정상** — 이상 확률 {prob * 100:.1f}% < 임계값 {threshold * 100:.1f}%")
    cols = st.columns(3)
    cols[0].metric("이상 확률", f"{prob * 100:.2f}%")
    cols[1].metric("판정 임계값", f"{threshold * 100:.2f}%")
    cols[2].metric("판정", "이상(1)" if is_anomaly else "정상(0)")
    st.progress(min(max(prob, 0.0), 1.0), text=f"이상 확률 {prob * 100:.1f}% / 임계값 {threshold * 100:.1f}%")
    caption = f"모델: {_display_name(result.get('model_name'))}"
    if result.get("model_version"):
        caption += f" · 버전: {result['model_version']}"
    if result.get("is_autoencoder"):
        caption += " · 비지도 Autoencoder (정상 트래픽 재구성 오차 기반, 확률은 임계값 중심 보정)"
    st.caption(caption)


def render_simulator_tab() -> None:
    st.markdown("### 🧪 실시간 이상 탐지 테스트 — 주요 피처 조절 / 프리셋")
    st.caption(
        "모델을 직접 로드(`models/production/model.joblib` → 없으면 `best_model.joblib`)하거나 "
        "FastAPI 로 호출해 임의 트래픽 1건의 이상 확률과 판정을 즉시 확인합니다."
    )
    models_dir = core.get_models_dir()
    candidates = core.available_model_paths(models_dir)

    source = st.radio(
        "예측 소스",
        ["로컬 모델 (joblib)", "FastAPI 호출 (HTTP)"],
        horizontal=True,
        key="sim_source",
    )
    api_mode = source.startswith("FastAPI")

    artifact: dict[str, Any] | None = None
    artifact_label = ""
    model_version: str | None = None
    api_url = ""

    if not api_mode:
        if not candidates:
            st.error(
                "학습된 모델 아티팩트가 없습니다. 저장소 루트에서 먼저 아래 명령을 실행하세요.\n\n"
                "`python src/train.py` (또는 `python src/retrain_pipeline.py --fresh`)"
            )
            return
        path_by_str = {str(c["path"]): c for c in candidates}
        selected_path_str = st.selectbox(
            "사용할 로컬 모델",
            options=list(path_by_str.keys()),
            format_func=lambda p: path_by_str[p]["label"],
            key="sim_model_path",
        )
        selected_path = Path(selected_path_str)
        try:
            artifact = _load_artifact_cached(selected_path_str, selected_path.stat().st_mtime)
        except Exception as exc:  # noqa: BLE001
            st.error(f"모델 로드 실패: {type(exc).__name__}: {exc}")
            return
        meta = core.read_model_meta(selected_path)
        if meta:
            model_version = meta.get("version")
        artifact_label = path_by_str[selected_path_str]["label"]
        info = st.columns(4)
        info[0].metric("모델", _display_name(artifact.get("model_name")))
        info[1].metric("버전", str(model_version or "-"))
        info[2].metric("판정 임계값", _fmt(artifact.get("threshold"), 3))
        info[3].metric("학습 시각", str(artifact.get("trained_at", "-"))[:19].replace("T", " "))
        test_metrics = artifact.get("test_metrics") or {}
        if test_metrics:
            st.caption(
                f"KDDTest+ 지표 — F1 {_fmt(test_metrics.get('f1'))} · ROC-AUC {_fmt(test_metrics.get('roc_auc'))} · "
                f"PR-AUC {_fmt(test_metrics.get('pr_auc'))} · FPR {_fmt(test_metrics.get('fpr'))}"
            )
    else:
        default_url = os.getenv("NETGUARD_API_URL", "http://localhost:8000")
        api_url = st.text_input("FastAPI URL", value=default_url, key="sim_api_url")
        health = core.check_api_health(api_url)
        if health.get("ok"):
            st.success(
                f"FastAPI 연결 OK — 모델 {_display_name(health.get('model_name'))} "
                f"(버전 {health.get('model_version') or '-'})"
            )
        else:
            st.warning(
                "FastAPI 상태를 확인할 수 없습니다. "
                f"({health.get('error', 'unknown')}) — 서버 실행: `uvicorn src.app:app --port 8000`"
            )

    category_options = core.get_category_options(artifact)

    # ---- 프리셋 & 피처 입력 ------------------------------------------------
    preset_key = st.selectbox(
        "트래픽 프리셋 (정상 vs DoS/Probe/R2L 공격 샘플)",
        options=PRESET_ORDER,
        format_func=lambda k: PRESETS[k]["label"],
        key="sim_preset",
    )
    preset = PRESETS[preset_key]
    base_record: dict[str, Any] = preset["record"]
    st.caption(f"{preset['description']} · 공격 카테고리: **{preset['category']}**")

    if st.session_state.get("_applied_preset") != preset_key:
        for col, _ in CATEGORY_FIELDS:
            st.session_state[f"sim_{col}"] = str(base_record[col])
        for col, _ in COUNT_FIELDS:
            st.session_state[f"sim_{col}"] = int(base_record[col])
        for col, _ in RATE_FIELDS:
            st.session_state[f"sim_{col}"] = float(base_record[col])
        st.session_state["_applied_preset"] = preset_key

    st.markdown("##### 핵심 트래픽 피처 (Preset에서 출발해 자유롭게 조절)")
    c1, c2, c3 = st.columns(3)
    for idx, (col, label) in enumerate(CATEGORY_FIELDS):
        with (c1, c2, c3)[idx]:
            current_value = str(st.session_state.get(f"sim_{col}", base_record[col]))
            options = list(dict.fromkeys([*category_options.get(col, []), current_value]))
            st.selectbox(label, options=options, key=f"sim_{col}")

    n1, n2, n3 = st.columns(3)
    with n1:
        st.number_input(
            "src_bytes — 출발지→목적지 바이트",
            min_value=0,
            max_value=1_000_000_000,
            step=1,
            key="sim_src_bytes",
        )
    with n2:
        st.number_input(
            "dst_bytes — 목적지→출발지 바이트",
            min_value=0,
            max_value=1_000_000_000,
            step=1,
            key="sim_dst_bytes",
        )
    with n3:
        st.number_input(
            "duration — 연결 지속 시간(초)",
            min_value=0,
            max_value=1_000_000,
            step=1,
            key="sim_duration",
        )

    r1, r2, r3 = st.columns(3)
    with r1:
        st.slider("serror_rate — SYN 오류 비율", 0.0, 1.0, step=0.01, format="%.2f", key="sim_serror_rate")
    with r2:
        st.slider("rerror_rate — REJ 오류 비율", 0.0, 1.0, step=0.01, format="%.2f", key="sim_rerror_rate")
    with r3:
        st.slider("dst_host_diff_srv_rate — 다양한 서비스 비율", 0.0, 1.0, step=0.01, format="%.2f", key="sim_dst_host_diff_srv_rate")

    with st.expander("⚙️ 추가 트래픽 피처 조절 (count·srv_count·same_srv_rate 등)", expanded=False):
        extra_count = [f for f in COUNT_FIELDS if f[0] not in ("src_bytes", "dst_bytes", "duration")]
        extra_rate = [f for f in RATE_FIELDS if f[0] not in ("serror_rate", "rerror_rate", "dst_host_diff_srv_rate")]
        for start in range(0, len(extra_count), 2):
            chunk = extra_count[start : start + 2]
            cols = st.columns(2)
            for col_widget, (col, label) in zip(cols, chunk):
                with col_widget:
                    st.number_input(
                        label,
                        min_value=0,
                        max_value=1_000_000_000 if col.endswith("bytes") else 1_000_000,
                        step=1,
                        key=f"sim_{col}",
                    )
        for start in range(0, len(extra_rate), 2):
            chunk = extra_rate[start : start + 2]
            cols = st.columns(2)
            for col_widget, (col, label) in zip(cols, chunk):
                with col_widget:
                    st.slider(label, 0.0, 1.0, step=0.01, format="%.2f", key=f"sim_{col}")

    overrides: dict[str, Any] = {}
    for col, _ in CATEGORY_FIELDS:
        overrides[col] = st.session_state.get(f"sim_{col}", base_record[col])
    for col, _ in COUNT_FIELDS + RATE_FIELDS:
        overrides[col] = st.session_state.get(f"sim_{col}", base_record[col])
    record = core.build_record(base_record, overrides)

    if st.button("🔄 프리셋 값으로 초기화", key="sim_reset"):
        st.session_state.pop("_applied_preset", None)
        st.rerun()

    with st.expander("🔎 현재 입력 레코드 (41개 피처 JSON)", expanded=False):
        st.json(record)

    # ---- 추론 --------------------------------------------------------------
    st.markdown("#### 판정 결과")
    if api_mode:
        if st.button("🚀 FastAPI로 예측 요청", type="primary", key="sim_api_predict"):
            try:
                result = core.call_predict_api(api_url, record)
                st.session_state["sim_api_result"] = result
            except Exception as exc:  # noqa: BLE001
                st.session_state["sim_api_result"] = {
                    "error": f"{type(exc).__name__}: {exc}"
                }
        result = st.session_state.get("sim_api_result")
        if not result:
            st.info("FastAPI로 예측 요청을 누르면 결과가 표시됩니다.")
        elif "error" in result:
            st.error(
                f"FastAPI 호출 실패: {result['error']}\n\n"
                "FastAPI 서버가 실행 중인지 확인하세요: `uvicorn src.app:app --host 0.0.0.0 --port 8000`"
            )
        else:
            st.caption(f"요청: POST {api_url.rstrip('/')}/predict")
            _render_prediction_result(result)
    else:
        assert artifact is not None
        try:
            result = core.predict_record(artifact, record)
        except Exception as exc:  # noqa: BLE001
            st.error(f"추론 실패: {type(exc).__name__}: {exc}")
            return
        result["model_version"] = model_version
        _render_prediction_result(result)
        st.caption(f"예측 소스: 로컬 아티팩트 `{artifact_label}`")


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
def render_app() -> None:
    reports_dir = core.get_reports_dir()
    models_dir = core.get_models_dir()
    reports = core.load_reports(reports_dir)

    with st.sidebar:
        st.header("🛡️ NetGuard MLOps")
        st.caption("NSL-KDD 침입 탐지 MLOps 모니터링")
        st.markdown("**📁 데이터 소스**")
        st.code(f"reports: {reports_dir}\nmodels : {models_dir}", language=None)
        loaded = [k for k, v in reports.items() if v is not None]
        missing = [k for k, v in reports.items() if v is None]
        if loaded:
            st.write("불러온 리포트:", ", ".join(loaded))
        if missing:
            st.write("누락된 리포트:", ", ".join(f"`{core.REPORT_FILES[k]}`" for k in missing))
        if st.button("🔄 리포트 다시 불러오기", width="stretch", key="refresh_reports"):
            st.rerun()
        with st.expander("리포트 생성 명령", expanded=not loaded):
            st.code(
                "python src/train.py\npython src/drift_detector.py\npython src/retrain_pipeline.py --fresh",
                language="bash",
            )
            st.caption(
                "저장소 루트에서 실행하세요. 리포트가 없으면 각 탭에 안내가 표시됩니다. "
                "생성 후 **리포트 다시 불러오기**를 누르면 바로 반영됩니다."
            )
        st.divider()
        st.caption("Week 3 · Streamlit + Docker Compose + GitHub Actions CI")

    st.title("🛡️ NetGuard MLOps 모니터링 대시보드")
    st.caption(
        "NSL-KDD 침입 탐지 · 데이터 드리프트 감시 · 자동 재학습/모델 승격 · 실시간 이상 탐지 시뮬레이터"
    )

    tab_perf, tab_drift, tab_retrain, tab_sim = st.tabs(
        [
            "📊 모델 성능 비교",
            "📡 데이터 드리프트 감시",
            "🔄 자동 재학습 & 레지스트리",
            "🧪 실시간 이상 탐지 테스트",
        ]
    )

    with tab_perf:
        render_performance_tab(reports["metrics"], reports["feature_importance"])
    with tab_drift:
        render_drift_tab(reports["drift"])
    with tab_retrain:
        render_retraining_tab(reports["retraining"], reports["registry"])
    with tab_sim:
        render_simulator_tab()


if __name__ == "__main__":
    render_app()
