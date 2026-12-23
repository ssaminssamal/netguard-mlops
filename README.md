# 🛡️ NetGuard MLOps

[![CI](https://github.com/ssaminssamal/netguard-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/ssaminssamal/netguard-mlops/actions/workflows/ci.yml)

> **네트워크 침입 탐지(NSL-KDD) + 데이터 드리프트 감지 + 자동 재학습·모델 승격 파이프라인**
>
> 정통 정형 ML(5종) · PyTorch Autoencoder(Zero-day 이상탐지) · SHAP/Permutation Importance ·
> PSI/KS-Test 드리프트 감지 · Model Registry 기반 조건부 승격 · FastAPI 서빙 ·
> **Streamlit 모니터링 대시보드 · Docker Compose · GitHub Actions CI**

---

## 1. 한눈에 보기

| 구분 | 내용 |
|---|---|
| **도메인** | AIOps / 네트워크 침입 탐지 (IDS) |
| **데이터** | 공개 벤치마크 **NSL-KDD** (KDDTrain+ 125,973행 / KDDTest+ 22,544행, 41 피처) |
| **정형 ML** | Logistic Regression, Random Forest, HistGradientBoosting, **LightGBM**, **XGBoost** |
| **딥러닝** | **PyTorch Autoencoder** — 정상 트래픽만 학습하는 비지도 이상탐지 (Zero-day 대응) |
| **설명 가능성** | Permutation Importance(모델 무관, 원시 41피처 기준) + Tree **SHAP** (트리 모델 선정 시 자동) |
| **드리프트** | 수치형 **PSI + KS-Test**, 범주형 **PSI + 카이제곱** 검정 (41개 피처) |
| **MLOps** | 드리프트 임계 초과 → 자동 재학습 → **Champion/Challenger 홀드아웃 비교** → 조건 충족 시 `models/production/` 승격 |
| **서빙** | FastAPI `/health`, `/predict`, `/model-info` |
| **모니터링** | **Streamlit 대시보드** 4탭(성능 비교 · 드리프트 감시 · 재학습/레지스트리 · 실시간 이상 탐지 시뮬레이터) |
| **배포/CI** | **Dockerfile · docker compose**(`api` + `dashboard`) · **GitHub Actions CI**(Python 3.12, pytest) |
| **검증** | `pytest` **26개** 테스트 통과(파이프라인 16 + 대시보드 10), 전체 파이프라인 실측 결과 본문 수록 |

---

## 2. 문제 정의 — 왜 데이터 드리프트와 오탐 비용이 중요한가

### 2.1 AIOps 환경의 Concept Drift

보안 관제·AIOps 환경의 트래픽 분포는 정적이지 않다.

- 서비스 오픈/폐쇄, 신규 프로토콜·포트, 마이크로서비스 배포만으로도 정상 트래픽의 통계적 분포가 바뀐다.
- 공격자도 새로운 공격 유형(NSL-KDD KDDTest+ 에는 학습 시 보지 못한 **17종의 미지 공격**이 포함)을 계속 만든다.
- 그 결과, 학습 시점의 검증셋에서는 F1 0.999 를 기록한 모델도 **신규 분포(KDDTest+)에서는 F1 0.78 수준으로 급락**한다. (본 저장소 실측, 5장 참고)
- 분포 변화를 감지하지 못한 채 운영을 계속하면 모델은 조용히 성능이 열화(silent degradation)된다.

### 2.2 오탐(False Positive)과 미탐(False Negative)의 비대칭 비용

| 오류 유형 | 운영 영향 |
|---|---|
| **오탐(FP)** — 정상 트래픽을 공격으로 경보 | 관제 인력의 알림 피로(alert fatigue), 불필요한 차단·격리, 서비스 지연. 경보 1건당 수십 분의 트리아지 비용이 발생하며, 오탐이 누적되면 진짜 경보까지 무시하게 된다. |
| **미탐(FN)** — 공격을 놓침 | 침해 확산, 데이터 유출, 서비스 중단. 비용이 훨씬 크지만 모델을 아무리 민감하게 만들어도 미탐은 0이 될 수 없다. |

따라서 이 프로젝트는 단순 정확도(Accuracy)가 아니라 **불균형 클래스에서의 F1, ROC-AUC, PR-AUC, 그리고 운영 비용을 직접 반영하는 FPR(False Positive Rate)** 을 함께 보고하고, **모델별 임계값(threshold)을 검증셋에서 F1 최대화·FPR 최소화 기준으로 보정**한다.
또한 **SHAP/Permutation Importance** 로 "왜 이 연결을 공격으로 판단했는지"를 제시해 관제 요원의 검증 비용을 낮춘다.

### 2.3 그래서 이 프로젝트가 하는 일

1. **강한 베이스라인**: 정형 ML 5종 + 비지도 딥러닝 Autoencoder 를 같은 검증 프로토콜로 비교한다.
2. **설명 가능성**: 어떤 피처가 탐지에 기여했는지 원인 분석 산출물을 만든다.
3. **드리프트 감지**: 기준 분포 대비 신규 배치의 PSI/KS/카이제곱을 계산해 자동으로 재학습 트리거를 만든다.
4. **자동 재학습 + 승격 게이트**: 재학습한 챌린저가 홀드아웃에서 챔피언보다 확실히 좋을 때만 운영 모델로 승격하고, 모든 판단을 로그·레지스트리로 남긴다.
5. **서빙**: FastAPI 로 즉시 추론 API 를 제공한다.

---

## 3. 전체 아키텍처

```mermaid
flowchart TB
    subgraph DATA["① 데이터 수집 · 전처리 (src/data_pipeline.py)"]
        A["NSL-KDD 자동 다운로드 · 캐싱<br/>KDDTrain+ 125,973 / KDDTest+ 22,544"] --> B["라벨 정규화<br/>label(0/1) · attack_type · attack_category"]
        B --> C["TrafficPreprocessor<br/>log1p(왜곡 수치) + 원-핫(protocol·service·flag)<br/>→ 121차원 수치 행렬"]
        C --> D["학습 80% / 검증 20% 층화 분리<br/>(seed 고정, 전처리기는 학습셋에만 fit)"]
    end

    subgraph TRAIN["② 모델 학습 · 비교 (src/train.py, src/deep_model.py)"]
        E1["정형 ML 5종<br/>LogisticRegression · RandomForest<br/>HistGradientBoosting · LightGBM · XGBoost"]
        E2["PyTorch Autoencoder<br/>정상 트래픽만 학습 → 재구성 오차 기반<br/>비지도 이상탐지 (Zero-day 대응)"]
        D --> E1
        D --> E2
        E1 --> F["검증셋 임계값 튜닝 →<br/>F1 · ROC-AUC · PR-AUC · FPR 비교"]
        E2 --> F
        F --> G["최고 모델 선정<br/>models/best_model.joblib<br/>reports/metrics.json"]
    end

    subgraph EXPLAIN["③ 원인 피처 설명"]
        G --> H["Permutation Importance (원시 41피처, F1 감소량)<br/>+ Tree SHAP (RF/LightGBM/XGB 선정 시)<br/>→ reports/feature_importance.json"]
    end

    subgraph MON["④ 드리프트 감지 (src/drift_detector.py)"]
        I["신규 모니터링 배치"] --> J["수치형 38개: PSI + KS-Test<br/>범주형 3개: PSI + 카이제곱"]
        K["기준 분포 스냅샷"] --> J
        J --> L{"overall_drift?<br/>드리프트 피처 ≥ 10%<br/>또는 PSI ≥ 0.25"}
    end

    subgraph RETRAIN["⑤ 자동 재학습 · 승격 (src/retrain_pipeline.py)"]
        L -- "아니오" --> M["no_action<br/>(운영 모델 유지, 로그 기록)"]
        L -- "예" --> N["라벨 도착 시뮬레이션<br/>재학습 55% / 임계값 보정 15% / 홀드아웃 30%"]
        N --> O["Challenger 재학습<br/>기준 학습데이터 + 신규 라벨 데이터"]
        O --> P{"승격 게이트<br/>F1 개선 ≥ 0.01<br/>그리고 FPR 악화 ≤ 0.01"}
        P -- "통과" --> Q["register v{N} → models/production/ 승격<br/>기준 분포 갱신"]
        P -- "미달" --> R["retrain_rejected<br/>(챔피언 유지, 사유 기록)"]
    end

    subgraph SERVE["⑥ 서빙 (src/app.py)"]
        Q --> S["models/production/model.joblib"]
        G --> T["models/best_model.joblib"]
        S --> U["FastAPI<br/>GET /health · POST /predict · GET /model-info"]
        T --> U
    end

    U -. "예측 로그·신규 트래픽" .-> I
    Q --> K
```

**실제 코드 매핑**

| 아키텍처 단계 | 구현 파일 | 주요 산출물 |
|---|---|---|
| ① 수집·전처리 | `src/data_pipeline.py` | NSL-KDD 캐시, `TrafficPreprocessor` |
| ② 학습·비교 | `src/train.py`, `src/deep_model.py` | `models/best_model.joblib`, `models/autoencoder.joblib`, `reports/metrics.json` |
| ③ 설명 | `src/train.py` (`compute_permutation_importance`, `compute_shap_importance`) | `reports/feature_importance.json` |
| ④ 드리프트 | `src/drift_detector.py` | `reports/drift_demo.json` |
| ⑤ 재학습·승격 | `src/retrain_pipeline.py` | `models/registry/v*/`, `models/production/`, `reports/retraining_log.json`, `reports/registry.json` |
| ⑥ 서빙 | `src/app.py` | FastAPI 3개 엔드포인트 |
| 대용량 GPU 학습 | `notebooks/colab_gpu_training.ipynb` | Colab GPU용 학습·시각화 노트북 |

---

## 4. 데이터셋 — NSL-KDD

- **출처**: Canadian Institute for Cybersecurity, NSL-KDD (KDD'99 데이터셋의 중복 레코드 제거·개선판, Tavallaee et al., 2009)
- **미러**: <https://github.com/defcom17/NSL_KDD> (`KDDTrain+.txt`, `KDDTest+.txt`)
- **로더**: `src/data_pipeline.py` 의 `download_nsl_kdd()` / `load_nsl_kdd()` 가 최초 실행 시 자동 다운로드 후 `data/raw/nsl_kdd/` 에 캐싱한다. 테스트·경량 실행용 **층화 샘플링 옵션(`n_rows`)** 을 지원한다.

| 구분 | 행 수 | 정상 | 공격 | 비고 |
|---|---:|---:|---:|---|
| `KDDTrain+` | 125,973 | 67,343 (53.5%) | 58,630 (46.5%) | 공격 22종 |
| `KDDTest+` | 22,544 | 9,711 (43.1%) | 12,833 (56.9%) | **학습에 없는 미지 공격 17종 포함** |

**피처 구성 (41개)**

- **수치형 38개**: `duration`, `src_bytes`, `dst_bytes`, `count`, `serror_rate`, `dst_host_serror_rate` 등 연결 통계·호스트 통계
- **범주형 3개**: `protocol_type`(tcp/udp/icmp), `service`(http, private, ftp_data … 약 70종), `flag`(SF, S0, REJ … 11종)

**파생 라벨**

- `label`: 정상 0 / 공격 1 (이진 분류 타깃)
- `attack_type`: 원시 공격명 (`neptune`, `satan`, `guess_passwd` …)
- `attack_category`: `Normal`, `DoS`, `Probe`, `R2L`, `U2R` (표준 4분류 매핑)

**전처리 (`TrafficPreprocessor`)**

- 왜곡이 큰 수치형(`duration`, `src_bytes`, `dst_bytes`, `hot`, `count` 등 12개)은 `log1p` 변환, 음수는 0으로 클리핑
- 범주형 3개는 학습셋 기준 원-핫 인코딩(학습 시 보지 못한 범주는 모두 0 → 서빙 시 예외 없음)
- 결과: **121차원** 수치 행렬 (38 수치 + 83 원-핫)
- 전처리기는 `joblib` 아티팩트에 함께 저장되어 학습·서빙 간 스키마가 항상 일치

---

## 5. 모델 & 실험 결과 (전체 데이터 실측)

실행: `python src/train.py` (Python 3.12, 4 vCPU, 총 **29.9초**, seed 42)

- 분리: `KDDTrain+` → train 100,778 / validation 25,195 (라벨 층화) · held-out test = 공식 `KDDTest+` 22,544
- 임계값: 모델별 validation F1 최대화(동률 시 FPR 최소) 임계값을 사용
- Autoencoder: 정상 트래픽 약 5.4만 행만으로 학습(입력 121 → 64 → 32 → latent 16 → 대칭 복원), 검증셋 재구성 오차의 F1 최적 임계값으로 판정

| 모델 | Val F1 | Val ROC-AUC | Val PR-AUC | Val FPR | **Test F1** | Test FPR | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9840 | 0.9980 | 0.9982 | 0.0081 | 0.7310 | 0.0743 | 0.615 |
| Random Forest | 0.9982 | 1.0000 | 1.0000 | 0.0009 | 0.7617 | 0.0277 | 0.470 |
| **HistGradientBoosting** ★ | **0.9994** | 1.0000 | 1.0000 | **0.0004** | 0.7764 | 0.0279 | 0.605 |
| LightGBM | 0.9994 | 1.0000 | 1.0000 | 0.0004 | 0.7719 | 0.0282 | 0.335 |
| XGBoost | 0.9994 | 1.0000 | 1.0000 | 0.0007 | **0.8036** | 0.0282 | 0.320 |
| **Autoencoder (PyTorch, 25 epochs)** | 0.9482 | 0.9837 | 0.9665 | 0.0650 | **0.9074** | 0.0998 | score 0.2471 |

> ★ validation F1 기준 최고 모델 = **HistGradientBoosting** (`models/best_model.joblib`).
> Tie-break: validation F1 동률(0.9994) 시 FPR 이 가장 낮은 모델 선택.

### 5.1 해석 포인트 — 지도학습의 한계와 Autoencoder의 가치

- **동일 분포(validation)**: 지도학습 5종 모두 F1 ≥ 0.984, 트리 계열은 0.998~0.999. NSL-KDD 학습 분포 안에서는 사실상 포화 성능이다.
- **미지 공격 분포(KDDTest+)**: 지도학습 모델은 F1 0.73~0.80 으로 하락하고 미탐(FN)이 4,000~5,000건 수준으로 급증한다. 학습 때 본 공격 패턴이 아니면 결정 경계 밖으로 밀려나기 때문이다.
- **Autoencoder**: validation F1 은 0.948 로 지도학습보다 낮지만, **KDDTest+ F1 0.9074** 로 미지 공격에서 가장 강한 일반화를 보인다. 정상 트래픽의 재구성 분포만 배웠기 때문에 "본 적 없는 이탈"을 탐지할 수 있다. 대신 FPR(0.0998)이 지도학습(0.028)보다 높아 오탐 비용과 트레이드오프가 존재한다.
- **운영 시사점**: 두 접근을 **앙상블(지도 확률 + Autoencoder 재구성 오차)** 하거나, Autoencoder 를 의심 구간 1차 필터로 두고 지도 모델로 정밀 판정하는 2단 구조가 현실적이다. (Improvement 항목)

### 5.2 원인 피처 설명 (`reports/feature_importance.json`)

HistGradientBoosting 기준 원시 41피처 Permutation Importance (validation 2,000행, F1 감소량, 2회 반복):

| 순위 | 피처 | F1 감소량(평균) | 해석 |
|---:|---|---:|---|
| 1 | `src_bytes` | 0.0844 | 출발지→목적지 전송량: 대용량 유출·스캔 판별의 핵심 |
| 2 | `service` | 0.0107 | 대상 서비스: 비정상 서비스 조합 탐지 |
| 3 | `hot` | 0.0073 | 권한 상승·접근 시도 관련 지표 |
| 4 | `dst_host_same_src_port_rate` | 0.0062 | 동일 출발 포트 반복 비율 (스캔 패턴) |
| 5 | `dst_host_diff_srv_rate` | 0.0027 | 목적지 호스트의 다양한 서비스 접근 비율 (스캔) |
| 6 | `dst_bytes` | 0.0021 | 응답 데이터량 |
| 7 | `duration` | 0.0021 | 연결 지속 시간 |

- `compute_shap_importance()` 는 최고 모델이 **RandomForest / LightGBM / XGBoost** 일 때 `shap.TreeExplainer` 로 `shap` 섹션을 자동 생성한다. (HistGradientBoosting 은 TreeExplainer 미지원으로 Permutation Importance 단독)
- **SHAP·Permutation 모두 공격 판정 근거를 피처 단위로 제시**해, 오탐 시 어떤 필드가 판단을 흔들었는지 역추적할 수 있다.

---

## 6. 드리프트 감지 + 자동 재학습/승격 실측

### 6.1 드리프트 감지기 규칙 (`src/drift_detector.py`)

| 피처 유형 | 통계량 | 드리프트 판정 |
|---|---|---|
| 수치형 38개 | **PSI** (기준 분위수 10구간) + **KS-Test** | `PSI ≥ 0.20` **또는** `(KS p < 0.05 그리고 (KS statistic ≥ 0.10 또는 PSI ≥ 0.10))` |
| 범주형 3개 | **범주형 PSI** (기준 비중 1% 미만 희소 범주는 `__OTHER__` 로 풀링) + **카이제곱 동질성 검정** | `PSI ≥ 0.20` **또는** `(chi2 p < 0.05 그리고 PSI ≥ 0.10)` |
| 배치 전체 | 드리프트 피처 비율 | **`drifted_ratio ≥ 10%` 또는 `PSI ≥ 0.25` 인 강한 피처 존재** → `overall_drift = True` |

- **희소 범주 풀링**: `service`(66종)처럼 고카디널리티 범주형은 소표본에서 PSI 가 폭등(0.53 → 실제 무변화인데 유의)하는 문제가 있어, 기준 비중 1% 미만·신규 범주를 `__OTHER__` 로 합산한다. 풀링 후 동일 분포 배치 PSI 는 0.000~0.036 수준으로 안정화된다.
- **대용량 데이터의 KS 과탐 방지**: n 이 수십만이면 KS p-value 는 미세한 차이에도 0에 가까워진다. 그래서 KS 유의성만으로 판정하지 않고 **PSI(실효 크기) 또는 KS statistic(≥0.10)** 을 함께 요구한다.

**데모 실행 결과** (`python src/drift_detector.py`, `reports/drift_demo.json`)

| 비교 | reference → current | PSI 상위 피처 | 드리프트 | overall_drift |
|---|---|---|---|---|
| 동일 분포 (KDDTrain+ 절반/절반) | 62,986 → 62,987 | service 0.0003, count 0.0003 … | **0 / 41 (0.0%)** | **False** |
| 실제 분포 변화 (KDDTrain+ → KDDTest+) | 62,986 → 22,544 | **flag 0.3066**, **serror_rate 0.1951**, **service 0.1800**, dst_host_serror_rate 0.1638, dst_host_srv_serror_rate 0.1461 | **14 / 41 (34.15%)** | **True** |

- `KDDTest+` 는 **flag 분포(PSI 0.3066, chi2 p≈0)**, **service 분포(PSI 0.1800, chi2 p≈0)**, **SYN/REJ 오류율 계열(serror_rate, rerror_rate 패밀리)** 이 유의하게 이동했다.
- 함께 드리프트로 잡힌 피처: `dst_bytes`, `serror_rate`, `srv_serror_rate`, `rerror_rate`, `srv_rerror_rate`, `dst_host_srv_count`, `dst_host_same_srv_rate`, `dst_host_diff_srv_rate`, `dst_host_serror_rate`, `dst_host_srv_serror_rate`, `dst_host_rerror_rate`, `dst_host_srv_rerror_rate`, `service`, `flag`

### 6.2 자동 재학습·승격 파이프라인 (`src/retrain_pipeline.py`)

- `python src/retrain_pipeline.py --fresh` 실행 결과 (NSL-KDD 전체, HistGradientBoosting 챌린저, 총 **9.1초**)
- 모니터링 배치 시뮬레이션: `batch_0` = KDDTrain+ 홀드아웃(동일 분포) 3,000행, `batch_1`/`batch_2` = 공식 KDDTest+ 를 시간순 분할한 11,272행씩

| 단계 | 배치 | 드리프트 | 조치 | 챔피언 F1 / FPR (홀드아웃) | 챌린저 F1 / FPR (홀드아웃) | 결과 |
|---|---|---|---|---|---|---|
| 초기 | — | — | 운영 모델 없음 → 초기 학습 | — | — | **v1 등록·승격** (train 85,661 / val 21,416) |
| 1 | `batch_0` (동일 분포 3,000행) | False (0/41) | `no_action` | — | — | v1 유지 |
| 2 | `batch_1` (KDDTest+ 1/2, 11,272행) | **True (15/41, 36.59%, top PSI flag 0.3154)** | 재학습 실행 | 0.8107 / 0.0234 | **0.9827 / 0.0103** (+0.1720 F1, FPR −0.0131) | **승격 게이트 통과 → v2 승격** |
| 3 | `batch_2` (KDDTest+ 2/2, 11,272행) | False (0/41, 기준 분포가 v2 학습 분포로 갱신됨) | `no_action` | — | — | v2 유지 |

**승격 게이트 (`should_promote`)**

```
promote  ⇔  challenger.F1  ≥ champion.F1 + min_f1_delta(0.01)
        AND challenger.FPR ≤ champion.FPR + max_fpr_increase(0.01)
```

- 같은 홀드아웃(신규 배치의 30%, 라벨 도착을 시뮬레이션)에서 **챔피언과 챌린저를 동일 조건으로 비교**한다.
- F1 이 조금 오르더라도 FPR 이 악화되면 승격하지 않는다 (오탐 비용 반영).
- 승격 시 `models/registry/v{N}/` 에 모델·메타를 보관하고, `models/production/` 으로 복사하며, `models/production/history.jsonl` 에 이력을 append 한다.
- **기준 분포 갱신**: v2 승격 후 모니터링 기준 스냅샷을 새 트래픽 분포로 교체하므로, 같은 분포의 다음 배치(`batch_2`)는 불필요한 재학습을 유발하지 않는다.
- 모든 단계는 `reports/retraining_log.json`(드리프트 상세, 전·후 지표, 사유)과 `reports/registry.json`(버전 목록·현재 운영 버전)으로 추적한다.

---

## 7. 프로젝트 구조

```text
netguard-mlops/
├── README.md
├── requirements.txt
├── pytest.ini
├── .gitignore
├── Dockerfile                 # FastAPI/Streamlit 공용 이미지 (CPU PyTorch, 비루트 실행)
├── docker-compose.yml         # api(:8000) + dashboard(:8501) + 공용 volume
├── docker-entrypoint.sh       # NETGUARD_BOOTSTRAP=1 시 학습 산출물 자동 생성
├── .dockerignore
├── .github/
│   └── workflows/ci.yml       # GitHub Actions CI (Python 3.12, pytest, 데이터 캐시·재시도)
├── dashboard/
│   ├── __init__.py
│   ├── core.py                # 리포트 로더·집계·로컬 예측·FastAPI 호출 (UI와 분리, 단위 테스트 대상)
│   ├── presets.py             # 정상 / DoS / Probe / R2L 트래픽 프리셋(실제 NSL-KDD 레코드)
│   └── app.py                 # Streamlit 4탭 모니터링 대시보드
├── docs/
│   └── dashboard-preview.png  # 대시보드 스크린샷
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py      # NSL-KDD 다운로드·캐싱·라벨 정규화·TrafficPreprocessor·분리
│   ├── deep_model.py         # PyTorch Autoencoder 이상탐지기 (sklearn 호환 래퍼)
│   ├── train.py              # 정형 ML 5종 + Autoencoder 학습·비교·피처 중요도·아티팩트 저장
│   ├── drift_detector.py     # PSI + KS-Test + 범주형 카이제곱 드리프트 감지
│   ├── retrain_pipeline.py   # 드리프트 기반 자동 재학습 → Champion/Challenger → 승격
│   └── app.py                # FastAPI /health, /predict, /model-info
├── tests/
│   ├── conftest.py            # 테스트 스레드 제한(메모리/스레드 상한 컨테이너 대응)
│   ├── test_pipeline.py       # 데이터·학습·AE·드리프트·재학습·API 통합 테스트 (16개)
│   └── test_dashboard.py      # 대시보드 core 단위 테스트 + Streamlit AppTest 렌더링 (10개)
├── notebooks/
│   └── colab_gpu_training.ipynb  # Colab GPU 대용량 학습 노트북
├── models/                   # (gitignore) best_model.joblib, autoencoder.joblib,
│                             #   production/, registry/v*/
├── reports/                  # (gitignore) metrics.json, feature_importance.json,
│                             #   drift_demo.json, retraining_log.json, registry.json
└── data/                     # (gitignore) raw/nsl_kdd/*.txt, processed/
```

---

## 8. 빠른 시작

### 8.1 설치

```bash
git clone https://github.com/ssaminssamal/netguard-mlops.git
cd netguard-mlops

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# CPU 환경에서 PyTorch 를 가볍게 받으려면:
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 8.2 전체 파이프라인 실행

```bash
# 1) 데이터 다운로드 및 로드 확인 (최초 1회 자동, data/raw/nsl_kdd 에 캐시)
python src/data_pipeline.py

# 2) 모델 학습·비교 (정형 ML 5종 + PyTorch Autoencoder + 피처 중요도)
python src/train.py
#    경량 실행: python src/train.py --n-rows 20000 --epochs 10

# 3) 드리프트 감지 데모 (동일 분포 vs KDDTest+ 실제 변화)
python src/drift_detector.py

# 4) 드리프트 기반 자동 재학습·승격 데모 (v1 → v2)
python src/retrain_pipeline.py --fresh
python src/retrain_pipeline.py --status        # 현재 운영 모델 메타 확인

# 5) FastAPI 서빙
uvicorn src.app:app --host 0.0.0.0 --port 8000
#    운영 승격 모델을 서빙하려면:
#    NETGUARD_MODEL_PATH=models/production/model.joblib uvicorn src.app:app --port 8000

# 6) Streamlit 모니터링 대시보드
streamlit run dashboard/app.py      # http://localhost:8501

# 7) Docker Compose (API :8000 + 대시보드 :8501 동시 기동)
docker compose up --build

# 8) 테스트
pytest                              # 26개 (파이프라인 16 + 대시보드 10)
```

### 8.3 CLI 옵션 요약

| 스크립트 | 주요 옵션 |
|---|---|
| `src/data_pipeline.py` | `--download-only`, `--n-rows N`, `--seed S` |
| `src/train.py` | `--n-rows N`, `--seed S`, `--epochs E`, `--no-deep`, `--no-importance`, `--model-dir`, `--report-dir` |
| `src/drift_detector.py` | `--reference-csv`, `--current-csv`, `--n-rows N`, `--seed S`, `--report PATH`, `--no-report` |
| `src/retrain_pipeline.py` | `--n-rows N`, `--seed S`, `--batches K`, `--model-name NAME`, `--min-f1-delta`, `--max-fpr-increase`, `--fresh`, `--status`, `--models-dir`, `--reports-dir` |

---

## 9. API 문서 (FastAPI)

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/health` | 서비스·모델 로드 상태 (`status`, `model_loaded`, `model_name`, `model_version`) |
| POST | `/predict` | NSL-KDD 41피처 레코드 1건 → `prediction`(0/1), `is_anomaly`, `anomaly_probability`, `threshold`, `model_name`, `model_version` |
| GET | `/model-info` | 운영 모델 메타(임계값, 학습 시각, 검증/테스트 지표, 피처 스키마, 사용 가능 모델 목록) |

Swagger UI: `http://localhost:8000/docs`

```bash
curl -s http://localhost:8000/health

curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "duration": 0, "protocol_type": "tcp", "service": "ftp_data", "flag": "SF",
    "src_bytes": 491, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
    "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
    "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
    "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
    "is_host_login": 0, "is_guest_login": 0, "count": 2, "srv_count": 2,
    "serror_rate": 0.0, "srv_serror_rate": 0.0, "rerror_rate": 0.0,
    "srv_rerror_rate": 0.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
    "srv_diff_host_rate": 0.0, "dst_host_count": 150, "dst_host_srv_count": 25,
    "dst_host_same_srv_rate": 0.17, "dst_host_diff_srv_rate": 0.03,
    "dst_host_same_src_port_rate": 0.17, "dst_host_srv_diff_host_rate": 0.0,
    "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
    "dst_host_rerror_rate": 0.05, "dst_host_srv_rerror_rate": 0.0
  }'

curl -s http://localhost:8000/model-info
```

- 모델 파일이 없으면 `/predict`·`/model-info` 는 **503**, `/health` 는 `status="degraded"` 를 반환한다.
- 환경변수: `NETGUARD_MODEL_PATH` (기본 `models/best_model.joblib`), `NETGUARD_METRICS_PATH` (기본 `reports/metrics.json`).
- 요청 검증: 범주형은 문자열, 비율(rate) 피처는 0~1 범위를 Pydantic 이 강제한다(위반 시 422).

---

## 10. Week 3 — 실시간 모니터링 대시보드 · Docker · GitHub Actions CI

### 10.1 Streamlit 모니터링 대시보드 (`dashboard/app.py`)

![NetGuard 대시보드 미리보기](docs/dashboard-preview.png)

`reports/` 의 5개 JSON 리포트를 읽어 4개 탭으로 시각화한다. 리포트가 아직 없으면 각 탭에서 생성 명령(`python src/train.py` 등)을 안내하고, 사이드바의 **🔄 리포트 다시 불러오기**로 재실행한다.

| 탭 | 내용 | 입력 리포트 |
|---|---|---|
| ① **모델 성능 비교** | Val vs Test F1 / ROC-AUC / PR-AUC / FPR 비교 표 + 2×2 그룹 막대 차트, KDDTest+ F1-FPR 트레이드오프 산점도(지도학습 급락 vs Autoencoder F1 0.9074·FPR 0.0998), Permutation Importance Top 15 차트 | `metrics.json`, `feature_importance.json` |
| ② **데이터 드리프트 감시** | 동일 분포 배치(안정) vs KDDTest+ 배치(드리프트) 경보 배지(`overall_drift`), 피처별 PSI Top 20(0.1/0.2/0.25 임계선), 수치형 KS-Test Statistic 차트, 드리프트 상세 표 | `drift_demo.json` |
| ③ **자동 재학습 & 모델 레지스트리** | `v1 → v2` 승격 이력 표, Champion vs Challenger 홀드아웃 비교 카드·변화량 표, 배치별 재학습 파이프라인 단계(드리프트·조치·승격 사유) | `registry.json`, `retraining_log.json` |
| ④ **실시간 이상 탐지 테스트** | `models/production/model.joblib` → 없으면 `best_model.joblib` 을 직접 로드(또는 FastAPI URL 호출). 정상·DoS(Neptune)·Probe(Satan)·R2L(Guess password) 프리셋 또는 `src_bytes`, `dst_bytes`, `duration`, `serror_rate`, `rerror_rate`, `service`, `flag` 등 주요 피처를 조절하면 즉시 이상 확률·판정·임계값 표시 | 모델 아티팩트 + (선택) FastAPI |

실행:

```bash
# 리포트·모델이 없으면 먼저 생성
python src/train.py
python src/drift_detector.py
python src/retrain_pipeline.py --fresh

streamlit run dashboard/app.py     # http://localhost:8501
```

- 로직(`dashboard/core.py`)과 UI(`dashboard/app.py`)를 분리해 **Streamlit AppTest** 로 헤드리스 렌더링·프리셋 전환·모델 로드까지 테스트한다(`tests/test_dashboard.py` 10개).
- 실측 프리셋 판정(운영 v2 모델): 정상 HTTP **0.0% → 정상**, DoS Neptune **100.0% → 이상**, Probe Satan **100.0% → 이상**, R2L Guess password **99.4% → 이상**.
- 대시보드 스크린샷: `downloads/netguard-dashboard-preview.png` (탭 ① 성능 비교), `docs/dashboard-preview.png`

### 10.2 Docker & Docker Compose (`Dockerfile`, `docker-compose.yml`)

- `api` 서비스: `uvicorn src.app:app --host 0.0.0.0 --port 8000` (+ `/health` 헬스체크)
- `dashboard` 서비스: `streamlit run dashboard/app.py --server.address=0.0.0.0 --server.port=8501`, `api` 가 healthy 가 된 뒤 기동
- 공용 named volume(`netguard-models`, `netguard-reports`)으로 모델·리포트 공유
- 새 클론처럼 `models/`, `reports/` 가 없는 빌드 컨텍스트에서는 `NETGUARD_BOOTSTRAP=1` 인 `api` 엔트리포인트(`docker-entrypoint.sh`)가 **데이터 다운로드 → 학습 → 드리프트 → 자동 재학습** 을 자동 실행해 산출물을 만든다.
- PyTorch 는 CPU 전용 휠을 먼저 설치해 이미지 크기를 줄이고, 비루트 사용자(`netguard`)로 실행한다.

```bash
docker compose up --build        # API http://localhost:8000/docs · 대시보드 http://localhost:8501
docker compose down              # volume 유지 (초기화: docker compose down -v)
```

### 10.3 GitHub Actions CI (`.github/workflows/ci.yml`)

- `push` / `pull_request`(main) 및 수동 실행(`workflow_dispatch`) 시 **Python 3.12** 환경에서 의존성 설치 후 `pytest` 실행
- `actions/cache` 로 NSL-KDD 원시 데이터(`data/raw/nsl_kdd`) 캐시, 다운로드 실패 시 3회 재시도
- CPU PyTorch 인덱스 장애 시 기본 PyPI 로 폴백
- 테스트 안정성: `tests/conftest.py` 에서 BLAS/OpenMP/joblib 스레드를 1로 제한해 메모리·스레드 상한이 빡빡한 컨테이너에서도 통과. `src/data_pipeline.py` 는 pandas 3.1 의 병렬 CSV 읽기가 `MemoryError` 로 실패하면 `mode.max_threads=1`(또는 청크 읽기)로 자동 폴백한다.
- 대시보드 렌더링은 `streamlit.testing.v1.AppTest` 로, 실제 브라우저 없이 4개 탭·프리셋 전환·모델 로드 경로를 검증한다.
- 의존성: `streamlit==1.69.0`, `altair==6.4.0` 을 `requirements.txt` 에 고정(pandas 3.1.2 / numpy 2.5.4 호환 — 기존 streamlit 1.45.1 충돌 경고 해소).

---

## 11. Colab GPU 대용량 학습

`notebooks/colab_gpu_training.ipynb` 를 Colab(GPU 런타임)에서 열면 다음을 수행한다.

1. 저장소 클론 + 의존성 설치 (Colab 기본 PyTorch 유지)
2. Google Drive 마운트(선택) 및 NSL-KDD 다운로드
3. 정형 ML 베이스라인 비교 (LightGBM / XGBoost / HistGradientBoosting)
4. **PyTorch Autoencoder 를 GPU(`device="cuda"`)에서 정상 트래픽 전체(67,343행)로 학습**
   - 더 넓은 구조(128→64→latent 32), 50 epochs, BatchSize 1024
5. 재구성 오차 분포 시각화(정상 vs 공격, 임계값), 검증/테스트 F1·ROC-AUC·FPR 산출
6. Permutation Importance / SHAP 상위 피처 시각화
7. `reports/metrics.json`, `models/autoencoder.joblib`, `models/best_model.joblib` 를 Drive/로컬로 저장

---

## 12. 3주 완성 로드맵

| 주차 | 목표 | 세부 내용 | 상태 |
|---|---|---|---|
| **Week 1** | 데이터·모델 베이스라인 | NSL-KDD 자동 다운로드/전처리, 정형 ML 5종 비교, PyTorch Autoencoder, F1/ROC-AUC/PR-AUC/FPR, SHAP·Permutation Importance, FastAPI 3 엔드포인트, pytest, Colab GPU 노트북 | ✅ 완료 (본 저장소) |
| **Week 2** | 드리프트 감지·자동 재학습 | PSI/KS/카이제곱 드리프트 감지기, 희소 범주 풀링, 드리프트 임계 기반 재학습 트리거, Champion/Challenger 홀드아웃 비교, Model Registry 승격 게이트, 승격 이력·로그 | ✅ 완료 (본 저장소) |
| **Week 3** | 운영 자동화·모니터링 | **Streamlit 모니터링 대시보드(4탭) · Dockerfile/docker-compose(api+dashboard) · GitHub Actions CI(pytest + 데이터 캐시·재시도)** ✅ 완료 (본 저장소) · Roadmap: MLflow 실험추적, 스케줄링(Airflow/Prefect/cron), Prometheus/Grafana + Slack 알림, API 인증·rate limit, Locust 부하 테스트, 클라우드 배포 | ✅ 핵심 완료 (나머지 🚧 로드맵) |

---

## 13. 설계 판단 & 트레이드오프

| 결정 | 이유 |
|---|---|
| **합성 데이터 대신 실제 벤치마크 NSL-KDD** | 취업 포트폴리오에서 실데이터 검증이 신뢰도를 좌우. 미지 공격 17종이 포함된 공식 KDDTest+ 로 "분포 이동 시 성능 하락 → 드리프트 감지 → 재학습" 스토리를 실제 수치로 재현 |
| **전처리기는 학습셋에만 fit** | 검증·테스트 누수(leakage) 방지. 아티팩트에 전처리기를 함께 저장해 서빙과 학습의 스키마 불일치 차단 |
| **임계값을 모델별로 검증셋에서 F1 최대화** | 클래스 불균형(46.5% 공격)과 오탐 비용을 반영. 기본 0.5 컷보다 운영 목표에 맞는 의사결정 가능 |
| **Autoencoder 는 정상 트래픽만으로 학습** | 라벨이 없는 신규 공격(Zero-day)을 "정상 재구성 오차 이탈"로 탐지. KDDTest+ 에서 지도학습 대비 F1 +0.10~0.17 우위 |
| **드리프트 판정에 PSI + KS 결합** | 대용량에서 KS 단독은 과탐, PSI 단독은 분포 모양 변화에 둔감. 실효 크기 + 통계적 유의성 동시 요구 |
| **범주형 희소 범주 풀링(1%)** | 고카디널리티 `service` 의 소표본 PSI 폭등(무변화 배치 PSI 0.53 → 0.036) 해결 |
| **승격은 홀드아웃 F1·FPR 게이트로만** | 재학습이 항상 좋다는 보장이 없음. 오탐 악화 시 승격 거절, 이력은 registry/log 에 보존 |
| **미학습 카테고리 → all-zero 인코딩** | 운영 중 처음 보는 서비스가 들어와도 API 가 죽지 않고 예측 가능 |
| **테스트는 경량 샘플(n=4,000)+캐시 데이터 사용** | 실제 데이터 다운로드·전처리·학습·AE·드리프트·재학습·API 전 과정을 수십 초 내 검증 |

---

## 14. 한계 및 개선 방향

- **데이터셋 시대**: NSL-KDD 는 1998년 KDD'99 기반이라 현대 트래픽(암호화 HTTPS, 클라우드)을 대표하지 못한다. → **CIC-IDS2017 / UNSW-NB15 / CIC-DDoS2019** 로더 확장.
- **라벨 지연**: 실제 운영에서는 공격 라벨이 즉시 오지 않는다. → 의사 라벨링·능동학습·지연 라벨 파이프라인.
- **Autoencoder FPR**: 0.0998 로 지도학습(0.028)보다 높다. → 정상 데이터 증강, Denoising AE, 지도+비지도 앙상블, 확률 보정.
- **임계값 단일화**: 민감도/특이도 요구가 바뀌면 비즈니스 비용 함수 기반으로 재조정 필요.
- **재학습 트리거**: 현재 배치 단위 시뮬레이션. → 스트리밍(윈도우 슬라이딩), 예측 신뢰도 드리프트, 스케줄러 연동.
- **데이터 드리프트만 감지**: concept drift(레이블 관계 변화)는 성능 모니터링(지연 라벨)과 함께 봐야 한다.

---

## 15. 참고 자료

- Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). *A detailed analysis of the KDD CUP 99 data set*. IEEE CISDA.
- NSL-KDD 미러: <https://github.com/defcom17/NSL_KDD> · Canadian Institute for Cybersecurity: <https://www.unb.ca/cic/datasets/nsl.html>
- Population Stability Index (PSI) — Siddiqi, N. (2006). *Credit Risk Scorecards*.
- Kolmogorov-Smirnov 2-sample test — `scipy.stats.ks_2samp`
- SHAP — Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions*.
- Permutation Importance — Breiman (2001); `scikit-learn` documentation.
- Autoencoder anomaly detection — Sakurada, M., & Yairi, T. (2016). *Anomaly Detection Using Autoencoders with Nonlinear Dimensionality Reduction*.

---

**면책**: 본 저장소의 NSL-KDD 데이터는 학술·연구 목적의 공개 벤치마크이며, 저장소에는 데이터 파일을 커밋하지 않고 `data_pipeline.py` 가 실행 시점에 내려받는다.
