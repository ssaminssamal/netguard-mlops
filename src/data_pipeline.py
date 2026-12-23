"""NetGuard MLOps 데이터 파이프라인.

공개 벤치마크 데이터셋 **NSL-KDD** 를 자동 다운로드·캐싱하고, 모델 학습에 필요한
전처리(로그 변환 + 원-핫 인코딩)와 드리프트 감지용 수치 피처 프레임을 제공한다.

- 데이터셋: NSL-KDD (KDD'99 의 중복 제거·개선판, Canadian Institute for Cybersecurity)
  * KDDTrain+: 125,973 레코드 / KDDTest+: 22,544 레코드 (미지 공격 17종 포함)
  * 미러: https://github.com/defcom17/NSL_KDD (원본 UCI/UNB 배포 파일과 동일 형식)
- 재현성: 모든 샘플링에 seed 고정.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "nsl_kdd"
PROCESSED_DIR = DATA_DIR / "processed"

TARGET_COLUMN = "label"
ATTACK_TYPE_COLUMN = "attack_type"
ATTACK_CATEGORY_COLUMN = "attack_category"

# NSL-KDD 43컬럼 (41 피처 + label_raw + difficulty)
RAW_COLUMNS: list[str] = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label_raw",
    "difficulty",
]

RAW_CATEGORICAL_COLUMNS: list[str] = ["protocol_type", "service", "flag"]
RAW_FEATURE_COLUMNS: list[str] = [
    c for c in RAW_COLUMNS if c not in ("label_raw", "difficulty")
]
RAW_NUMERIC_COLUMNS: list[str] = [
    c for c in RAW_FEATURE_COLUMNS if c not in RAW_CATEGORICAL_COLUMNS
]

# 값 분포가 극단적으로 치우친 컬럼은 log1p 로 압축한다.
LOG1P_COLUMNS: list[str] = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "hot",
    "num_compromised",
    "num_root",
    "num_file_creations",
    "num_access_files",
    "count",
    "srv_count",
    "dst_host_count",
    "dst_host_srv_count",
]

# 드리프트 감지(KS/PSI)는 해석 가능한 원시 수치 피처 38개 + 범주형 3개를 기준으로 수행한다.
DRIFT_FEATURE_COLUMNS: list[str] = list(RAW_NUMERIC_COLUMNS)
DRIFT_CATEGORICAL_COLUMNS: list[str] = list(RAW_CATEGORICAL_COLUMNS)
DRIFT_ALL_COLUMNS: list[str] = [*DRIFT_FEATURE_COLUMNS, *DRIFT_CATEGORICAL_COLUMNS]

NSL_KDD_SOURCES: dict[str, str] = {
    "train": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt",
    "test": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt",
}
NSL_KDD_FILENAMES: dict[str, str] = {
    "train": "KDDTrain+.txt",
    "test": "KDDTest+.txt",
}
NSL_KDD_MIN_ROWS: dict[str, int] = {"train": 100_000, "test": 20_000}

# NSL-KDD 공격 유형 -> 4대 공격 카테고리 (표준 매핑)
ATTACK_CATEGORY_MAP: dict[str, str] = {
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "mailbomb": "DoS",
    "processtable": "DoS", "udpstorm": "DoS", "worm": "DoS",
    # Probe
    "satan": "Probe", "ipsweep": "Probe", "portsweep": "Probe", "nmap": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "snmpguess": "R2L", "snmpgetattack": "R2L", "httptunnel": "R2L",
    "named": "R2L", "sendmail": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    "xterm": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R",
    "normal": "Normal",
}


# ---------------------------------------------------------------------------
# 1. 다운로드 & 캐싱
# ---------------------------------------------------------------------------
def _download_file(url: str, dest: Path, timeout: int = 120) -> None:
    """URL 에서 파일을 스트리밍 다운로드해 캐시에 저장한다."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)


def download_nsl_kdd(
    raw_dir: Path = RAW_DIR,
    force: bool = False,
    timeout: int = 120,
) -> dict[str, Path]:
    """NSL-KDD train/test 파일을 내려받고 (필요 시 캐시 사용) 경로를 반환한다."""
    paths: dict[str, Path] = {}
    for split in ("train", "test"):
        dest = raw_dir / NSL_KDD_FILENAMES[split]
        if force or not dest.exists() or dest.stat().st_size == 0:
            _download_file(NSL_KDD_SOURCES[split], dest, timeout=timeout)
        # 무결성 최소 검증 (행 수)
        with open(dest, "r", encoding="utf-8", errors="ignore") as f:
            n_lines = sum(1 for _ in f)
        if n_lines < NSL_KDD_MIN_ROWS[split]:
            raise RuntimeError(
                f"NSL-KDD {split} 파일이 손상된 것 같습니다: {dest} ({n_lines} lines)"
            )
        paths[split] = dest
    return paths


# ---------------------------------------------------------------------------
# 2. 로드 & 라벨 정규화
# ---------------------------------------------------------------------------
def _read_raw_csv(path: Path) -> pd.DataFrame:
    """NSL-KDD 원시 CSV를 읽는다.

    pandas 3.1+ 는 대용량 로컬 CSV 를 스레드 병렬로 읽는데, 메모리 제한이 빡빡한
    컨테이너(CI/샌드박스)에서는 병렬 버퍼 할당이 ``MemoryError`` 로 실패할 수 있다.
    그 경우 단일 스레드 모드(``mode.max_threads=1``)로 재시도하고, 옵션이 없는
    구버전 pandas 에서는 청크 단위 읽기로 폴백한다.
    """
    try:
        return pd.read_csv(path, header=None, names=RAW_COLUMNS)
    except MemoryError:
        pass
    try:
        with pd.option_context("mode.max_threads", 1):
            return pd.read_csv(path, header=None, names=RAW_COLUMNS)
    except (MemoryError, pd.errors.OptionError):
        chunks = pd.read_csv(
            path, header=None, names=RAW_COLUMNS, chunksize=20_000
        )
        return pd.concat(list(chunks), ignore_index=True)


def load_nsl_kdd(
    split: str = "train",
    raw_dir: Path = RAW_DIR,
    n_rows: int | None = None,
    seed: int = 42,
    auto_download: bool = True,
) -> pd.DataFrame:
    """NSL-KDD 를 DataFrame 으로 로드한다.

    Parameters
    ----------
    split : "train" | "test"
        KDDTrain+ (125,973행) 또는 KDDTest+ (22,544행, 미지 공격 포함).
    n_rows : int | None
        지정 시 라벨(정상/공격) 기준 층화 샘플링으로 해당 행 수만큼 추출 (테스트/경량 실행용).
        None 이면 전체 데이터.
    """
    if split not in NSL_KDD_SOURCES:
        raise ValueError(f"split 은 'train' 또는 'test' 여야 합니다: {split!r}")

    path = raw_dir / NSL_KDD_FILENAMES[split]
    if auto_download and (not path.exists() or path.stat().st_size == 0):
        download_nsl_kdd(raw_dir=raw_dir)
    if not path.exists():
        raise FileNotFoundError(f"NSL-KDD 파일이 없습니다: {path}")

    df = _read_raw_csv(path)
    df[ATTACK_TYPE_COLUMN] = df["label_raw"].astype(str).str.strip().str.lower()
    df[TARGET_COLUMN] = (df[ATTACK_TYPE_COLUMN] != "normal").astype(np.int8)
    df[ATTACK_CATEGORY_COLUMN] = (
        df[ATTACK_TYPE_COLUMN].map(ATTACK_CATEGORY_MAP).fillna("Unknown")
    ).astype("category")
    df["difficulty"] = df["difficulty"].astype(int)

    if n_rows is not None:
        if n_rows <= 0:
            raise ValueError("n_rows 는 양수여야 합니다.")
        if n_rows < len(df):
            # 라벨 기준 층화 샘플링 (희소 공격 클래스도 소량 포함되도록 label 로 층화)
            sampled, _ = train_test_split(
                df, train_size=n_rows, random_state=seed, stratify=df[TARGET_COLUMN]
            )
            df = sampled.sort_index().reset_index(drop=True)
            df[ATTACK_CATEGORY_COLUMN] = df[ATTACK_CATEGORY_COLUMN].astype("category")

    return df.reset_index(drop=True)


def split_train_val(
    df: pd.DataFrame,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """라벨 층화 기준 학습/검증 분리 (seed 고정)."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio 는 0과 1 사이여야 합니다.")
    train_df, val_df = train_test_split(
        df, test_size=val_ratio, random_state=seed, stratify=df[TARGET_COLUMN]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def get_drift_features(df: pd.DataFrame) -> pd.DataFrame:
    """드리프트 감지 입력용 원시 피처 프레임 (수치 38 + 범주 3 = 41개)."""
    missing = [c for c in DRIFT_ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"드리프트 피처가 누락되었습니다: {missing}")
    frame = df[DRIFT_ALL_COLUMNS].reset_index(drop=True)
    for col in DRIFT_FEATURE_COLUMNS:
        frame[col] = frame[col].astype(float)
    for col in DRIFT_CATEGORICAL_COLUMNS:
        frame[col] = frame[col].astype(str)
    return frame


# ---------------------------------------------------------------------------
# 3. 전처리기 (로그 변환 + 원-핫, 학습 시 고정)
# ---------------------------------------------------------------------------
class TrafficPreprocessor:
    """원시 NSL-KDD 레코드 DataFrame -> 모델 입력 수치 행렬 변환기.

    - 수치형: LOG1P_COLUMNS 는 log1p, 나머지는 그대로(0 미만은 0으로 클리핑)
    - 범주형(protocol_type, service, flag): fit 시 보인 카테고리 기준 원-핫.
      신규 카테고리는 모두 0 으로 인코딩되어 예외 없이 서빙 가능.
    """

    def __init__(self, use_log1p: bool = True) -> None:
        self.use_log1p = use_log1p
        self.categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []

    def _transform_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in RAW_NUMERIC_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"필수 수치 피처가 누락되었습니다: {missing}")
        out: dict[str, np.ndarray] = {}
        for col in RAW_NUMERIC_COLUMNS:
            values = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            values = np.clip(values, 0.0, None)
            if self.use_log1p and col in LOG1P_COLUMNS:
                values = np.log1p(values)
            out[col] = values
        return pd.DataFrame(out, index=df.index)

    def fit(self, df: pd.DataFrame) -> "TrafficPreprocessor":
        missing = [c for c in RAW_CATEGORICAL_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"필수 범주형 피처가 누락되었습니다: {missing}")
        self.categories_ = {
            col: sorted(df[col].astype(str).unique().tolist())
            for col in RAW_CATEGORICAL_COLUMNS
        }
        self.feature_names_ = [
            *RAW_NUMERIC_COLUMNS,
            *[
                f"{col}={value}"
                for col in RAW_CATEGORICAL_COLUMNS
                for value in self.categories_[col]
            ],
        ]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.categories_:
            raise RuntimeError("TrafficPreprocessor 를 먼저 fit 해야 합니다.")
        numeric = self._transform_numeric(df)
        encoded: dict[str, np.ndarray] = {}
        for col in RAW_CATEGORICAL_COLUMNS:
            if col not in df.columns:
                raise ValueError(f"필수 범주형 피처가 누락되었습니다: {col}")
            values = df[col].astype(str).to_numpy()
            for cat in self.categories_[col]:
                encoded[f"{col}={cat}"] = (values == cat).astype(np.float64)
        result = pd.concat(
            [numeric, pd.DataFrame(encoded, index=df.index)], axis=1
        )
        return result[self.feature_names_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def n_features(self) -> int:
        return len(self.feature_names_)


def prepare_ml_data(
    df: pd.DataFrame,
    preprocessor: TrafficPreprocessor | None = None,
) -> tuple[pd.DataFrame, pd.Series, TrafficPreprocessor]:
    """DataFrame -> (X, y, preprocessor). preprocessor 가 있으면 transform 만 수행."""
    if preprocessor is None:
        preprocessor = TrafficPreprocessor()
        X = preprocessor.fit_transform(df)
    else:
        X = preprocessor.transform(df)
    y = df[TARGET_COLUMN].astype(int).reset_index(drop=True)
    X = X.reset_index(drop=True)
    return X, y, preprocessor


def dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """데이터셋 요약 통계 (로그·리포트용)."""
    return {
        "n_rows": int(len(df)),
        "n_features_raw": len(RAW_FEATURE_COLUMNS),
        "positive_rate": round(float(df[TARGET_COLUMN].mean()), 4),
        "attack_types": int(df[ATTACK_TYPE_COLUMN].nunique()),
        "attack_categories": {
            str(k): int(v) for k, v in df[ATTACK_CATEGORY_COLUMN].value_counts().items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NSL-KDD 데이터 다운로드/로드 확인")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--n-rows", type=int, default=None, help="층화 샘플링 행 수 (기본: 전체)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = download_nsl_kdd()
    print("다운로드/캐시 완료:")
    for split, path in paths.items():
        print(f"  - {split}: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    if args.download_only:
        return

    for split in ("train", "test"):
        df = load_nsl_kdd(split, n_rows=args.n_rows, seed=args.seed)
        print(f"[{split}] {dataset_summary(df)}")


if __name__ == "__main__":
    main()
