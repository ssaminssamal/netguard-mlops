"""NetGuard MLOps FastAPI 추론 서비스.

엔드포인트
----------
- GET  /health      : 서비스/모델 로드 상태
- POST /predict     : 네트워크 연결 레코드(NSL-KDD 41 피처) 1건 -> 정상/이상 판정
- GET  /model-info  : 운영 모델 메타데이터와 평가 지표

실행
----
    python src/train.py                     # 먼저 models/best_model.joblib 생성
    uvicorn src.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_pipeline import RAW_CATEGORICAL_COLUMNS, RAW_FEATURE_COLUMNS  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
DEFAULT_METRICS_PATH = ROOT_DIR / "reports" / "metrics.json"

app = FastAPI(
    title="NetGuard MLOps API",
    description="NSL-KDD 기반 네트워크 침입 탐지 모델 서빙 (정형 ML + PyTorch Autoencoder)",
    version="1.0.0",
)

_CACHE: dict[str, Any] = {"artifact": None, "model_path": None}


def get_model_path() -> Path:
    return Path(os.getenv("NETGUARD_MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def get_metrics_path() -> Path:
    return Path(os.getenv("NETGUARD_METRICS_PATH", str(DEFAULT_METRICS_PATH)))


def clear_cache() -> None:
    """모델 캐시 초기화 (테스트/재로드용)."""
    _CACHE["artifact"] = None
    _CACHE["model_path"] = None


def load_artifact(force_reload: bool = False) -> dict[str, Any]:
    """모델 번들을 지연 로드·캐싱한다."""
    path = get_model_path()
    cached = _CACHE["artifact"]
    if cached is not None and _CACHE["model_path"] == path and not force_reload:
        return cached
    if not path.exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {path}. 먼저 `python src/train.py` 를 실행하세요."
        )
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("모델 아티팩트 형식이 올바르지 않습니다.")
    _CACHE["artifact"] = artifact
    _CACHE["model_path"] = path
    return artifact


def _find_model_version(model_path: Path) -> str | None:
    """모델 옆 model_meta.json(운영 승격 모델)이 있으면 버전을 읽는다."""
    meta_path = model_path.parent / "model_meta.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f).get("version")
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# 요청/응답 스키마
# ---------------------------------------------------------------------------
_EXAMPLE_RECORD: dict[str, Any] = {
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
    "dst_host_rerror_rate": 0.05, "dst_host_srv_rerror_rate": 0.0,
}


class TrafficRecord(BaseModel):
    """NSL-KDD 형식의 네트워크 연결 레코드 1건 (41 피처)."""

    model_config = ConfigDict(json_schema_extra={"example": _EXAMPLE_RECORD})

    duration: float = Field(..., ge=0, description="연결 지속 시간(초)")
    protocol_type: str = Field(..., description="전송 프로토콜 (tcp/udp/icmp 등)")
    service: str = Field(..., description="대상 서비스 (http, private, ftp_data 등)")
    flag: str = Field(..., description="연결 상태 플래그 (SF, S0, REJ 등)")
    src_bytes: float = Field(..., ge=0, description="출발지 -> 목적지 바이트 수")
    dst_bytes: float = Field(..., ge=0, description="목적지 -> 출발지 바이트 수")
    land: float = Field(..., ge=0)
    wrong_fragment: float = Field(..., ge=0)
    urgent: float = Field(..., ge=0)
    hot: float = Field(..., ge=0)
    num_failed_logins: float = Field(..., ge=0)
    logged_in: float = Field(..., ge=0)
    num_compromised: float = Field(..., ge=0)
    root_shell: float = Field(..., ge=0)
    su_attempted: float = Field(..., ge=0)
    num_root: float = Field(..., ge=0)
    num_file_creations: float = Field(..., ge=0)
    num_shells: float = Field(..., ge=0)
    num_access_files: float = Field(..., ge=0)
    num_outbound_cmds: float = Field(..., ge=0)
    is_host_login: float = Field(..., ge=0)
    is_guest_login: float = Field(..., ge=0)
    count: float = Field(..., ge=0, description="최근 2초 내 동일 호스트 대상 연결 수")
    srv_count: float = Field(..., ge=0)
    serror_rate: float = Field(..., ge=0, le=1)
    srv_serror_rate: float = Field(..., ge=0, le=1)
    rerror_rate: float = Field(..., ge=0, le=1)
    srv_rerror_rate: float = Field(..., ge=0, le=1)
    same_srv_rate: float = Field(..., ge=0, le=1)
    diff_srv_rate: float = Field(..., ge=0, le=1)
    srv_diff_host_rate: float = Field(..., ge=0, le=1)
    dst_host_count: float = Field(..., ge=0)
    dst_host_srv_count: float = Field(..., ge=0)
    dst_host_same_srv_rate: float = Field(..., ge=0, le=1)
    dst_host_diff_srv_rate: float = Field(..., ge=0, le=1)
    dst_host_same_src_port_rate: float = Field(..., ge=0, le=1)
    dst_host_srv_diff_host_rate: float = Field(..., ge=0, le=1)
    dst_host_serror_rate: float = Field(..., ge=0, le=1)
    dst_host_srv_serror_rate: float = Field(..., ge=0, le=1)
    dst_host_rerror_rate: float = Field(..., ge=0, le=1)
    dst_host_srv_rerror_rate: float = Field(..., ge=0, le=1)


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="0=정상, 1=이상(공격)")
    is_anomaly: bool
    anomaly_probability: float = Field(..., description="이상(공격) 확률")
    threshold: float = Field(..., description="판정 임계값 (확률 공간)")
    model_name: str
    model_version: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None


# ---------------------------------------------------------------------------
# 엔드포인트
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    try:
        artifact = load_artifact()
        model_path = get_model_path()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=artifact.get("model_name"),
            model_version=_find_model_version(model_path),
        )
    except Exception:
        return HealthResponse(status="degraded", model_loaded=False)


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(record: TrafficRecord) -> PredictionResponse:
    try:
        artifact = load_artifact()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"모델 로드 실패: {exc}") from exc

    payload = record.model_dump()
    raw_df = pd.DataFrame([{col: payload[col] for col in RAW_FEATURE_COLUMNS}])
    try:
        X = artifact["preprocessor"].transform(raw_df)
        proba = float(artifact["model"].predict_proba(X)[:, 1][0])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"추론 실패: {exc}") from exc

    threshold = float(artifact["threshold"])
    is_anomaly = bool(proba >= threshold)
    model_path = get_model_path()
    return PredictionResponse(
        prediction=int(is_anomaly),
        is_anomaly=is_anomaly,
        anomaly_probability=round(proba, 6),
        threshold=threshold,
        model_name=str(artifact.get("model_name", "unknown")),
        model_version=_find_model_version(model_path),
    )


@app.get("/model-info", tags=["ops"])
def model_info() -> dict[str, Any]:
    try:
        artifact = load_artifact()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"모델 로드 실패: {exc}") from exc

    info: dict[str, Any] = {
        "model_name": artifact.get("model_name"),
        "model_version": _find_model_version(get_model_path()),
        "is_autoencoder": artifact.get("is_autoencoder", False),
        "threshold": artifact.get("threshold"),
        "score_threshold": artifact.get("score_threshold"),
        "trained_at": artifact.get("trained_at"),
        "train_size": artifact.get("train_size"),
        "n_features_raw": len(RAW_FEATURE_COLUMNS),
        "n_features_processed": artifact.get("n_features_processed"),
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "raw_categorical_columns": RAW_CATEGORICAL_COLUMNS,
        "val_metrics": artifact.get("val_metrics"),
        "test_metrics": artifact.get("test_metrics"),
    }
    metrics_path = get_metrics_path()
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            info["available_models"] = list(metrics.get("models", {}).keys())
        except Exception:
            pass
    return info


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=False)
