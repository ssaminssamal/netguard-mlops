#!/bin/sh
# NetGuard MLOps 컨테이너 엔트리포인트.
#
# NETGUARD_BOOTSTRAP=1 이고 학습 산출물(models/, reports/)이 없으면
# 새 클론에서도 `docker compose up` 만으로 대시보드가 동작하도록
# 데이터 다운로드 → 학습 → 드리프트 → 자동 재학습 데모를 순서대로 생성한다.
# (docker-compose.yml 에서는 api 서비스에만 NETGUARD_BOOTSTRAP=1 을 준다)
set -eu

if [ "${NETGUARD_BOOTSTRAP:-0}" = "1" ]; then
  if [ ! -f models/best_model.joblib ] || [ ! -f reports/metrics.json ] || [ ! -f reports/feature_importance.json ]; then
    echo "[entrypoint] 학습 산출물이 없어 데이터 다운로드 + 모델 학습을 실행합니다..."
    python src/data_pipeline.py --download-only
    python src/train.py
  fi

  if [ ! -f reports/drift_demo.json ]; then
    echo "[entrypoint] 드리프트 리포트가 없어 드리프트 감지 데모를 실행합니다..."
    python src/drift_detector.py
  fi

  if [ ! -f models/production/model.joblib ] || [ ! -f reports/registry.json ] || [ ! -f reports/retraining_log.json ]; then
    echo "[entrypoint] 재학습·레지스트리 산출물이 없어 자동 재학습 파이프라인을 실행합니다..."
    python src/retrain_pipeline.py --fresh
  fi
fi

exec "$@"
