# syntax=docker/dockerfile:1
# NetGuard MLOps — FastAPI 추론 API + Streamlit 모니터링 대시보드 공용 이미지
#
#   API:       docker run --rm -p 8000:8000 netguard-mlops:week3
#   Dashboard: docker run --rm -p 8501:8501 -e NETGUARD_BOOTSTRAP=1 netguard-mlops:week3 \
#                  streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501
#   둘 다:     docker compose up --build
#
# 학습 산출물(models/, reports/)이 이미지 빌드 컨텍스트에 있으면 그대로 포함하고,
# 없는 상태(새 클론)라면 docker-entrypoint.sh 가 NETGUARD_BOOTSTRAP=1 일 때
# 데이터 다운로드 → 학습 → 드리프트 → 재학습 파이프라인을 자동 실행한다.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    NETGUARD_MODEL_PATH=models/production/model.joblib \
    NETGUARD_METRICS_PATH=reports/metrics.json \
    NETGUARD_REPORTS_DIR=/app/reports \
    NETGUARD_MODELS_DIR=/app/models \
    NETGUARD_BOOTSTRAP=0

WORKDIR /app

# 의존성 레이어를 소스보다 먼저 복사해 코드 변경 시 재빌드를 빠르게 유지한다.
COPY requirements.txt ./
# PyTorch 는 CPU 전용 휠을 먼저 설치 (기본 PyPI Linux 휠은 CUDA 라이브러리 포함으로 수 GB)
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .
RUN chmod +x docker-entrypoint.sh \
    && useradd --create-home --uid 1000 netguard \
    && mkdir -p models/production reports \
    && chown -R netguard:netguard /app

USER netguard

EXPOSE 8000 8501

ENTRYPOINT ["./docker-entrypoint.sh"]
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
