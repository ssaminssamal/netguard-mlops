"""pytest 공통 설정.

테스트는 4천~2만 행 규모의 경량 실행이라 스레드를 여러 개 쓸 이유가 없다.
메모리·스레드 상한이 빡빡한 CI/샌드박스 컨테이너(예: RLIMIT_DATA 2GB, 256 threads)
에서도 안정적으로 통과하도록, 테스트 수집 전에 BLAS/OpenMP/joblib 스레드를 1개로
제한한다(이미 설정된 환경변수는 존중한다).
"""

from __future__ import annotations

import os

for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ.setdefault(_var, "1")
