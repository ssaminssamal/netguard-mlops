"""대시보드 실시간 이상 탐지 시뮬레이터용 트래픽 프리셋.

모두 NSL-KDD ``KDDTrain+`` 에서 각 유형별로 대표 레코드 1건을 발췌한 실제 값이다.
(정상 HTTP 세션 / DoS Neptune / Probe Satan / R2L guess_passwd)
"""

from __future__ import annotations

from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    "normal_http": {
        "label": "✅ 정상 트래픽 — HTTP 세션 (normal)",
        "category": "Normal",
        "description": "정상적인 TCP/HTTP 연결 (flag=SF, logged_in=1, src_bytes=232, dst_bytes=8153)",
        "record": {
            "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
            "src_bytes": 232, "dst_bytes": 8153, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0, "count": 5, "srv_count": 5,
            "serror_rate": 0.2, "srv_serror_rate": 0.2, "rerror_rate": 0.0,
            "srv_rerror_rate": 0.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
            "srv_diff_host_rate": 0.0, "dst_host_count": 30, "dst_host_srv_count": 255,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.03, "dst_host_srv_diff_host_rate": 0.04,
            "dst_host_serror_rate": 0.03, "dst_host_srv_serror_rate": 0.01,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.01,
        },
    },
    "dos_neptune": {
        "label": "🚨 DoS 공격 — Neptune (SYN flood)",
        "category": "DoS",
        "description": "SYN 패킷 대량 전송 (flag=S0, serror_rate=1.0, dst_host_count=255, src_bytes=0)",
        "record": {
            "duration": 0, "protocol_type": "tcp", "service": "private", "flag": "S0",
            "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0, "count": 123, "srv_count": 6,
            "serror_rate": 1.0, "srv_serror_rate": 1.0, "rerror_rate": 0.0,
            "srv_rerror_rate": 0.0, "same_srv_rate": 0.05, "diff_srv_rate": 0.07,
            "srv_diff_host_rate": 0.0, "dst_host_count": 255, "dst_host_srv_count": 26,
            "dst_host_same_srv_rate": 0.1, "dst_host_diff_srv_rate": 0.05,
            "dst_host_same_src_port_rate": 0.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 1.0, "dst_host_srv_serror_rate": 1.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        },
    },
    "probe_satan": {
        "label": "🚨 Probe 공격 — Satan (포트 스캔)",
        "category": "Probe",
        "description": "다양한 서비스 탐색 스캔 (flag=REJ, rerror_rate=0.89, diff_srv_rate=1.0)",
        "record": {
            "duration": 0, "protocol_type": "tcp", "service": "private", "flag": "REJ",
            "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 0, "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0, "count": 175, "srv_count": 1,
            "serror_rate": 0.1, "srv_serror_rate": 0.0, "rerror_rate": 0.89,
            "srv_rerror_rate": 1.0, "same_srv_rate": 0.01, "diff_srv_rate": 1.0,
            "srv_diff_host_rate": 0.0, "dst_host_count": 255, "dst_host_srv_count": 1,
            "dst_host_same_srv_rate": 0.0, "dst_host_diff_srv_rate": 0.84,
            "dst_host_same_src_port_rate": 0.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.07, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.62, "dst_host_srv_rerror_rate": 1.0,
        },
    },
    "r2l_guess_passwd": {
        "label": "🚨 R2L 공격 — Guess password (telnet 로그인 시도)",
        "category": "R2L",
        "description": "비밀번호 대입 공격 (service=telnet, num_failed_logins=1, hot=1, flag=RSTO)",
        "record": {
            "duration": 0, "protocol_type": "tcp", "service": "telnet", "flag": "RSTO",
            "src_bytes": 125, "dst_bytes": 179, "land": 0, "wrong_fragment": 0, "urgent": 0,
            "hot": 1, "num_failed_logins": 1, "logged_in": 0, "num_compromised": 0,
            "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
            "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
            "is_host_login": 0, "is_guest_login": 0, "count": 1, "srv_count": 1,
            "serror_rate": 0.0, "srv_serror_rate": 0.0, "rerror_rate": 1.0,
            "srv_rerror_rate": 1.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
            "srv_diff_host_rate": 0.0, "dst_host_count": 4, "dst_host_srv_count": 4,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.25, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.25, "dst_host_srv_serror_rate": 0.25,
            "dst_host_rerror_rate": 0.75, "dst_host_srv_rerror_rate": 0.75,
        },
    },
}

PRESET_ORDER: list[str] = ["normal_http", "dos_neptune", "probe_satan", "r2l_guess_passwd"]

# 모델 아티팩트가 없을 때(예: FastAPI 호출 모드) 사용할 범주형 선택지 기본값
FALLBACK_CATEGORY_OPTIONS: dict[str, list[str]] = {
    "protocol_type": ["icmp", "tcp", "udp"],
    "service": [
        "http", "private", "telnet", "ftp_data", "domain_u", "smtp", "ecr_i", "finger",
        "ftp", "ssh", "pop_3", "auth", "https", "imap4", "uucp", "urp_i", "time",
        "eco_i", "dns", "ftp_write", "shell", "ldap", "kshell", "whois", "gopher",
        "nntp", "supdup", "hostnames", "systat", "csnet_ns", "discard", "echo",
        "daytime", "netstat", "tftp_u", "printer", "IRC", "Z39_50", "mtp", "bgp",
        "courier", "ctf", "efs", "exec", "login", "link", "netbios_dgm", "netbios_ns",
        "netbios_ssn", "pop_2", "remote", "rje", "sql_net", "sunrpc", "tim_i",
        "vmnet", "X11", "urh_i", "http_443", "iso_tsap", "klogin", "other",
    ],
    "flag": ["OTH", "REJ", "RSTO", "RSTOS0", "RSTR", "S0", "S1", "S2", "S3", "SF", "SH"],
}
