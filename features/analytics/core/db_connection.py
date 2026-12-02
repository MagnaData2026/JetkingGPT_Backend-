"""
Analytics DB connection layer — LMS/CRM MySQL config, connect-with-retry,
and configuration-detection helpers shared by every other core.db submodule.
"""
import os
import time

import pymysql
import pymysql.cursors

import shared.config  # noqa: F401 — load backend/.env


def _db_config(prefix: str) -> dict:
    return dict(
        host=os.getenv(f"{prefix}_DB_HOST", ""),
        user=os.getenv(f"{prefix}_DB_USER", ""),
        password=os.getenv(f"{prefix}_DB_PASSWORD", ""),
        port=int(os.getenv(f"{prefix}_DB_PORT", "3306")),
        db=os.getenv(f"{prefix}_DB_NAME", ""),
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=10,
    )


LMS_CONFIG = _db_config("LMS")
CRM_CONFIG = _db_config("CRM")

_PLACEHOLDER_MARKERS = ("your_", "changeme", "example")


class AnalyticsDbNotConfiguredError(RuntimeError):
    """Raised when LMS/CRM MySQL env vars are missing or still placeholders."""


def _is_db_configured(cfg: dict) -> bool:
    host = (cfg.get("host") or "").strip()
    user = (cfg.get("user") or "").strip()
    name = (cfg.get("db") or "").strip()
    if not host or not user or not name:
        return False
    host_l = host.lower()
    user_l = user.lower()
    return not any(
        marker in host_l or marker in user_l for marker in _PLACEHOLDER_MARKERS
    )


def lms_db_configured() -> bool:
    return _is_db_configured(LMS_CONFIG)


def crm_db_configured() -> bool:
    return _is_db_configured(CRM_CONFIG)


def _require_lms_db() -> None:
    if lms_db_configured():
        return
    raise AnalyticsDbNotConfiguredError(
        "Analytics database is not configured. Copy backend/.env.example to "
        "backend/.env and set LMS_DB_HOST, LMS_DB_USER, LMS_DB_PASSWORD, and LMS_DB_NAME."
    )


def _require_crm_db() -> None:
    if crm_db_configured():
        return
    raise AnalyticsDbNotConfiguredError(
        "CRM database is not configured. Copy backend/.env.example to "
        "backend/.env and set CRM_DB_HOST, CRM_DB_USER, CRM_DB_PASSWORD, and CRM_DB_NAME."
    )


def _pymysql_connect(cfg: dict, retries: int = 3):
    last_err = None
    for attempt in range(retries):
        try:
            return pymysql.connect(**cfg)
        except pymysql.err.OperationalError as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(0.4 * (attempt + 1))
    raise last_err


def _connect_with_retry(cfg: dict, retries: int = 3):
    return _pymysql_connect(cfg, retries)


def _conn():
    _require_lms_db()
    return _connect_with_retry(_db_config("LMS"))


def _crm_conn():
    _require_crm_db()
    return _connect_with_retry(_db_config("CRM"))