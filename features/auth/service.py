"""Sign-in for Superadmin, Admin, Centre Manager, and Staff. Superadmin comes from backend/.env."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
from pathlib import Path

from features.auth import staff_store
from features.auth.roles import ACTIVE, SUPERADMIN

_SESSION_PATH = Path(__file__).resolve().parent / "sessions.json"
_session_lock = threading.Lock()
_sessions: dict[str, dict] = {}


class SuperadminNotConfigured(RuntimeError):
    """Raised when SUPERADMIN_USERNAME or SUPERADMIN_PASSWORD is missing."""


def _same(left: str, right: str) -> bool:
    return hmac.compare_digest(
        hashlib.sha256(left.encode("utf-8")).digest(),
        hashlib.sha256(right.encode("utf-8")).digest(),
    )


def _credentials() -> tuple[str, str]:
    username = (os.getenv("SUPERADMIN_USERNAME") or "").strip()
    password = os.getenv("SUPERADMIN_PASSWORD") or ""
    if not username or not password:
        raise SuperadminNotConfigured(
            "Set SUPERADMIN_USERNAME and SUPERADMIN_PASSWORD in backend/.env."
        )
    return username, password


def _load_sessions() -> None:
    if not _SESSION_PATH.is_file():
        return
    try:
        data = json.loads(_SESSION_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(data, dict):
        return
    for token, session in data.items():
        if not isinstance(token, str) or not isinstance(session, dict):
            continue
        role = session.get("role")
        username = session.get("username")
        if role not in ACTIVE or not username:
            continue
        saved = {"username": str(username), "role": role}
        if session.get("centre_id"):
            saved["centre_id"] = int(session["centre_id"])
            saved["centre_name"] = str(session.get("centre_name") or "")
        _sessions[token] = saved


def _save_sessions() -> None:
    _SESSION_PATH.write_text(json.dumps(_sessions, indent=2), encoding="utf-8")


def _issue(
    username: str,
    role: str,
    centre_id: int | None = None,
    centre_name: str | None = None,
) -> dict:
    token = secrets.token_urlsafe(32)
    session = {"username": username, "role": role}
    if centre_id:
        session["centre_id"] = int(centre_id)
        session["centre_name"] = centre_name or ""
    with _session_lock:
        _sessions[token] = session
        _save_sessions()
    return {"token": token, **session}


def login(username: str, password: str) -> dict | None:
    """Return a signed-in session, or None when the secret does not match."""
    given_user = (username or "").strip()
    given_password = password or ""
    try:
        expected_user, expected_password = _credentials()
    except SuperadminNotConfigured:
        expected_user, expected_password = "", ""
    if (
        expected_user
        and _same(given_user.casefold(), expected_user.casefold())
        and _same(given_password, expected_password)
    ):
        return _issue(expected_user, SUPERADMIN)
    account = staff_store.authenticate(given_user, given_password)
    if account:
        return _issue(
            account["username"],
            account["role"],
            centre_id=account.get("centre_id"),
            centre_name=account.get("centre_name"),
        )
    if not expected_user:
        raise SuperadminNotConfigured(
            "Set SUPERADMIN_USERNAME and SUPERADMIN_PASSWORD in backend/.env."
        )
    return None


def session_from_token(token: str | None) -> dict | None:
    if not token:
        return None
    with _session_lock:
        session = _sessions.get(token.strip())
    if not session or session.get("role") not in ACTIVE:
        return None
    return dict(session)


_load_sessions()


def require_superadmin(authorization: str | None) -> dict | None:
    session = session_from_header(authorization)
    if not session or session.get("role") != SUPERADMIN:
        return None
    return session


def session_from_header(authorization: str | None) -> dict | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    return session_from_token(token)
