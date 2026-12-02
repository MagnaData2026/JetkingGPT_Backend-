"""Admin, Centre Manager, and Staff accounts saved on this server. Passwords are stored as hashes."""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
from pathlib import Path

from features.auth.roles import ADMIN, CENTRE_MANAGER, STAFF

_PATH = Path(__file__).resolve().parent / "staff_accounts.json"
_LOCK = threading.Lock()
_USERNAME = re.compile(r"^[A-Za-z0-9._-]{3,32}$")


class StaffAccountError(ValueError):
    """Raised when an admin or staff username or password cannot be saved."""


def _role_of(user: dict) -> str:
    role = user.get("role")
    if role in (ADMIN, CENTRE_MANAGER, STAFF):
        return role
    return STAFF


def _hash_password(password: str, salt: bytes) -> str:
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return digest.hex()


def _load() -> list[dict]:
    if not _PATH.is_file():
        return []
    try:
        data = json.loads(_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    users = data.get("users") if isinstance(data, dict) else None
    return list(users) if isinstance(users, list) else []


def _save(users: list[dict]) -> None:
    _PATH.write_text(
        json.dumps({"users": users}, indent=2),
        encoding="utf-8",
    )


def list_accounts(role: str) -> list[dict]:
    with _LOCK:
        rows = []
        for user in _load():
            if not user.get("username") or _role_of(user) != role:
                continue
            item = {"username": user["username"]}
            if user.get("centre_id"):
                item["centre_id"] = int(user["centre_id"])
                item["centre_name"] = str(user.get("centre_name") or "")
            rows.append(item)
        return sorted(rows, key=lambda row: row["username"].lower())


def authenticate(username: str, password: str) -> dict | None:
    """Return the stored account when the password matches, otherwise None."""
    key = (username or "").strip().lower()
    with _LOCK:
        for user in _load():
            if str(user.get("username", "")).lower() != key:
                continue
            salt = bytes.fromhex(user["salt"])
            digest = _hash_password(password or "", salt)
            stored = user.get("hash") or ""
            if len(digest) == len(stored) and hmac.compare_digest(digest, stored):
                account = {"username": user["username"], "role": _role_of(user)}
                if user.get("centre_id"):
                    account["centre_id"] = int(user["centre_id"])
                    account["centre_name"] = str(user.get("centre_name") or "")
                return account
    return None


def create_account(
    username: str,
    password: str,
    superadmin_username: str,
    role: str,
    centre_id: int | None = None,
    centre_name: str | None = None,
) -> str:
    if role not in (ADMIN, CENTRE_MANAGER, STAFF):
        raise StaffAccountError("That role cannot be created here.")
    name = (username or "").strip()
    if not _USERNAME.match(name):
        raise StaffAccountError("Username must be 3–32 letters, numbers, dots, underscores, or hyphens.")
    if name.lower() == (superadmin_username or "").strip().lower():
        raise StaffAccountError("That username is reserved for Superadmin.")
    if len(password or "") < 8:
        raise StaffAccountError("Password must be at least 8 characters.")
    centre_label = (centre_name or "").strip()
    if role == CENTRE_MANAGER and (not centre_id or not centre_label):
        raise StaffAccountError("Choose a centre for this Centre Manager.")
    salt = secrets.token_bytes(16)
    record = {
        "username": name,
        "role": role,
        "salt": salt.hex(),
        "hash": _hash_password(password, salt),
    }
    if role == CENTRE_MANAGER:
        record["centre_id"] = int(centre_id)
        record["centre_name"] = centre_label
    with _LOCK:
        users = _load()
        if any(str(user.get("username", "")).lower() == name.lower() for user in users):
            raise StaffAccountError("That username already exists.")
        users.append(record)
        _save(users)
    return name


def delete_account(username: str, role: str) -> bool:
    key = (username or "").strip().lower()
    with _LOCK:
        users = _load()
        kept = []
        removed = False
        for user in users:
            if str(user.get("username", "")).lower() == key and _role_of(user) == role:
                removed = True
                continue
            kept.append(user)
        if not removed:
            return False
        _save(kept)
        return True
