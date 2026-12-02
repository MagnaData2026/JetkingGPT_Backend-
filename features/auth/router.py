"""Sign-in routes for Superadmin, Admin, Centre Manager, and Staff."""
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from features.auth import staff_store
from features.auth.roles import ADMIN, CENTRE_MANAGER, STAFF, SUPERADMIN
from features.auth.service import (
    SuperadminNotConfigured,
    _credentials,
    login as sign_in,
    session_from_header,
)

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class StaffCreateRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class CentreManagerCreateRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)
    centre_id: int = Field(gt=0)
    centre_name: str = Field(min_length=1)


def _session(authorization: str | None) -> dict:
    session = session_from_header(authorization)
    if not session:
        raise HTTPException(401, "Not signed in.")
    return session


def _superadmin_session(authorization: str | None) -> dict:
    session = _session(authorization)
    if session.get("role") != SUPERADMIN:
        raise HTTPException(403, "Only Superadmin can manage admin accounts.")
    return session


def _account_manager_session(authorization: str | None, kind: str) -> dict:
    session = _session(authorization)
    if session.get("role") not in (SUPERADMIN, ADMIN):
        raise HTTPException(403, f"Only Superadmin or Admin can manage {kind}.")
    return session


def _known_centre(centre_id: int) -> tuple[int, str]:
    try:
        import features.analytics.core.db as analytics_db
        branches = analytics_db.get_branches()
    except Exception as exc:
        raise HTTPException(503, "Centre list is unavailable.") from exc
    for branch in branches:
        if int(branch.get("id") or 0) == int(centre_id):
            return int(branch["id"]), str(branch["name"])
    raise HTTPException(400, "Choose a centre from the list.")


@router.post("/login")
def login(body: LoginRequest):
    try:
        session = sign_in(body.username, body.password)
    except SuperadminNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    if not session:
        raise HTTPException(401, "Invalid username or password.")
    return session


@router.get("/me")
def me(authorization: str | None = Header(default=None)):
    session = session_from_header(authorization)
    if not session:
        raise HTTPException(401, "Not signed in.")
    return session


def _list_accounts(role: str) -> dict:
    return {"users": staff_store.list_accounts(role)}


def _create_account(body: StaffCreateRequest, role: str) -> dict:
    try:
        superadmin_name, _password = _credentials()
        username = staff_store.create_account(body.username, body.password, superadmin_name, role)
    except SuperadminNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except staff_store.StaffAccountError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"username": username, "role": role}


@router.get("/admins")
def list_admins(authorization: str | None = Header(default=None)):
    _superadmin_session(authorization)
    return _list_accounts(ADMIN)


@router.post("/admins")
def create_admin(body: StaffCreateRequest, authorization: str | None = Header(default=None)):
    _superadmin_session(authorization)
    return _create_account(body, ADMIN)


@router.delete("/admins/{username}")
def delete_admin(username: str, authorization: str | None = Header(default=None)):
    _superadmin_session(authorization)
    if not staff_store.delete_account(username, ADMIN):
        raise HTTPException(404, "Admin account not found.")
    return {"deleted": username}


@router.get("/centre-managers")
def list_centre_managers(authorization: str | None = Header(default=None)):
    _account_manager_session(authorization, "centre managers")
    return _list_accounts(CENTRE_MANAGER)


@router.post("/centre-managers")
def create_centre_manager(body: CentreManagerCreateRequest, authorization: str | None = Header(default=None)):
    _account_manager_session(authorization, "centre managers")
    centre_id, centre_name = _known_centre(body.centre_id)
    try:
        superadmin_name, _password = _credentials()
        username = staff_store.create_account(
            body.username,
            body.password,
            superadmin_name,
            CENTRE_MANAGER,
            centre_id,
            centre_name,
        )
    except SuperadminNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except staff_store.StaffAccountError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"username": username, "role": CENTRE_MANAGER, "centre_id": centre_id, "centre_name": centre_name}


@router.delete("/centre-managers/{username}")
def delete_centre_manager(username: str, authorization: str | None = Header(default=None)):
    _account_manager_session(authorization, "centre managers")
    if not staff_store.delete_account(username, CENTRE_MANAGER):
        raise HTTPException(404, "Centre Manager account not found.")
    return {"deleted": username}


@router.get("/staff")
def list_staff(authorization: str | None = Header(default=None)):
    _account_manager_session(authorization, "staff accounts")
    return _list_accounts(STAFF)


@router.post("/staff")
def create_staff(body: StaffCreateRequest, authorization: str | None = Header(default=None)):
    _account_manager_session(authorization, "staff accounts")
    return _create_account(body, STAFF)


@router.delete("/staff/{username}")
def delete_staff(username: str, authorization: str | None = Header(default=None)):
    _account_manager_session(authorization, "staff accounts")
    if not staff_store.delete_account(username, STAFF):
        raise HTTPException(404, "Staff account not found.")
    return {"deleted": username}
