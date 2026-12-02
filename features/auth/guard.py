"""Staff is limited to the policy assistant. Centre Managers see one centre. Admin cannot change system settings."""
from urllib.parse import parse_qsl, urlencode

from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from features.auth.roles import ADMIN, CENTRE_MANAGER, STAFF, SUPERADMIN
from features.auth.service import session_from_header

_PROTECTED_EXACT = {"/upload", "/reload", "/schema"}
_SYSTEM_EXACT = {"/reload", "/schema"}


def locked_centre_id(session: dict | None) -> int | None:
    if not session or session.get("role") != CENTRE_MANAGER:
        return None
    try:
        centre_id = int(session.get("centre_id") or 0)
    except (TypeError, ValueError):
        return None
    return centre_id or None


def lock_centre_query(request, centre_id: int) -> None:
    """Force analytics queries to one centre. Dashboard calls omit this to mean every centre."""
    raw = request.scope.get("query_string", b"")
    if isinstance(raw, bytes):
        raw = raw.decode("latin-1")
    pairs = [
        (key, value)
        for key, value in parse_qsl(raw, keep_blank_values=True)
        if key not in ("branches", "centers")
    ]
    centre = str(int(centre_id))
    pairs.append(("branches", centre))
    pairs.append(("centers", centre))
    request.scope["query_string"] = urlencode(pairs).encode("latin-1")
    if hasattr(request, "_query_params"):
        delattr(request, "_query_params")


def _is_protected(path: str) -> bool:
    return path.startswith("/analytics") or path in _PROTECTED_EXACT


class RoleAccessMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.method == "OPTIONS" or not _is_protected(request.url.path):
            return await call_next(request)
        session = session_from_header(request.headers.get("authorization"))
        if not session:
            return JSONResponse({"detail": "Not signed in."}, status_code=401)
        role = session.get("role")
        if role == STAFF:
            return JSONResponse(
                {"detail": "Staff can use the policy assistant only."},
                status_code=403,
            )
        if role == CENTRE_MANAGER:
            if request.url.path in _PROTECTED_EXACT:
                return JSONResponse(
                    {"detail": "Centre Managers cannot upload files or change system settings."},
                    status_code=403,
                )
            centre_id = locked_centre_id(session)
            if not centre_id:
                return JSONResponse(
                    {"detail": "No centre is assigned to this account."},
                    status_code=403,
                )
            if request.url.path.startswith("/analytics"):
                lock_centre_query(request, centre_id)
            return await call_next(request)
        if role == ADMIN:
            if request.url.path in _SYSTEM_EXACT:
                return JSONResponse(
                    {"detail": "Only Superadmin can change system settings."},
                    status_code=403,
                )
            return await call_next(request)
        if role != SUPERADMIN:
            return JSONResponse({"detail": "Not signed in."}, status_code=401)
        return await call_next(request)
