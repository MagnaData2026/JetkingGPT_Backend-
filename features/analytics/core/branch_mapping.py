"""
LMS <-> CRM branch/centre name-and-id mapping, plus branch/centre filter lookups.

LMS `centers` and CRM `branch` use different ids and slightly different names for
the same physical centre — everything here resolves between the two.
"""
import datetime
import logging
import re

from features.analytics.core.db_connection import (
    _conn,
    _crm_conn,
    crm_db_configured,
    lms_db_configured,
)

logger = logging.getLogger(__name__)


def _normalize_branch_name(name: str) -> str:
    """Normalize LMS/CRM branch names for cross-db matching."""
    n = (name or "").strip().lower()
    if n.startswith("jetking "):
        n = n[8:]
    for suffix in (" learning centre", " learning center", " centre", " center"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return re.sub(r"\s+", " ", n).strip()


_CRM_BRANCH_MAP: dict[str, int] | None = None
_CRM_BRANCH_EXACT: dict[str, int] | None = None


def _load_crm_branch_maps() -> tuple[dict[str, int], dict[str, int]]:
    """Build normalized and exact LMS/CRM branch name → CRM id maps."""
    global _CRM_BRANCH_MAP, _CRM_BRANCH_EXACT
    if _CRM_BRANCH_MAP is not None and _CRM_BRANCH_EXACT is not None:
        return _CRM_BRANCH_MAP, _CRM_BRANCH_EXACT
    normalized: dict[str, int] = {}
    exact: dict[str, int] = {}
    try:
        with _crm_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id, name FROM branch WHERE name IS NOT NULL")
                for row in cur.fetchall():
                    bid = int(row["id"])
                    full = (row["name"] or "").strip()
                    if full:
                        exact[full] = bid
                    key = _normalize_branch_name(row["name"])
                    if key:
                        normalized[key] = bid
    except Exception:
        pass
    _CRM_BRANCH_MAP = normalized
    _CRM_BRANCH_EXACT = exact
    return normalized, exact


def _crm_branch_id_for_lms_name(lms_name: str) -> int | None:
    """Resolve one LMS center name to CRM branch id (exact name first, then normalized)."""
    _, exact = _load_crm_branch_maps()
    full = (lms_name or "").strip()
    if full in exact:
        return exact[full]
    normalized, _ = _load_crm_branch_maps()
    return normalized.get(_normalize_branch_name(full))


def lms_center_ids_to_crm_branch_ids(lms_center_ids: list[int] | None) -> list[int] | None:
    """Map LMS center ids (frontend filters) to CRM branch ids for enquiry queries."""
    if not lms_center_ids:
        return None
    crm_ids: list[int] = []
    ids = ",".join(str(int(i)) for i in lms_center_ids)
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT id, name FROM centers WHERE id IN ({ids}) AND deleted_at IS NULL"
            )
            for row in cur.fetchall():
                crm_id = _crm_branch_id_for_lms_name(row["name"])
                if crm_id:
                    crm_ids.append(crm_id)
    # Branch filter active but no CRM match → return sentinel so queries return zero rows
    if not crm_ids:
        return [-1]
    return crm_ids


def _crm_branch_clause(crm_branch_ids: list[int] | None, alias: str = "e") -> str:
    if not crm_branch_ids:
        return ""
    ids = ",".join(str(int(b)) for b in crm_branch_ids)
    return f"AND {alias}.branch_id IN ({ids})"


def lookup_center_by_keyword(keyword: str) -> dict | None:
    """Resolve partial branch name to LMS center {id, name}."""
    if not keyword or len(keyword.strip()) < 3:
        return None
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, name FROM centers WHERE deleted_at IS NULL "
                "AND name LIKE %s AND name NOT LIKE '%%TEST%%' AND name NOT LIKE '%%Dummy%%' "
                "ORDER BY name LIMIT 1",
                (f"%{keyword.strip()}%",),
            )
            row = cur.fetchone()
            return dict(row) if row else None


def short_branch_name(full_name: str) -> str:
    return (
        (full_name or "")
        .replace("Jetking ", "")
        .replace(" Learning Centre", "")
        .replace(" Learning Center", "")
    )


def find_centers_in_question(question: str) -> list[dict]:
    """Return LMS centers whose name tokens appear in the question (2+ for comparisons)."""
    import re

    q = (question or "").lower()
    if not q:
        return []

    # Generic branch breakdown — not named-centre comparison (e.g. "collection centre wise")
    if re.search(r"\b(centre|center|branch)\s+wise\b", q):
        return []
    if re.search(r"\b(by|per)\s+(centre|center|branch)(?:\s|$)", q):
        return []
    if re.search(r"\b(centre|center|branch)\s*[- ]?wise\b", q):
        return []

    _GENERIC_TOKENS = frozenset({
        "centre", "center", "branch", "learning", "jetking", "virtual", "nepal",
    })

    found: list[dict] = []
    seen: set[int] = set()
    for row in get_branches():
        short = short_branch_name(row["name"]).lower()
        tokens = {short}
        for part in short.replace("-", " ").split():
            if len(part) >= 4:
                tokens.add(part)
        matched = False
        for tok in tokens:
            if len(tok) < 4 or tok in _GENERIC_TOKENS:
                continue
            if re.search(rf"\b{re.escape(tok)}\b", q):
                matched = True
                break
        if matched:
            cid = int(row["id"])
            if cid not in seen:
                found.append({"id": cid, "name": row["name"]})
                seen.add(cid)
    return found


# ─── Filters ────────────────────────────────────────────────────────────────

_PRIORITY_CENTRE_NAMES = (
    "Jetking Dadar Learning Centre",
    "Jetking New Dadar Learning Centre",
)


def get_branches():
    """Return all active centres from LMS (covers both LMS + CRM since names match 1:1)."""
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, name
                FROM centers
                WHERE name NOT LIKE '%TEST%'
                  AND name NOT LIKE '%Dummy%'
                  AND deleted_at IS NULL
                ORDER BY name
            """)
            rows = cur.fetchall()
            by_name = {r["name"]: r for r in rows}
            for name in _PRIORITY_CENTRE_NAMES:
                if name in by_name:
                    continue
                cur.execute(
                    "SELECT id, name FROM centers WHERE name = %s AND deleted_at IS NULL LIMIT 1",
                    (name,),
                )
                extra = cur.fetchone()
                if extra:
                    rows.append(extra)
                    by_name[name] = extra
            priority = [by_name[n] for n in _PRIORITY_CENTRE_NAMES if n in by_name]
            priority_ids = {r["id"] for r in priority}
            rest = sorted(
                (r for r in rows if r["id"] not in priority_ids),
                key=lambda r: r["name"],
            )
            return priority + rest


def get_available_months():
    """Return distinct year-months that have collection data."""
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT
                    DATE_FORMAT(date_time, '%Y-%m') as value,
                    DATE_FORMAT(date_time, '%M %Y') as label
                FROM collections
                WHERE deleted_at IS NULL
                  AND date_time >= '2024-01-01'
                ORDER BY value DESC
                LIMIT 36
            """)
            return cur.fetchall()


# CRM has placeholder enquiry dates in 2029–2031. Do not use `<= NOW()`:
# the MySQL session is UTC while source timestamps are stored as IST wall-clock,
# so today's afternoon IST rows would be treated as "in the future".
_NOT_FAR_FUTURE = "DATE_ADD(NOW(), INTERVAL 2 DAY)"

_LMS_LATEST_QUERIES = (
    f"SELECT MAX(created_at) AS ts FROM student_admissions WHERE created_at < {_NOT_FAR_FUTURE}",
    f"SELECT MAX(date_time) AS ts FROM collections WHERE date_time < {_NOT_FAR_FUTURE}",
    f"SELECT MAX(created_at) AS ts FROM collections WHERE created_at < {_NOT_FAR_FUTURE}",
    f"SELECT MAX(created_at) AS ts FROM batches WHERE created_at < {_NOT_FAR_FUTURE}",
    f"SELECT MAX(created_at) AS ts FROM refunds WHERE created_at < {_NOT_FAR_FUTURE}",
    f"SELECT MAX(created_at) AS ts FROM writeoffs WHERE created_at < {_NOT_FAR_FUTURE}",
)

_CRM_LATEST_QUERIES = (
    f"SELECT MAX(created_at) AS ts FROM enquiries WHERE created_at < {_NOT_FAR_FUTURE}",
    f"SELECT MAX(created_at) AS ts FROM campaigns WHERE created_at < {_NOT_FAR_FUTURE}",
    f"SELECT MAX(created_at) AS ts FROM followups WHERE created_at < {_NOT_FAR_FUTURE}",
    f"SELECT MAX(created_at) AS ts FROM payments WHERE created_at < {_NOT_FAR_FUTURE}",
)


def _as_datetime(value):
    if value is None:
        return None
    if isinstance(value, datetime.datetime):
        return value
    if isinstance(value, datetime.date):
        return datetime.datetime.combine(value, datetime.time.min)
    return None


def _max_timestamp(conn, queries):
    latest = None
    for sql in queries:
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
                row = cur.fetchone() or {}
                candidate = _as_datetime(row.get("ts"))
        except Exception as exc:
            logger.debug("Latest-record query skipped (%s): %s", sql, exc)
            try:
                conn.rollback()
            except Exception:
                pass
            continue
        if candidate and (latest is None or candidate > latest):
            latest = candidate
    return latest


def get_latest_record_timestamps():
    """Return ISO timestamps of the newest LMS and CRM source rows."""
    result = {"lms": None, "crm": None}
    if lms_db_configured():
        with _conn() as conn:
            latest = _max_timestamp(conn, _LMS_LATEST_QUERIES)
            if latest:
                result["lms"] = latest.strftime("%Y-%m-%dT%H:%M:%S")
    if crm_db_configured():
        with _crm_conn() as conn:
            latest = _max_timestamp(conn, _CRM_LATEST_QUERIES)
            if latest:
                result["crm"] = latest.strftime("%Y-%m-%dT%H:%M:%S")
    return result
