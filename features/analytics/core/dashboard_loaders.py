"""
Analytics dashboard data loaders — the big per-tab aggregate queries
(Collection, Student, Course Revenue, Marketing, BEP, Comparison dashboards).

Each function returns the full KPI-tile + chart-series payload for one dashboard
tab. Used directly by the GET /analytics/{tab}/data REST endpoints in main.py,
and reused by the chat assistant's semantic layer as "dashboard loaders" when an
intent maps 1:1 to one of these.
"""
import copy
import functools
import threading
import time as _time
from datetime import datetime, timedelta

from features.analytics.core.db_connection import _conn, _crm_conn
from features.analytics.core.branch_mapping import (
    get_branches,
    short_branch_name,
    lms_center_ids_to_crm_branch_ids,
    _crm_branch_clause,
)
from features.analytics.core.time import rolling_last_12_iso, today_ist

# Daily student comparison chart only for short explicit From/To ranges.
# The default last-12 window is ~365 days and must stay monthly.
_DAILY_COMPARISON_MAX_DAYS = 62

# ─── Short-TTL cache ────────────────────────────────────────────────────────
# Dashboard tabs and the chat assistant both call these loaders for the same
# (branch_ids, months) within seconds of each other; a short TTL avoids
# redundant DB round-trips without risking stale dashboard numbers.
_LOADER_CACHE_TTL_SECONDS = 90
_loader_cache_lock = threading.Lock()
_loader_cache: dict[tuple, tuple[float, object]] = {}


def _ttl_cached(name: str):
    """Cache a (branch_ids, months) -> payload loader for _LOADER_CACHE_TTL_SECONDS."""
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(branch_ids=None, months=None, **kwargs):
            b_key = tuple(sorted(int(b) for b in branch_ids)) if branch_ids else ()
            m_key = tuple(sorted(months)) if months else ()
            extra_items = []
            for k, v in sorted(kwargs.items()):
                if v in (None, "", [], ()):
                    continue
                if isinstance(v, (list, tuple)):
                    extra_items.append((k, tuple(str(x) for x in v)))
                else:
                    extra_items.append((k, str(v)))
            extra = tuple(extra_items)
            # Empty period uses "today", so do not reuse yesterday's last-12 payload.
            if not months and not kwargs.get("filter_from") and not kwargs.get("filter_to"):
                extra = extra + (("_as_of", today_ist().isoformat()),)
            key = (name, b_key, m_key, extra)
            now = _time.monotonic()
            with _loader_cache_lock:
                hit = _loader_cache.get(key)
                if hit and now - hit[0] < _LOADER_CACHE_TTL_SECONDS:
                    return copy.deepcopy(hit[1])
            result = fn(branch_ids, months, **kwargs)
            with _loader_cache_lock:
                _loader_cache[key] = (now, result)
            return copy.deepcopy(result)
        return wrapper
    return decorator


def _safe_iso(value: str) -> str:
    text = str(value)[:10]
    datetime.strptime(text, "%Y-%m-%d")
    return text


def _months_covering(start_iso: str, end_excl_iso: str) -> list[str]:
    start = datetime.strptime(start_iso[:10], "%Y-%m-%d")
    last = datetime.strptime(end_excl_iso[:10], "%Y-%m-%d") - timedelta(days=1)
    out = []
    y, m = start.year, start.month
    while (y, m) <= (last.year, last.month):
        out.append(f"{y}-{m:02d}")
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return out


def resolve_period(
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    default_last_12: bool = False,
) -> tuple[list[str], str | None, str | None, bool]:
    """Return (sorted_months, start_iso, end_exclusive_iso, use_exact_days)."""
    raw_from = str(filter_from)[:10] if filter_from else ""
    raw_to = str(filter_to)[:10] if filter_to else ""
    if raw_from or raw_to:
        if raw_from and not raw_to:
            start = _safe_iso(raw_from)
            y, mo = int(start[:4]), int(start[5:7])
            mo += 1
            if mo > 12:
                mo, y = 1, y + 1
            end_excl = f"{y}-{mo:02d}-01"
        elif raw_to and not raw_from:
            start = raw_to[:7] + "-01"
            end_excl = (datetime.strptime(_safe_iso(raw_to), "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            a, b = (raw_from, raw_to) if raw_from <= raw_to else (raw_to, raw_from)
            start = _safe_iso(a)
            end_excl = (datetime.strptime(_safe_iso(b), "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        return _months_covering(start, end_excl), start, end_excl, True

    if not months and default_last_12:
        start, end_excl = rolling_last_12_iso()
        return _months_covering(start, end_excl), start, end_excl, True
    if not months:
        return [], None, None, False
    sorted_m = sorted(months)
    last = sorted_m[-1]
    yl, ml = int(last[:4]), int(last[5:7])
    ml += 1
    if ml > 12:
        ml, yl = 1, yl + 1
    return sorted_m, sorted_m[0] + "-01", f"{yl}-{ml:02d}-01", False


def ym_or_day_clause(
    col: str,
    sorted_m: list[str],
    start: str | None,
    end_excl: str | None,
    use_days: bool,
) -> str:
    if use_days and start and end_excl:
        return f"AND {col} >= '{_safe_iso(start)}' AND {col} < '{_safe_iso(end_excl)}'"
    if not sorted_m:
        return ""
    m_in = ",".join(f"'{m}'" for m in sorted_m)
    return f"AND DATE_FORMAT({col},'%Y-%m') IN ({m_in})"


def admitted_before_period(
    col: str,
    sorted_m: list[str],
    start: str | None,
    use_days: bool,
) -> str:
    if use_days and start:
        return f"AND {col} < '{_safe_iso(start)}'"
    if not sorted_m:
        return ""
    m_in = ",".join(f"'{m}'" for m in sorted_m)
    return f"AND DATE_FORMAT({col},'%Y-%m') NOT IN ({m_in})"


def _batch_running_clause(
    date_from: str | None,
    date_to: str | None,
    use_days: bool,
    alias: str = "",
) -> str:
    """Active now, or overlapping the selected From/To window.

    Period overlap uses planned dates (start_date/end_date) or actual dates
    (batch_actual_start/batch_approx_end), so delayed batches whose planned
    end is already past still count while they are running.
    """
    p = f"{alias}." if alias else ""
    if use_days and date_from and date_to:
        start = _safe_iso(date_from)
        end = _safe_iso(date_to)
        return f"""
          AND (
            ({p}start_date < '{end}' AND {p}end_date >= '{start}')
            OR (
              {p}batch_actual_start IS NOT NULL
              AND {p}batch_actual_start < '{end}'
              AND ({p}batch_approx_end IS NULL OR {p}batch_approx_end >= '{start}')
            )
          )
        """
    return f"AND {p}status = '1'"


def _batch_sql(batch_ids: list[int] | None) -> dict[str, str]:
    """SQL fragments that restrict LMS rows to selected batches. Empty if no filter."""
    keys = (
        "admission", "sa_id", "sa_id_bare", "c_adm", "co_adm",
        "r_adm", "w_adm", "w_bare", "batch_id", "b_id", "bs_batch",
        "student", "sa_student",
    )
    if not batch_ids:
        return {k: "" for k in keys}
    ids = ",".join(str(int(b)) for b in batch_ids)
    adm = (
        f"(SELECT admission_id FROM batch_students "
        f"WHERE batch_id IN ({ids}) AND admission_id IS NOT NULL)"
    )
    stu = f"(SELECT student_id FROM batch_students WHERE batch_id IN ({ids}))"
    return {
        "admission": f"AND admission_id IN {adm}",
        "sa_id": f"AND sa.id IN {adm}",
        "sa_id_bare": f"AND id IN {adm}",
        "c_adm": f"AND c.admission_id IN {adm}",
        "co_adm": f"AND co.admission_id IN {adm}",
        "r_adm": f"AND r.admission_id IN {adm}",
        "w_adm": f"AND w.admission_id IN {adm}",
        "w_bare": f"AND admission_id IN {adm}",
        "batch_id": f"AND id IN ({ids})",
        "b_id": f"AND b.id IN ({ids})",
        "bs_batch": f"AND bs.batch_id IN ({ids})",
        "student": f"AND student_id IN {stu}",
        "sa_student": f"AND sa.student_id IN {stu}",
    }


def get_batches_for_centers(center_ids: list[int] | None) -> list[dict]:
    """Batches at the selected LMS centres, for the dashboard Batch filter."""
    ids = [int(c) for c in (center_ids or [])]
    if not ids:
        return []
    in_ids = ",".join(str(i) for i in ids)
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT b.id, b.name, b.center_id, b.status, c.name AS centre_name
                FROM batches b
                JOIN centers c ON c.id = b.center_id
                WHERE b.deleted_at IS NULL
                  AND b.center_id IN ({in_ids})
                ORDER BY (b.status = '1') DESC, b.name
            """)
            rows = []
            for r in cur.fetchall():
                rows.append({
                    "id": r["id"],
                    "name": r["name"] or f"Batch {r['id']}",
                    "center_id": r["center_id"],
                    "status": r["status"],
                    "centre_name": short_branch_name(r["centre_name"] or ""),
                })
            return rows


def centers_from_branch_ids(branch_ids: list[int] | None) -> list[dict]:
    """Map UI LMS center_id filters to centre dicts for branch compare loaders."""
    if not branch_ids:
        return []
    by_id = {int(b["id"]): b for b in get_branches()}
    out: list[dict] = []
    for bid in branch_ids:
        row = by_id.get(int(bid))
        if row:
            out.append({"id": int(row["id"]), "name": row["name"]})
    return out


def get_branch_collection_compare_rows(
    centers: list[dict],
    months: list[str] | None,
) -> list[dict]:
    """Collection KPI per named centre — for side-by-side branch comparisons."""
    rows = []
    for center in centers:
        kpis = get_collection_data([int(center["id"])], months)["kpis"]
        rows.append({
            "branch": short_branch_name(center["name"]),
            "collection_lakhs": kpis["total_collection"],
        })
    rows.sort(key=lambda r: float(r.get("collection_lakhs") or 0), reverse=True)
    return rows


def get_branch_metric_compare_rows(
    centers: list[dict],
    months: list[str] | None,
    dashboard: str | None,
) -> list[dict]:
    """
    Branch-vs-branch comparison scoped to whichever dashboard tab asked —
    "compare the dashboard for X and Y" on the Student tab compares student
    counts, on Marketing compares leads, etc., instead of always defaulting
    to collection regardless of the active tab.

    Each loader below is the SAME one that dashboard tab's own REST endpoint
    uses, called per branch — this keeps branch-comparison numbers in parity
    with what that tab itself would show, the same way collection comparison
    already worked before this only covered the Collection tab.
    """
    dash = (dashboard or "collection").lower().replace("_", "-")

    if dash == "comparison":
        # The Comparison dashboard's own data is already one row per centre
        # with every metric — just filter it to the two named branches rather
        # than picking a single field.
        all_rows = get_comparison_data(None, months).get("data") or []
        center_ids = {int(c["id"]) for c in centers}
        return [r for r in all_rows if int(r.get("centre_id", -1)) in center_ids]

    # Resolved lazily (not at module import time) since these loader functions
    # are defined further down in this same module.
    sources = {
        "collection": (get_collection_data, "total_collection", "collection_lakhs"),
        "student": (get_student_data, "total_students", "total_students"),
        "marketing": (get_marketing_data, "total_leads", "leads"),
        "course-revenue": (get_course_revenue_data, "total_revenue", "revenue_lakhs"),
        "bep": (get_bep_data, "total_revenue", "revenue_lakhs"),
    }
    loader, src_field, out_field = sources.get(dash, sources["collection"])

    rows = []
    for center in centers:
        kpis = loader([int(center["id"])], months).get("kpis") or {}
        rows.append({
            "branch": short_branch_name(center["name"]),
            out_field: kpis.get(src_field, 0),
        })
    rows.sort(key=lambda r: float(r.get(out_field) or 0), reverse=True)
    return rows


@_ttl_cached("collection")
def get_collection_data(
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
    default_last_12: bool = False,
):
    """
    Returns:
      kpis        — dict with total/new/prev/registered counts & amounts
      monthly     — list of {month, amount_lakhs}
      fee_structure — list of {type, amount_lakhs, pct}

    Dashboard requests pass default_last_12=True so an empty date filter
    is the rolling last 12 months. Assistant all-time calls leave it False.
    """
    with _conn() as conn:
        with conn.cursor() as cur:
            # Build WHERE clauses
            branch_clause = ""
            if branch_ids:
                ids = ",".join(str(int(b)) for b in branch_ids)
                branch_clause = f"AND c.center_id IN ({ids})"
            bf = _batch_sql(batch_ids)

            sorted_m, start, end_excl, use_days = resolve_period(
                months, filter_from, filter_to, default_last_12=default_last_12
            )
            month_clause = ym_or_day_clause("c.date_time", sorted_m, start, end_excl, use_days)

            # ── KPIs ────────────────────────────────────────────────────────
            # Total collection (exclude refunds)
            cur.execute(f"""
                SELECT ROUND(SUM(c.amount)/100000, 2) as total_lakhs
                FROM collections c
                WHERE c.deleted_at IS NULL
                  AND c.payment_type NOT IN ('refund_payment')
                  {branch_clause} {month_clause} {bf['c_adm']}
            """)
            total_row = cur.fetchone()
            total_lakhs = total_row["total_lakhs"] or 0

            # New students — admitted in or after the collection month (incl. advance payments)
            cur.execute(f"""
                SELECT
                    COUNT(DISTINCT c.user_id)           AS student_count,
                    ROUND(SUM(c.amount)/100000, 2)      AS amount_lakhs
                FROM collections c
                JOIN student_admissions sa ON c.admission_id = sa.id
                WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
                  AND c.payment_type NOT IN ('refund_payment', 'registration_payment')
                  AND DATE_FORMAT(sa.created_at, '%Y-%m') >= DATE_FORMAT(c.date_time, '%Y-%m')
                  {branch_clause} {month_clause} {bf['c_adm']}
            """)
            new_row = cur.fetchone()

            # Previous students — admission created before the collection month
            cur.execute(f"""
                SELECT
                    COUNT(DISTINCT c.user_id)           AS student_count,
                    ROUND(SUM(c.amount)/100000, 2)      AS amount_lakhs
                FROM collections c
                JOIN student_admissions sa ON c.admission_id = sa.id
                WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
                  AND c.payment_type NOT IN ('refund_payment', 'registration_payment')
                  AND DATE_FORMAT(sa.created_at, '%Y-%m') < DATE_FORMAT(c.date_time, '%Y-%m')
                  {branch_clause} {month_clause} {bf['c_adm']}
            """)
            prev_row = cur.fetchone()

            # Registered students — only registration payments
            cur.execute(f"""
                SELECT
                    COUNT(DISTINCT c.user_id)       AS student_count,
                    ROUND(SUM(c.amount)/100000, 2)  AS amount_lakhs
                FROM collections c
                WHERE c.deleted_at IS NULL
                  AND c.payment_type = 'registration_payment'
                  {branch_clause} {month_clause} {bf['c_adm']}
            """)
            reg_row = cur.fetchone()

            kpis = {
                "total_collection":           total_lakhs,
                "new_student_count":          new_row["student_count"] or 0,
                "new_student_collection":     new_row["amount_lakhs"] or 0,
                "prev_student_count":         prev_row["student_count"] or 0,
                "prev_student_collection":    prev_row["amount_lakhs"] or 0,
                "registered_student_count":   reg_row["student_count"] or 0,
                "registered_student_collection": reg_row["amount_lakhs"] or 0,
            }

            # ── Monthly bar chart ────────────────────────────────────────────
            # branch_clause and month_clause reference c.* — rewrite for raw table
            monthly_branch = branch_clause.replace("c.center_id", "center_id")
            monthly_month  = month_clause.replace("c.date_time", "date_time")
            cur.execute(f"""
                SELECT
                    DATE_FORMAT(date_time, '%b') AS month_label,
                    DATE_FORMAT(date_time, '%Y-%m') AS month_key,
                    ROUND(SUM(amount)/100000, 2)    AS amount_lakhs
                FROM collections
                WHERE deleted_at IS NULL
                  AND payment_type NOT IN ('refund_payment')
                  {monthly_branch} {monthly_month} {bf['admission']}
                GROUP BY month_key, month_label
                ORDER BY month_key
            """)
            monthly = cur.fetchall()

            # ── Fee structure donut ──────────────────────────────────────────
            cur.execute(f"""
                SELECT
                    CASE WHEN sa.fee_type = '5' THEN 'Lumpsum' ELSE 'EMI' END AS fee_label,
                    ROUND(SUM(c.amount)/100000, 2) AS amount_lakhs
                FROM collections c
                JOIN student_admissions sa ON c.admission_id = sa.id
                WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
                  AND c.payment_type NOT IN ('refund_payment', 'registration_payment')
                  {branch_clause} {month_clause} {bf['c_adm']}
                GROUP BY fee_label
            """)
            fee_rows = cur.fetchall()
            fee_total = sum(r["amount_lakhs"] or 0 for r in fee_rows)
            fee_structure = [
                {
                    "name": r["fee_label"],
                    "value": r["amount_lakhs"] or 0,
                    "pct": round((r["amount_lakhs"] or 0) / fee_total * 100, 1) if fee_total else 0,
                }
                for r in fee_rows
            ]

            # ── Monthly collection details table ─────────────────────────────
            cur.execute(f"""
                SELECT
                    DATE_FORMAT(c.date_time, '%b %Y')   AS month_label,
                    DATE_FORMAT(c.date_time, '%Y-%m')   AS month_key,
                    COUNT(DISTINCT CASE
                        WHEN DATE_FORMAT(sa.created_at,'%Y-%m') >= DATE_FORMAT(c.date_time,'%Y-%m')
                        THEN c.user_id END)              AS new_count,
                    ROUND(SUM(CASE
                        WHEN DATE_FORMAT(sa.created_at,'%Y-%m') >= DATE_FORMAT(c.date_time,'%Y-%m')
                        THEN c.amount ELSE 0 END)/100000,2) AS new_lakhs,
                    COUNT(DISTINCT CASE
                        WHEN DATE_FORMAT(sa.created_at,'%Y-%m') < DATE_FORMAT(c.date_time,'%Y-%m')
                        THEN c.user_id END)              AS prev_count,
                    ROUND(SUM(CASE
                        WHEN DATE_FORMAT(sa.created_at,'%Y-%m') < DATE_FORMAT(c.date_time,'%Y-%m')
                        THEN c.amount ELSE 0 END)/100000,2) AS prev_lakhs,
                    ROUND(SUM(c.amount)/100000, 2)      AS total_lakhs
                FROM collections c
                JOIN student_admissions sa ON c.admission_id = sa.id
                WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
                  AND c.payment_type NOT IN ('refund_payment','registration_payment')
                  {branch_clause} {month_clause} {bf['c_adm']}
                GROUP BY month_key, month_label
                ORDER BY month_key
            """)
            monthly_details = [dict(r) for r in cur.fetchall()]

            # ── Centre-wise collection (horizontal bar — all centres sorted desc) ──
            cur.execute(f"""
                SELECT
                    c2.name AS centre_name,
                    ROUND(SUM(c.amount)/100000, 2) AS total_lakhs
                FROM collections c
                JOIN centers c2 ON c.center_id = c2.id
                WHERE c.deleted_at IS NULL
                  AND c.payment_type NOT IN ('refund_payment')
                  AND c2.name NOT LIKE '%TEST%'
                  AND c2.name NOT LIKE '%Dummy%'
                  AND c2.name NOT LIKE '%App Registration%'
                  AND c2.name NOT LIKE '%Can Tho%'
                  AND c2.name NOT LIKE '%Da Nang%'
                  AND c2.name NOT LIKE '%Danang%'
                  AND c2.name NOT LIKE '%Vietnam%'
                  AND c2.name NOT LIKE '%Infini%'
                  {monthly_branch} {monthly_month} {bf['c_adm']}
                GROUP BY c2.id, c2.name
                HAVING total_lakhs > 0
                ORDER BY total_lakhs DESC
            """)
            centre_rows = cur.fetchall()
            centre_data = [
                {
                    "centre": r["centre_name"]
                        .replace("Jetking ", "")
                        .replace(" Learning Centre", "")
                        .replace(" Learning Center", ""),
                    "total_lakhs": r["total_lakhs"] or 0,
                }
                for r in centre_rows
            ]

            return {
                "kpis": kpis,
                "monthly": [dict(r) for r in monthly],
                "fee_structure": fee_structure,
                "monthly_details": monthly_details,
                "centre_data": centre_data,
            }


_COLLECTION_KPI_METRICS = {
    "total_collection": {
        "title": "Total Collection",
        "note": "All collections in the period excluding refunds (includes registration payments).",
    },
    "new_student_count": {
        "title": "New Student",
        "note": "Distinct paying students whose admission month is on/after the payment month (excludes refund and registration payments).",
    },
    "new_student_collection": {
        "title": "New Student Collection",
        "note": "Collections from new students in the period (excludes refund and registration payments).",
    },
    "prev_student_count": {
        "title": "Previous Student",
        "note": "Distinct paying students whose admission month is before the payment month (excludes refund and registration payments).",
    },
    "prev_student_collection": {
        "title": "Previous Student Collection",
        "note": "Collections from previous students in the period (excludes refund and registration payments).",
    },
    "registered_student_count": {
        "title": "Registered Student",
        "note": "Distinct students with registration_payment in the period.",
    },
    "registered_student_collection": {
        "title": "Registered Student Collection",
        "note": "registration_payment amounts in the period.",
    },
}

_COLL_NEW = "DATE_FORMAT(sa.created_at,'%Y-%m') >= DATE_FORMAT(c.date_time,'%Y-%m')"
_COLL_PREV = "DATE_FORMAT(sa.created_at,'%Y-%m') < DATE_FORMAT(c.date_time,'%Y-%m')"
_COLL_PAY_EXCL = "c.payment_type NOT IN ('refund_payment','registration_payment')"


def get_collection_kpi_detail(
    metric: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    """Centre-wise breakdown for one Collection dashboard KPI."""
    key = (metric or "").strip()
    meta = _COLLECTION_KPI_METRICS.get(key)
    if not meta:
        raise ValueError(f"Unknown collection KPI metric: {metric}")

    sorted_m, date_from, date_to, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    m_clause = ym_or_day_clause("c.date_time", sorted_m, date_from, date_to, use_days)
    b_clause = _ids_clause(branch_ids, "c.center_id")
    bf = _batch_sql(batch_ids)

    def _rows(sql, params=None):
        # Do not pass empty args to pymysql — DATE_FORMAT('%Y-%m') would break.
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                out = []
                for r in cur.fetchall():
                    row = dict(r)
                    if "centre_name" in row:
                        row["centre"] = short_branch_name(row.pop("centre_name", "") or "")
                    out.append(row)
                return out

    def _one(sql, params=None):
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                return cur.fetchone() or {}

    def _pack(columns, rows, totals):
        return {
            "metric": key,
            "title": meta["title"],
            "note": meta["note"],
            "dimension_label": "Centre",
            "columns": columns,
            "rows": rows,
            "totals": totals,
        }

    if key == "total_collection":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(DISTINCT c.user_id) AS students,
                   ROUND(SUM(c.amount)/100000,2) AS collection_lakhs
            FROM collections c
            JOIN centers c2 ON c.center_id = c2.id
            WHERE c.deleted_at IS NULL
              AND c.payment_type NOT IN ('refund_payment')
              {m_clause} {b_clause} {bf['c_adm']}
            GROUP BY c.center_id, c2.name
            HAVING collection_lakhs > 0 OR students > 0
            ORDER BY collection_lakhs DESC, c2.name
        """)
        for r in rows:
            r["students"] = int(r.get("students") or 0)
            r["collection_lakhs"] = float(r.get("collection_lakhs") or 0)
        g = _one(f"""
            SELECT COUNT(DISTINCT c.user_id) AS students,
                   ROUND(SUM(c.amount)/100000,2) AS collection_lakhs
            FROM collections c
            WHERE c.deleted_at IS NULL
              AND c.payment_type NOT IN ('refund_payment')
              {m_clause} {b_clause} {bf['c_adm']}
        """)
        return _pack(
            [
                {"key": "collection_lakhs", "label": "Collection", "fmt": "lakhs"},
                {"key": "students", "label": "Students", "fmt": "count"},
            ],
            rows,
            {
                "collection_lakhs": float(g.get("collection_lakhs") or 0),
                "students": int(g.get("students") or 0),
            },
        )

    if key in ("registered_student_count", "registered_student_collection"):
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(DISTINCT c.user_id) AS students,
                   ROUND(SUM(c.amount)/100000,2) AS collection_lakhs
            FROM collections c
            JOIN centers c2 ON c.center_id = c2.id
            WHERE c.deleted_at IS NULL
              AND c.payment_type = 'registration_payment'
              {m_clause} {b_clause} {bf['c_adm']}
            GROUP BY c.center_id, c2.name
            HAVING collection_lakhs > 0 OR students > 0
            ORDER BY collection_lakhs DESC, students DESC, c2.name
        """)
        for r in rows:
            r["students"] = int(r.get("students") or 0)
            r["collection_lakhs"] = float(r.get("collection_lakhs") or 0)
        g = _one(f"""
            SELECT COUNT(DISTINCT c.user_id) AS students,
                   ROUND(SUM(c.amount)/100000,2) AS collection_lakhs
            FROM collections c
            WHERE c.deleted_at IS NULL
              AND c.payment_type = 'registration_payment'
              {m_clause} {b_clause} {bf['c_adm']}
        """)
        g_stu = int(g.get("students") or 0)
        g_col = float(g.get("collection_lakhs") or 0)
        if key == "registered_student_count":
            return _pack(
                [
                    {"key": "students", "label": "Students", "fmt": "count"},
                    {"key": "collection_lakhs", "label": "Collection", "fmt": "lakhs"},
                ],
                rows,
                {"students": g_stu, "collection_lakhs": g_col},
            )
        return _pack(
            [
                {"key": "collection_lakhs", "label": "Collection", "fmt": "lakhs"},
                {"key": "students", "label": "Students", "fmt": "count"},
            ],
            rows,
            {"collection_lakhs": g_col, "students": g_stu},
        )

    # New / previous student count & collection
    if key in (
        "new_student_count",
        "new_student_collection",
        "prev_student_count",
        "prev_student_collection",
    ):
        is_new = key.startswith("new_")
        seg = _COLL_NEW if is_new else _COLL_PREV
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(DISTINCT CASE WHEN {seg} THEN c.user_id END) AS students,
                   ROUND(SUM(CASE WHEN {seg} THEN c.amount ELSE 0 END)/100000,2) AS collection_lakhs
            FROM collections c
            JOIN student_admissions sa ON c.admission_id = sa.id
            JOIN centers c2 ON c.center_id = c2.id
            WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
              AND {_COLL_PAY_EXCL}
              {m_clause} {b_clause} {bf['c_adm']}
            GROUP BY c.center_id, c2.name
            HAVING students > 0 OR collection_lakhs > 0
            ORDER BY collection_lakhs DESC, students DESC, c2.name
        """)
        for r in rows:
            r["students"] = int(r.get("students") or 0)
            r["collection_lakhs"] = float(r.get("collection_lakhs") or 0)
        g = _one(f"""
            SELECT
                COUNT(DISTINCT CASE WHEN {seg} THEN c.user_id END) AS students,
                ROUND(SUM(CASE WHEN {seg} THEN c.amount ELSE 0 END)/100000,2) AS collection_lakhs
            FROM collections c
            JOIN student_admissions sa ON c.admission_id = sa.id
            WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
              AND {_COLL_PAY_EXCL}
              {m_clause} {b_clause} {bf['c_adm']}
        """)
        g_stu = int(g.get("students") or 0)
        g_col = float(g.get("collection_lakhs") or 0)
        if key.endswith("_count"):
            return _pack(
                [
                    {"key": "students", "label": "Students", "fmt": "count"},
                    {"key": "collection_lakhs", "label": "Collection", "fmt": "lakhs"},
                ],
                rows,
                {"students": g_stu, "collection_lakhs": g_col},
            )
        return _pack(
            [
                {"key": "collection_lakhs", "label": "Collection", "fmt": "lakhs"},
                {"key": "students", "label": "Students", "fmt": "count"},
            ],
            rows,
            {"collection_lakhs": g_col, "students": g_stu},
        )

    raise ValueError(f"Unknown collection KPI metric: {metric}")


# ─── Student Dashboard ───────────────────────────────────────────────────────

def _shift_iso_year(iso: str, years: int) -> str:
    d = datetime.strptime(str(iso)[:10], "%Y-%m-%d")
    try:
        return d.replace(year=d.year + years).strftime("%Y-%m-%d")
    except ValueError:
        return d.replace(year=d.year + years, day=28).strftime("%Y-%m-%d")


def _iso_date(val) -> str:
    if hasattr(val, "strftime"):
        return val.strftime("%Y-%m-%d")
    return str(val or "")[:10]


def _each_day(start_iso: str, end_excl_iso: str) -> list[str]:
    start = datetime.strptime(start_iso[:10], "%Y-%m-%d")
    end_excl = datetime.strptime(end_excl_iso[:10], "%Y-%m-%d")
    out = []
    while start < end_excl:
        out.append(start.strftime("%Y-%m-%d"))
        start += timedelta(days=1)
    return out


def get_student_comparison_series(
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
) -> list[dict]:
    """New-student comparison series. Daily grain only for short From/To ranges."""
    from features.analytics.core.time import last_n_months

    sorted_m, cmp_start, cmp_to_excl, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    if use_days and cmp_start and cmp_to_excl:
        span = (
            datetime.strptime(cmp_to_excl, "%Y-%m-%d")
            - datetime.strptime(cmp_start, "%Y-%m-%d")
        ).days
        if span > _DAILY_COMPARISON_MAX_DAYS:
            use_days = False
            if not months:
                sorted_m = _months_covering(cmp_start, cmp_to_excl)
    if not sorted_m:
        sorted_m = last_n_months(12)

    b_clause_sa = ""
    if branch_ids:
        b_clause_sa = f"AND center_id IN ({','.join(str(int(b)) for b in branch_ids)})"
    bf = _batch_sql(batch_ids)

    rows = []
    with _conn() as conn:
        with conn.cursor() as cur:
            if use_days and cmp_start and cmp_to_excl:
                cur.execute(f"""
                    SELECT DATE(created_at) AS day_key, COUNT(DISTINCT student_id) AS count
                    FROM student_admissions
                    WHERE deleted_at IS NULL
                      AND created_at >= %s AND created_at < %s
                      {b_clause_sa} {bf['sa_id_bare']}
                    GROUP BY DATE(created_at)
                    ORDER BY day_key
                """, (cmp_start, cmp_to_excl))
                curr_rows = {_iso_date(r["day_key"]): r for r in cur.fetchall()}

                cur.execute(f"""
                    SELECT DATE(created_at) AS day_key, COUNT(DISTINCT student_id) AS count
                    FROM student_admissions
                    WHERE deleted_at IS NULL
                      AND created_at >= %s AND created_at < %s
                      {b_clause_sa} {bf['sa_id_bare']}
                    GROUP BY DATE(created_at)
                    ORDER BY day_key
                """, (_shift_iso_year(cmp_start, -1), _shift_iso_year(cmp_to_excl, -1)))
                prev_rows = {_iso_date(r["day_key"]): r for r in cur.fetchall()}

                for day in _each_day(cmp_start, cmp_to_excl):
                    prev_day = _shift_iso_year(day, -1)
                    dmy = datetime.strptime(day, "%Y-%m-%d").strftime("%d/%m/%Y")
                    prev_dmy = datetime.strptime(prev_day, "%Y-%m-%d").strftime("%d/%m/%Y")
                    rows.append({
                        "grain": "day",
                        "month": dmy,
                        "month_key": day,
                        "current_year": int(curr_rows.get(day, {}).get("count") or 0),
                        "prev_year": int(prev_rows.get(prev_day, {}).get("count") or 0),
                        "current_label": dmy,
                        "prev_label": prev_dmy,
                        "axis_label": dmy,
                    })
                return rows

            months_clause_sa = f"AND DATE_FORMAT(created_at,'%Y-%m') IN ({','.join(repr(m) for m in sorted_m)})"
            prev_months = [f"{int(m[:4])-1}-{m[5:]}" for m in sorted_m]
            prev_months_clause = f"AND DATE_FORMAT(created_at,'%Y-%m') IN ({','.join(repr(m) for m in prev_months)})"
            cur.execute(f"""
                SELECT DATE_FORMAT(created_at,'%Y-%m') as month_key,
                       COUNT(DISTINCT student_id) as count
                FROM student_admissions
                WHERE deleted_at IS NULL {months_clause_sa} {b_clause_sa} {bf['sa_id_bare']}
                GROUP BY month_key ORDER BY month_key
            """)
            curr_rows = {r["month_key"]: r for r in cur.fetchall()}
            cur.execute(f"""
                SELECT DATE_FORMAT(created_at,'%Y-%m') as month_key,
                       COUNT(DISTINCT student_id) as count
                FROM student_admissions
                WHERE deleted_at IS NULL {prev_months_clause} {b_clause_sa} {bf['sa_id_bare']}
                GROUP BY month_key ORDER BY month_key
            """)
            prev_rows = {r["month_key"]: r for r in cur.fetchall()}
            for mk in sorted_m:
                lbl = datetime.strptime(f"{mk}-01", "%Y-%m-%d").strftime("%b")
                year_lbl = datetime.strptime(f"{mk}-01", "%Y-%m-%d").strftime("%b %Y")
                prev_key = f"{int(mk[:4])-1}-{mk[5:]}"
                rows.append({
                    "grain": "month",
                    "month": lbl,
                    "month_key": mk,
                    "current_year": int(curr_rows.get(mk, {}).get("count") or 0),
                    "prev_year": int(prev_rows.get(prev_key, {}).get("count") or 0),
                    "current_label": year_lbl,
                    "prev_label": datetime.strptime(f"{prev_key}-01", "%Y-%m-%d").strftime("%b %Y"),
                })
    return rows


@_ttl_cached("student")
def get_student_data(
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    from datetime import date, timedelta

    with _conn() as conn:
        with conn.cursor() as cur:
            # Build branch clauses
            b_clause = ""
            if branch_ids:
                ids = ",".join(str(int(b)) for b in branch_ids)
                b_clause = f"AND center_id IN ({ids})"
            b_clause_sa = b_clause
            bf = _batch_sql(batch_ids)

            sorted_m, date_from, date_to, use_days = resolve_period(
                months, filter_from, filter_to, default_last_12=True
            )

            # ── KPIs ─────────────────────────────────────────────────────────
            # Total new students in period
            cur.execute(f"""
                SELECT COUNT(DISTINCT student_id) as cnt
                FROM student_admissions
                WHERE deleted_at IS NULL
                  AND created_at >= %s AND created_at < %s
                  {b_clause_sa} {bf['sa_id_bare']}
            """, (date_from, date_to))
            new_students = (cur.fetchone() or {}).get("cnt", 0)

            # Previous students (admitted before period, paid in period)
            cur.execute(f"""
                SELECT COUNT(DISTINCT c.user_id) as cnt
                FROM collections c
                JOIN student_admissions sa ON c.admission_id = sa.id
                WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
                  AND c.date_time >= %s AND c.date_time < %s
                  AND sa.created_at < %s
                  AND c.payment_type NOT IN ('refund_payment','registration_payment')
                  {'AND c.center_id IN (' + ','.join(str(int(b)) for b in branch_ids) + ')' if branch_ids else ''}
                  {bf['c_adm']}
            """, (date_from, date_to, date_from))
            prev_students = (cur.fetchone() or {}).get("cnt", 0)

            total_students = new_students + prev_students

            # Dropouts = status='4' (cancelled/dropped)
            # New Dropouts — admitted in period, then dropped
            cur.execute(f"""
                SELECT COUNT(*) as cnt,
                       ROUND(SUM(COALESCE(pending_payment,0))/100000,2) as lakhs
                FROM student_admissions
                WHERE deleted_at IS NULL AND status = '4'
                  AND created_at >= %s AND created_at < %s
                  {b_clause_sa} {bf['sa_id_bare']}
            """, (date_from, date_to))
            r = cur.fetchone() or {}
            new_dropout_count = r.get("cnt", 0)
            new_dropout_lakhs = r.get("lakhs") or 0

            # Previous Dropouts — admitted before period, status=4
            cur.execute(f"""
                SELECT COUNT(*) as cnt,
                       ROUND(SUM(COALESCE(pending_payment,0))/100000,2) as lakhs
                FROM student_admissions
                WHERE deleted_at IS NULL AND status = '4'
                  AND created_at < %s
                  {b_clause_sa} {bf['sa_id_bare']}
            """, (date_from,))
            r = cur.fetchone() or {}
            prev_dropout_count = r.get("cnt", 0)
            prev_dropout_lakhs = r.get("lakhs") or 0

            # Bad Debt Recovered = approved writeoffs (not receipt-month scoped —
            # recoveries are recorded when approved, often outside the selected period)
            recovered_date_sql = ym_or_day_clause("created_at", sorted_m, date_from, date_to, use_days) if use_days else ""
            cur.execute(f"""
                SELECT COUNT(*) as cnt,
                       ROUND(SUM(COALESCE(amount,0))/100000,2) as lakhs
                FROM writeoffs
                WHERE deleted_at IS NULL AND status = 1
                  {recovered_date_sql}
                  {'AND center_id IN (' + ','.join(str(int(b)) for b in branch_ids) + ')' if branch_ids else ''}
                  {bf['w_bare']}
            """)
            r = cur.fetchone() or {}
            recovered_count = r.get("cnt", 0)
            recovered_lakhs = r.get("lakhs") or 0

            # New Dropouts Recovered = refunds in period for new-period students
            cur.execute(f"""
                SELECT COUNT(*) as cnt,
                       ROUND(SUM(COALESCE(r.amount,0))/100000,2) as lakhs
                FROM refunds r
                JOIN student_admissions sa ON r.admission_id = sa.id
                WHERE r.deleted_at IS NULL
                  AND sa.created_at >= %s AND sa.created_at < %s
                  AND r.created_at >= %s AND r.created_at < %s
                  {'AND sa.center_id IN (' + ','.join(str(int(b)) for b in branch_ids) + ')' if branch_ids else ''}
                  {bf['r_adm']}
            """, (date_from, date_to, date_from, date_to))
            r = cur.fetchone() or {}
            new_rec_count = r.get("cnt", 0)
            new_rec_lakhs = r.get("lakhs") or 0

            # Centre Capacity stays a current snapshot of active batches (status=1)
            cur.execute(f"""
                SELECT COALESCE(SUM(student_capacity),0) as cap
                FROM batches
                WHERE deleted_at IS NULL AND status = '1'
                  {'AND center_id IN (' + ','.join(str(int(b)) for b in branch_ids) + ')' if branch_ids else ''}
                  {bf['batch_id']}
            """)
            centre_capacity = (cur.fetchone() or {}).get("cap", 0) or 0

            # Active batches / delays: status=1 now, or overlapping From/To when a date filter is applied
            running = _batch_running_clause(date_from, date_to, use_days)
            cur.execute(f"""
                SELECT COUNT(*) AS active_batches,
                       SUM(CASE WHEN CAST(delay_in_days AS SIGNED) > 0 THEN 1 ELSE 0 END) AS batch_delays
                FROM batches
                WHERE deleted_at IS NULL
                  {running}
                  {'AND center_id IN (' + ','.join(str(int(b)) for b in branch_ids) + ')' if branch_ids else ''}
                  {bf['batch_id']}
            """)
            batch_row = cur.fetchone() or {}
            active_batches = int(batch_row.get("active_batches") or 0)
            batch_delays = int(batch_row.get("batch_delays") or 0)

            cur.execute(f"""
                SELECT COUNT(DISTINCT bs.student_id) AS enrolled_in_batches
                FROM batch_students bs
                JOIN batches b ON bs.batch_id = b.id
                WHERE b.deleted_at IS NULL AND b.status = '1'
                  {'AND b.center_id IN (' + ','.join(str(int(b)) for b in branch_ids) + ')' if branch_ids else ''}
                  {bf['bs_batch']}
            """)
            enrolled_in_batches = int((cur.fetchone() or {}).get("enrolled_in_batches", 0) or 0)
            capacity_util = round(enrolled_in_batches / centre_capacity * 100, 1) if centre_capacity else 0

            # Net Active Students
            cur.execute(f"""
                SELECT COUNT(DISTINCT student_id) as cnt
                FROM student_admissions
                WHERE deleted_at IS NULL
                  AND status NOT IN ('4','8','11','20')
                  {b_clause_sa} {bf['sa_id_bare']}
            """)
            net_active = (cur.fetchone() or {}).get("cnt", 0)

            kpis = {
                "total_students":         total_students,
                "new_students":           new_students,
                "prev_students":          prev_students,
                "prev_dropout_count":     prev_dropout_count,
                "prev_dropout_lakhs":     prev_dropout_lakhs,
                "recovered_count":        recovered_count,
                "recovered_lakhs":        recovered_lakhs,
                "new_dropout_count":      new_dropout_count,
                "new_dropout_lakhs":      new_dropout_lakhs,
                "new_recovered_count":    new_rec_count,
                "new_recovered_lakhs":    new_rec_lakhs,
                "centre_capacity":        int(centre_capacity),
                "active_batches":         active_batches,
                "batch_delays":           batch_delays,
                "capacity_util":          capacity_util,
                "net_active_students":    net_active,
            }

            att_date_col = "COALESCE(s.`date`, DATE(s.attendance_date), DATE(a.created_at))"
            att_period = ym_or_day_clause(att_date_col, sorted_m, date_from, date_to, use_days)
            att_centre_sql = (
                f"AND a.center_id IN ({','.join(str(int(b)) for b in branch_ids)})"
                if branch_ids else ""
            )
            att_batch_sql = (
                f"AND a.batch_id IN ({','.join(str(int(b)) for b in batch_ids)})"
                if batch_ids else ""
            )
            att_where = f"""
                WHERE a.deleted_at IS NULL
                  {att_period} {att_centre_sql} {att_batch_sql}
            """
            cur.execute(f"""
                SELECT COUNT(DISTINCT a.student_id) AS total_students,
                       COUNT(*) AS total_marks,
                       ROUND(SUM(a.attendance = 1) / NULLIF(COUNT(*), 0) * 100, 1) AS present_pct,
                       ROUND(SUM(a.attendance = 2) / NULLIF(COUNT(*), 0) * 100, 1) AS absent_pct
                FROM attendances a
                LEFT JOIN batch_sessions s ON a.session_id = s.id
                {att_where}
            """)
            att = cur.fetchone() or {}
            kpis["att_total_students"] = int(att.get("total_students") or 0)
            kpis["att_present_pct"] = float(att.get("present_pct") or 0)
            kpis["att_absent_pct"] = float(att.get("absent_pct") or 0)

            cur.execute(f"""
                SELECT c2.name AS centre_name,
                       COUNT(DISTINCT a.student_id) AS total_students,
                       ROUND(SUM(a.attendance = 1) / NULLIF(COUNT(*), 0) * 100, 1) AS present_pct,
                       ROUND(SUM(a.attendance = 2) / NULLIF(COUNT(*), 0) * 100, 1) AS absent_pct
                FROM attendances a
                LEFT JOIN batch_sessions s ON a.session_id = s.id
                JOIN centers c2 ON a.center_id = c2.id
                {att_where}
                  AND c2.name NOT LIKE '%%TEST%%' AND c2.name NOT LIKE '%%Dummy%%'
                  AND c2.name NOT LIKE '%%App Registration%%'
                GROUP BY a.center_id, c2.name
                HAVING total_students > 0
                ORDER BY total_students DESC
            """)
            attendance_by_centre = []
            for r in cur.fetchall():
                attendance_by_centre.append({
                    "centre": short_branch_name(r["centre_name"] or ""),
                    "total_students": int(r["total_students"] or 0),
                    "present_pct": float(r["present_pct"] or 0),
                    "absent_pct": float(r["absent_pct"] or 0),
                })

            # ── New students vs last year (months; date-filter series is applied in the API) ─
            monthly_comparison = get_student_comparison_series(
                branch_ids, sorted_m, filter_from, filter_to, batch_ids
            )

            # ── Bad Debt & Dropout by Centre ─────────────────────────────────
            cur.execute(f"""
                SELECT c2.name AS centre_name,
                       COUNT(sa.id) AS dropout_count,
                       ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS dropout_lakhs
                FROM student_admissions sa
                JOIN centers c2 ON sa.center_id = c2.id
                WHERE sa.deleted_at IS NULL AND sa.status = '4'
                  AND c2.name NOT LIKE '%TEST%' AND c2.name NOT LIKE '%Dummy%'
                  AND c2.name NOT LIKE '%App Registration%'
                  {b_clause_sa} {bf['sa_id']}
                GROUP BY sa.center_id, c2.name
                HAVING dropout_lakhs > 0
                ORDER BY dropout_lakhs DESC
                LIMIT 15
            """)
            dropout_rows = cur.fetchall()
            centre_ids_dropout = set()
            dropout_by_centre = {}
            for r in dropout_rows:
                short = r["centre_name"].replace("Jetking ","").replace(" Learning Centre","").replace(" Learning Center","")
                dropout_by_centre[short] = r["dropout_lakhs"]
                centre_ids_dropout.add(r["centre_name"])

            # Recovered (writeoffs) for same centres
            if centre_ids_dropout:
                quoted = ",".join(f"'{n}'" for n in centre_ids_dropout)
                cur.execute(f"""
                    SELECT c2.name AS centre_name,
                           ROUND(SUM(COALESCE(w.amount,0))/100000,2) AS recovered_lakhs
                    FROM writeoffs w
                    JOIN centers c2 ON w.center_id = c2.id
                    WHERE w.deleted_at IS NULL AND w.status = 1
                      AND c2.name IN ({quoted})
                      {bf['w_adm']}
                    GROUP BY c2.name
                """)
                rec_by_centre = {}
                for r in cur.fetchall():
                    short = r["centre_name"].replace("Jetking ","").replace(" Learning Centre","").replace(" Learning Center","")
                    rec_by_centre[short] = r["recovered_lakhs"]
            else:
                rec_by_centre = {}

            bad_debt_chart = [
                {
                    "centre":          name,
                    "dropout_lakhs":   dropout_by_centre.get(name, 0),
                    "recovered_lakhs": rec_by_centre.get(name, 0),
                }
                for name in dropout_by_centre
            ]

            # ── Quarterly Revenue & Student Count ────────────────────────────
            # Use the same date range but group by calendar quarter
            b_clause_col = ""
            if branch_ids:
                b_clause_col = f"AND center_id IN ({','.join(str(int(b)) for b in branch_ids)})"

            cur.execute(f"""
                SELECT
                    CONCAT(YEAR(date_time), '-Q', QUARTER(date_time)) AS quarter,
                    YEAR(date_time)    AS yr,
                    QUARTER(date_time) AS q,
                    ROUND(SUM(amount)/100000, 2) AS revenue_lakhs,
                    COUNT(DISTINCT user_id)       AS student_count
                FROM collections
                WHERE deleted_at IS NULL
                  AND payment_type NOT IN ('refund_payment')
                  AND date_time >= %s AND date_time < %s
                  {b_clause_col} {bf['admission']}
                GROUP BY yr, q, quarter
                ORDER BY yr, q
            """, (date_from, date_to))
            quarterly_data = [dict(r) for r in cur.fetchall()]

            return {
                "kpis":               kpis,
                "monthly_comparison": monthly_comparison,
                "bad_debt_chart":     bad_debt_chart,
                "quarterly_data":     quarterly_data,
                "attendance_by_centre": attendance_by_centre,
            }


_STUDENT_KPI_METRICS = {
    "total_students":      {"title": "Total Students", "note": "New students in the period plus previous students who paid in the period."},
    "new_students":        {"title": "New Students", "note": "Admitted in the selected period."},
    "prev_students":       {"title": "Previous Students", "note": "Admitted before the period, with a collection in the period."},
    "prev_dropout":        {"title": "Previous Bad Debt / Dropouts", "note": "Dropouts admitted before the selected period."},
    "recovered":           {"title": "Bad Debt / Dropouts Recovered", "note": "Approved write-offs (not limited to the selected month range)."},
    "new_dropout":         {"title": "New Dropouts", "note": "Dropouts admitted in the selected period."},
    "new_recovered":       {"title": "New Dropouts Recovered", "note": "Refunds in the period for students admitted in the period."},
    "centre_capacity":     {"title": "Centre Capacity", "note": "Seats in active batches (not limited to the selected month range)."},
    "active_batches":      {"title": "No. of Batches Active / Running", "note": "With no date filter: currently active batches (status 1). With From/To: batches whose planned or actual dates overlap the selected period."},
    "batch_delays":        {"title": "No. of Batch Delays", "note": "Active/running batches (same period rule) whose delay in days is greater than zero."},
    "capacity_util":       {"title": "Capacity Utilization %", "note": "Students enrolled in active batches divided by centre capacity. Not limited to the selected month range. This is not Net Active Students."},
    "net_active_students": {"title": "Net Active Students", "note": "Active admissions (not limited to the selected month range)."},
    "attendance":          {"title": "Attendance Tracking", "note": "Present = attendance code 1, Absent = code 2. Percentages are of all attendance marks in the period. Late, leave, break, and other codes are excluded from both percentages."},
}


def _student_period(
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
) -> tuple[list[str], str, str, bool]:
    sorted_m, date_from, date_to, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    return sorted_m, date_from, date_to, use_days


def _ids_clause(branch_ids: list[int] | None, col: str) -> str:
    if not branch_ids:
        return ""
    ids = ",".join(str(int(b)) for b in branch_ids)
    return f"AND {col} IN ({ids})"


def get_student_kpi_detail(
    metric: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    """Centre-wise breakdown for one Student dashboard KPI, same filters as the tile."""
    key = (metric or "").strip()
    meta = _STUDENT_KPI_METRICS.get(key)
    if not meta:
        raise ValueError(f"Unknown student KPI metric: {metric}")

    sorted_m, date_from, date_to, use_days = _student_period(months, filter_from, filter_to)
    b_sa = _ids_clause(branch_ids, "sa.center_id")
    b_sa_bare = _ids_clause(branch_ids, "center_id")
    b_c = _ids_clause(branch_ids, "c.center_id")
    b_w = _ids_clause(branch_ids, "w.center_id")
    b_bat = _ids_clause(branch_ids, "b.center_id")
    bf = _batch_sql(batch_ids)

    def _rows(sql, params=None):
        # Do not pass empty args to pymysql — DATE_FORMAT('%Y-%m') would break.
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                out = []
                for r in cur.fetchall():
                    row = dict(r)
                    row["centre"] = short_branch_name(row.pop("centre_name", "") or "")
                    if "cnt" in row:
                        row["count"] = row.pop("cnt")
                    out.append(row)
                return out

    def _scalar(sql, params=None):
        """Single COUNT matching KPI card (global DISTINCT, not sum of centres)."""
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                row = cur.fetchone() or {}
                return int(row.get("cnt") or 0)

    def _pack(columns, rows, totals=None):
        if totals is None:
            totals = {}
            for col in columns:
                k = col["key"]
                if col.get("fmt") == "lakhs":
                    totals[k] = round(sum(float(r.get(k) or 0) for r in rows), 2)
                else:
                    totals[k] = int(sum(int(r.get(k) or 0) for r in rows))
        return {
            "metric": key,
            "title": meta["title"],
            "note": meta["note"],
            "columns": columns,
            "rows": rows,
            "totals": totals,
        }

    if key == "new_students":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT sa.student_id) AS cnt
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              AND sa.created_at >= %s AND sa.created_at < %s
              {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING cnt > 0
            ORDER BY cnt DESC, c2.name
        """, (date_from, date_to))
        # Same global DISTINCT as Student KPI card (do not sum centre rows)
        kpi_total = _scalar(f"""
            SELECT COUNT(DISTINCT student_id) AS cnt
            FROM student_admissions
            WHERE deleted_at IS NULL
              AND created_at >= %s AND created_at < %s
              {b_sa_bare} {bf['sa_id_bare']}
        """, (date_from, date_to))
        return _pack(
            [{"key": "count", "label": "Students", "fmt": "count"}],
            rows,
            totals={"count": kpi_total},
        )

    if key == "prev_students":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT c.user_id) AS cnt
            FROM collections c
            JOIN student_admissions sa ON c.admission_id = sa.id
            JOIN centers c2 ON c.center_id = c2.id
            WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
              AND c.date_time >= %s AND c.date_time < %s
              AND sa.created_at < %s
              AND c.payment_type NOT IN ('refund_payment','registration_payment')
              {b_c} {bf['c_adm']}
            GROUP BY c.center_id, c2.name
            HAVING cnt > 0
            ORDER BY cnt DESC, c2.name
        """, (date_from, date_to, date_from))
        kpi_total = _scalar(f"""
            SELECT COUNT(DISTINCT c.user_id) AS cnt
            FROM collections c
            JOIN student_admissions sa ON c.admission_id = sa.id
            WHERE c.deleted_at IS NULL AND sa.deleted_at IS NULL
              AND c.date_time >= %s AND c.date_time < %s
              AND sa.created_at < %s
              AND c.payment_type NOT IN ('refund_payment','registration_payment')
              {b_c} {bf['c_adm']}
        """, (date_from, date_to, date_from))
        return _pack(
            [{"key": "count", "label": "Students", "fmt": "count"}],
            rows,
            totals={"count": kpi_total},
        )

    if key == "total_students":
        new_detail = get_student_kpi_detail(
            "new_students", branch_ids, months, filter_from, filter_to, batch_ids
        )
        prev_detail = get_student_kpi_detail(
            "prev_students", branch_ids, months, filter_from, filter_to, batch_ids
        )
        new_rows = {r["centre"]: r["count"] for r in new_detail["rows"]}
        prev_rows = {r["centre"]: r["count"] for r in prev_detail["rows"]}
        centres = sorted(
            set(new_rows) | set(prev_rows),
            key=lambda n: -((new_rows.get(n) or 0) + (prev_rows.get(n) or 0)),
        )
        rows = [{
            "centre": name,
            "new_count": int(new_rows.get(name) or 0),
            "prev_count": int(prev_rows.get(name) or 0),
            "count": int(new_rows.get(name) or 0) + int(prev_rows.get(name) or 0),
        } for name in centres]
        new_total = int((new_detail.get("totals") or {}).get("count") or 0)
        prev_total = int((prev_detail.get("totals") or {}).get("count") or 0)
        return _pack(
            [
                {"key": "new_count", "label": "New", "fmt": "count"},
                {"key": "prev_count", "label": "Previous", "fmt": "count"},
                {"key": "count", "label": "Total", "fmt": "count"},
            ],
            rows,
            totals={
                "new_count": new_total,
                "prev_count": prev_total,
                "count": new_total + prev_total,
            },
        )

    if key == "new_dropout":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(*) AS cnt,
                   ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS lakhs
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL AND sa.status = '4'
              AND sa.created_at >= %s AND sa.created_at < %s
              {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING cnt > 0
            ORDER BY lakhs DESC, cnt DESC, c2.name
        """, (date_from, date_to))
        return _pack([
            {"key": "count", "label": "Count", "fmt": "count"},
            {"key": "lakhs", "label": "Amount", "fmt": "lakhs"},
        ], rows)

    if key == "prev_dropout":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(*) AS cnt,
                   ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS lakhs
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL AND sa.status = '4'
              AND sa.created_at < %s
              {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING cnt > 0
            ORDER BY lakhs DESC, cnt DESC, c2.name
        """, (date_from,))
        return _pack([
            {"key": "count", "label": "Count", "fmt": "count"},
            {"key": "lakhs", "label": "Amount", "fmt": "lakhs"},
        ], rows)

    if key == "recovered":
        rec_date = ym_or_day_clause("w.created_at", sorted_m, date_from, date_to, use_days) if use_days else ""
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(*) AS cnt,
                   ROUND(SUM(COALESCE(w.amount,0))/100000,2) AS lakhs
            FROM writeoffs w
            JOIN centers c2 ON w.center_id = c2.id
            WHERE w.deleted_at IS NULL AND w.status = 1
              {rec_date}
              {b_w} {bf['w_adm']}
            GROUP BY w.center_id, c2.name
            HAVING cnt > 0
            ORDER BY lakhs DESC, cnt DESC, c2.name
        """)
        return _pack([
            {"key": "count", "label": "Count", "fmt": "count"},
            {"key": "lakhs", "label": "Amount", "fmt": "lakhs"},
        ], rows)

    if key == "new_recovered":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(*) AS cnt,
                   ROUND(SUM(COALESCE(r.amount,0))/100000,2) AS lakhs
            FROM refunds r
            JOIN student_admissions sa ON r.admission_id = sa.id
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE r.deleted_at IS NULL
              AND sa.created_at >= %s AND sa.created_at < %s
              AND r.created_at >= %s AND r.created_at < %s
              {b_sa} {bf['r_adm']}
            GROUP BY sa.center_id, c2.name
            HAVING cnt > 0
            ORDER BY lakhs DESC, cnt DESC, c2.name
        """, (date_from, date_to, date_from, date_to))
        return _pack([
            {"key": "count", "label": "Count", "fmt": "count"},
            {"key": "lakhs", "label": "Amount", "fmt": "lakhs"},
        ], rows)

    if key == "centre_capacity":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COALESCE(SUM(b.student_capacity),0) AS cnt
            FROM batches b
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['b_id']}
            GROUP BY b.center_id, c2.name
            HAVING cnt > 0
            ORDER BY cnt DESC, c2.name
        """)
        return _pack([{"key": "count", "label": "Seats", "fmt": "count"}], rows)

    if key == "active_batches":
        running = _batch_running_clause(date_from, date_to, use_days, alias="b")
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(*) AS cnt
            FROM batches b
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL
              {running}
              {b_bat} {bf['b_id']}
            GROUP BY b.center_id, c2.name
            HAVING cnt > 0
            ORDER BY cnt DESC, c2.name
        """)
        return _pack([{"key": "count", "label": "Batches", "fmt": "count"}], rows)

    if key == "batch_delays":
        running = _batch_running_clause(date_from, date_to, use_days, alias="b")
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(*) AS cnt
            FROM batches b
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL
              {running}
              AND CAST(b.delay_in_days AS SIGNED) > 0
              {b_bat} {bf['b_id']}
            GROUP BY b.center_id, c2.name
            HAVING cnt > 0
            ORDER BY cnt DESC, c2.name
        """)
        return _pack([{"key": "count", "label": "Delayed batches", "fmt": "count"}], rows)

    if key == "capacity_util":
        cap_rows = _rows(f"""
            SELECT c2.name AS centre_name, COALESCE(SUM(b.student_capacity),0) AS seats
            FROM batches b
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['b_id']}
            GROUP BY b.center_id, c2.name
        """)
        enr_rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT bs.student_id) AS enrolled
            FROM batch_students bs
            JOIN batches b ON bs.batch_id = b.id
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['bs_batch']}
            GROUP BY b.center_id, c2.name
        """)
        by_centre = {}
        for r in cap_rows:
            by_centre[r["centre"]] = {
                "centre": r["centre"],
                "seats": int(r.get("seats") or 0),
                "enrolled": 0,
            }
        for r in enr_rows:
            rec = by_centre.setdefault(r["centre"], {"centre": r["centre"], "seats": 0, "enrolled": 0})
            rec["enrolled"] = int(r.get("enrolled") or 0)
        rows = []
        tot_seats = 0
        tot_enrolled = 0
        for rec in by_centre.values():
            seats = rec["seats"]
            enrolled = rec["enrolled"]
            if not seats and not enrolled:
                continue
            rec["util"] = round(enrolled / seats * 100, 1) if seats else 0
            rows.append(rec)
            tot_seats += seats
            tot_enrolled += enrolled
        rows.sort(key=lambda r: (-r["util"], r["centre"]))
        columns = [
            {"key": "enrolled", "label": "Enrolled", "fmt": "count"},
            {"key": "seats", "label": "Seats", "fmt": "count"},
            {"key": "util", "label": "Utilization %", "fmt": "pct"},
        ]
        return {
            "metric": key,
            "title": meta["title"],
            "note": meta["note"],
            "columns": columns,
            "rows": rows,
            "totals": {
                "enrolled": tot_enrolled,
                "seats": tot_seats,
                "util": round(tot_enrolled / tot_seats * 100, 1) if tot_seats else 0,
            },
        }

    if key == "net_active_students":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT sa.student_id) AS cnt
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              AND sa.status NOT IN ('4','8','11','20')
              {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING cnt > 0
            ORDER BY cnt DESC, c2.name
        """)
        return _pack([{"key": "count", "label": "Students", "fmt": "count"}], rows)

    if key == "attendance":
        att_date = "COALESCE(s.`date`, DATE(s.attendance_date), DATE(a.created_at))"
        att_centre = _ids_clause(branch_ids, "a.center_id")
        att_batch = _ids_clause(batch_ids, "a.batch_id")
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(DISTINCT a.student_id) AS total_students,
                   COUNT(*) AS total_marks,
                   SUM(a.attendance = 1) AS present_marks,
                   SUM(a.attendance = 2) AS absent_marks,
                   ROUND(SUM(a.attendance = 1) / NULLIF(COUNT(*), 0) * 100, 1) AS present_pct,
                   ROUND(SUM(a.attendance = 2) / NULLIF(COUNT(*), 0) * 100, 1) AS absent_pct
            FROM attendances a
            LEFT JOIN batch_sessions s ON a.session_id = s.id
            JOIN centers c2 ON a.center_id = c2.id
            WHERE a.deleted_at IS NULL
              AND {att_date} >= %s AND {att_date} < %s
              {att_centre} {att_batch}
              AND c2.name NOT LIKE '%%TEST%%' AND c2.name NOT LIKE '%%Dummy%%'
              AND c2.name NOT LIKE '%%App Registration%%'
            GROUP BY a.center_id, c2.name
            HAVING COUNT(DISTINCT a.student_id) > 0
            ORDER BY total_students DESC, c2.name
        """, (date_from, date_to))
        for r in rows:
            r["total_students"] = int(r.get("total_students") or 0)
            r["present_pct"] = float(r.get("present_pct") or 0)
            r["absent_pct"] = float(r.get("absent_pct") or 0)
        total_marks = sum(int(r.get("total_marks") or 0) for r in rows)
        present_marks = sum(int(r.get("present_marks") or 0) for r in rows)
        absent_marks = sum(int(r.get("absent_marks") or 0) for r in rows)
        return {
            "metric": key,
            "title": meta["title"],
            "note": meta["note"],
            "columns": [
                {"key": "total_students", "label": "Total students", "fmt": "count"},
                {"key": "present_pct", "label": "Present %", "fmt": "pct"},
                {"key": "absent_pct", "label": "Absent %", "fmt": "pct"},
            ],
            "rows": rows,
            "totals": {
                "total_students": sum(r["total_students"] for r in rows),
                "present_pct": round(present_marks / total_marks * 100, 1) if total_marks else 0,
                "absent_pct": round(absent_marks / total_marks * 100, 1) if total_marks else 0,
            },
        }

    raise ValueError(f"Unknown student KPI metric: {metric}")


# ─── Course Revenue Dashboard ────────────────────────────────────────────────

@_ttl_cached("course_revenue")
def get_course_revenue_data(
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    with _conn() as conn:
        with conn.cursor() as cur:
            # Branch clause (collections use center_id)
            b_col = ""
            b_sa  = ""
            b_sa_bare = ""
            if branch_ids:
                ids = ",".join(str(int(b)) for b in branch_ids)
                b_col = f"AND co.center_id IN ({ids})"
                b_sa  = f"AND sa.center_id IN ({ids})"
                b_sa_bare = f"AND center_id IN ({ids})"
            bf = _batch_sql(batch_ids)

            sorted_m, date_from, date_to, use_days = resolve_period(
                months, filter_from, filter_to, default_last_12=True
            )
            m_clause_co = ym_or_day_clause("co.date_time", sorted_m, date_from, date_to, use_days)
            m_clause_c  = ym_or_day_clause("date_time", sorted_m, date_from, date_to, use_days)

            # ── Top-level KPIs ────────────────────────────────────────────────
            # "No. of Courses" is catalog size (deleted_at IS NULL AND status=1),
            # not "courses that happened to have a payment this period" — the
            # course catalog isn't branch-scoped (courses has no center_id) so
            # this is intentionally the same regardless of branch/month filters.
            cur.execute("SELECT COUNT(*) AS cnt FROM courses WHERE deleted_at IS NULL AND status = 1")
            num_courses = (cur.fetchone() or {}).get("cnt") or 0

            cur.execute(f"""
                SELECT
                    COUNT(DISTINCT co.user_id)                                          AS total_students,
                    ROUND(SUM(co.amount)/100000,2)                                      AS total_revenue,
                    ROUND(SUM(co.amount)/NULLIF(COUNT(DISTINCT co.user_id),0),0)        AS rev_per_student,
                    COUNT(DISTINCT cr.id)                                               AS active_courses,
                    ROUND(SUM(co.amount)/NULLIF(COUNT(DISTINCT cr.id),0)/100000,2)     AS rev_per_course
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                JOIN courses cr ON sa.course_id = cr.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND cr.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  {m_clause_co} {b_col} {bf['co_adm']}
            """)
            row = cur.fetchone() or {}

            # Rollover collectable (pending from active students)
            cur.execute(f"""
                SELECT ROUND(SUM(pending_payment)/100000,2) AS rollover
                FROM student_admissions
                WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20')
                  AND pending_payment > 0 {b_sa_bare} {bf['sa_id_bare']}
            """)
            rollover = (cur.fetchone() or {}).get("rollover") or 0

            # New vs Previous revenue
            cur.execute(f"""
                SELECT
                    COUNT(DISTINCT CASE WHEN DATE_FORMAT(sa.created_at,'%Y-%m')>=DATE_FORMAT(co.date_time,'%Y-%m') THEN co.user_id END) AS new_students,
                    ROUND(SUM(CASE WHEN DATE_FORMAT(sa.created_at,'%Y-%m')>=DATE_FORMAT(co.date_time,'%Y-%m') THEN co.amount ELSE 0 END)/100000,2) AS new_revenue,
                    COUNT(DISTINCT CASE WHEN DATE_FORMAT(sa.created_at,'%Y-%m')<DATE_FORMAT(co.date_time,'%Y-%m') THEN co.user_id END) AS prev_students,
                    ROUND(SUM(CASE WHEN DATE_FORMAT(sa.created_at,'%Y-%m')<DATE_FORMAT(co.date_time,'%Y-%m') THEN co.amount ELSE 0 END)/100000,2) AS prev_revenue
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  {m_clause_co} {b_col} {bf['co_adm']}
            """)
            np = cur.fetchone() or {}
            new_rev   = np.get("new_revenue")  or 0
            prev_rev  = np.get("prev_revenue") or 0
            new_stu   = np.get("new_students") or 0
            prev_stu  = np.get("prev_students") or 0

            kpis = {
                "total_students":      row.get("total_students") or 0,
                "total_revenue":       row.get("total_revenue")  or 0,
                "rev_per_student":     int(row.get("rev_per_student") or 0),
                "num_courses":         num_courses,
                "rev_per_course":      row.get("rev_per_course") or 0,
                "rollover_collectable":rollover,
                "new_students":        new_stu,
                "new_revenue":         new_rev,
                "rev_per_student_new": int(new_rev * 100000 / new_stu) if new_stu else 0,
                "prev_students":       prev_stu,
                "prev_revenue":        prev_rev,
                "rev_per_student_prev":int(prev_rev * 100000 / prev_stu) if prev_stu else 0,
            }

            # ── Course-type breakdown table ───────────────────────────────────
            # Catalog size per type (branch/period-independent, same reason as
            # num_courses above) — this is what makes a type with zero recent
            # revenue (e.g. Subject) still show up in the table instead of
            # silently disappearing because it had no collections this period.
            cur.execute("""
                SELECT COALESCE(ct.type,'Other') AS course_type, COUNT(*) AS course_count
                FROM courses cr
                LEFT JOIN course_types ct ON cr.course_type = ct.id
                WHERE cr.deleted_at IS NULL AND cr.status = 1
                GROUP BY ct.type
            """)
            catalog_counts = {r["course_type"]: r["course_count"] for r in cur.fetchall()}

            cur.execute(f"""
                SELECT
                    COALESCE(ct.type,'Other') AS course_type,
                    COUNT(DISTINCT co.user_id)AS student_count,
                    ROUND(SUM(co.amount)/100000,2)                                   AS revenue_lakhs,
                    ROUND(SUM(co.amount)/NULLIF(COUNT(DISTINCT cr.id),0)/100000,2)  AS rev_per_course,
                    ROUND(SUM(co.amount)/NULLIF(COUNT(DISTINCT co.user_id),0),0)    AS rev_per_student
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                JOIN courses cr ON sa.course_id = cr.id
                LEFT JOIN course_types ct ON cr.course_type = ct.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND cr.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  {m_clause_co} {b_col} {bf['co_adm']}
                GROUP BY ct.type
            """)
            revenue_by_type = {r["course_type"]: dict(r) for r in cur.fetchall()}

            type_rows = []
            for course_type, course_count in catalog_counts.items():
                rev = revenue_by_type.get(course_type, {})
                type_rows.append({
                    "course_type": course_type,
                    "course_count": course_count,
                    "student_count": rev.get("student_count") or 0,
                    "revenue_lakhs": rev.get("revenue_lakhs") or 0,
                    "rev_per_course": rev.get("rev_per_course") or 0,
                    "rev_per_student": rev.get("rev_per_student") or 0,
                })
            type_rows.sort(key=lambda r: r["revenue_lakhs"], reverse=True)

            # dropout + recovered per type (all time for context, not filtered by month)
            cur.execute(f"""
                SELECT COALESCE(ct.type,'Other') AS course_type,
                       COUNT(sa.id) AS dropout_count,
                       ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS dropout_lakhs
                FROM student_admissions sa
                JOIN courses cr ON sa.course_id = cr.id
                LEFT JOIN course_types ct ON cr.course_type = ct.id
                WHERE sa.deleted_at IS NULL AND sa.status = '4' {b_sa} {bf['sa_id']}
                GROUP BY ct.type
            """)
            dropout_map = {r["course_type"]: r for r in cur.fetchall()}

            cur.execute(f"""
                SELECT COALESCE(ct.type,'Other') AS course_type,
                       COUNT(w.id) AS rec_count,
                       ROUND(SUM(COALESCE(w.amount,0))/100000,2) AS rec_lakhs
                FROM writeoffs w
                JOIN courses cr ON w.course_id = cr.id
                LEFT JOIN course_types ct ON cr.course_type = ct.id
                WHERE w.deleted_at IS NULL AND w.status = 1
                  {'AND w.center_id IN (' + ids + ')' if branch_ids else ''}
                  {bf['w_adm']}
                GROUP BY ct.type
            """)
            rec_map = {r["course_type"]: r for r in cur.fetchall()}

            cur.execute(f"""
                SELECT
                    COALESCE(ct.type,'Other') AS course_type,
                    cr.course AS course_name,
                    COUNT(DISTINCT co.user_id) AS student_count,
                    ROUND(SUM(co.amount)/100000,2) AS revenue_lakhs,
                    ROUND(SUM(co.amount)/NULLIF(COUNT(DISTINCT co.user_id),0),0) AS rev_per_student
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                JOIN courses cr ON sa.course_id = cr.id
                LEFT JOIN course_types ct ON cr.course_type = ct.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND cr.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  {m_clause_co} {b_col} {bf['co_adm']}
                GROUP BY ct.type, cr.id, cr.course
                ORDER BY revenue_lakhs DESC, student_count DESC, cr.course
            """)
            top_by_type: dict[str, list[dict]] = {}
            for r in cur.fetchall():
                ct = r["course_type"]
                bucket = top_by_type.setdefault(ct, [])
                if len(bucket) >= 5:
                    continue
                bucket.append({
                    "course": r["course_name"] or "",
                    "student_count": int(r["student_count"] or 0),
                    "revenue_lakhs": r["revenue_lakhs"] or 0,
                    "rev_per_student": int(r["rev_per_student"] or 0),
                })

            course_table = []
            for r in type_rows:
                ct = r["course_type"]
                d  = dropout_map.get(ct, {})
                rc = rec_map.get(ct, {})
                course_table.append({
                    **r,
                    "dropout_count":   d.get("dropout_count", 0),
                    "dropout_lakhs":   d.get("dropout_lakhs", 0),
                    "recovered_count": rc.get("rec_count", 0),
                    "recovered_lakhs": rc.get("rec_lakhs", 0),
                    "top_courses":     top_by_type.get(ct, []),
                })

            # ── Monthly Revenue bar chart (with student count) ────────────────
            cur.execute(f"""
                SELECT DATE_FORMAT(co.date_time,'%b') AS lbl,
                       DATE_FORMAT(co.date_time,'%Y-%m') AS mk,
                       ROUND(SUM(co.amount)/100000,2)    AS revenue_lakhs,
                       COUNT(DISTINCT co.user_id)         AS student_count
                FROM collections co
                WHERE co.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  {m_clause_co}
                  {'AND co.center_id IN (' + ids + ')' if branch_ids else ''}
                  {bf['co_adm']}
                GROUP BY mk, lbl ORDER BY mk
            """)
            monthly_rows = [dict(r) for r in cur.fetchall()]
            total_rev_sum = sum(r["revenue_lakhs"] or 0 for r in monthly_rows)
            total_stu_sum = sum(r["student_count"] or 0 for r in monthly_rows)
            monthly_revenue = []
            for r in monthly_rows:
                rev_pct = round((r["revenue_lakhs"] or 0) / total_rev_sum * 100, 1) if total_rev_sum else 0
                stu_pct = round((r["student_count"] or 0) / total_stu_sum * 100, 1) if total_stu_sum else 0
                monthly_revenue.append({**r, "rev_pct": rev_pct, "stu_pct": stu_pct})

            # ── Monthly Rollover (pending dues from active students admitted in those months) ──
            cur.execute(f"""
                SELECT DATE_FORMAT(sa.created_at,'%b') AS lbl,
                       DATE_FORMAT(sa.created_at,'%Y-%m') AS mk,
                       ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS rollover_lakhs,
                       COUNT(sa.id) AS student_count
                FROM student_admissions sa
                WHERE sa.deleted_at IS NULL
                  AND sa.status NOT IN ('4','8','11','20')
                  AND sa.pending_payment > 0
                  {ym_or_day_clause("sa.created_at", sorted_m, date_from, date_to, use_days)}
                  {b_sa} {bf['sa_id']}
                GROUP BY mk, lbl ORDER BY mk
            """)
            monthly_rollover = [dict(r) for r in cur.fetchall()]

            # ── Centre-wise revenue & student share % (grouped bar chart) ────
            cur.execute(f"""
                SELECT c2.name AS centre_name,
                       ROUND(SUM(co.amount)/100000,2) AS revenue_lakhs,
                       COUNT(DISTINCT co.user_id)      AS student_count
                FROM collections co
                JOIN centers c2 ON co.center_id = c2.id
                WHERE co.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  {m_clause_co} {b_col} {bf['co_adm']}
                  AND c2.name NOT LIKE '%TEST%' AND c2.name NOT LIKE '%Dummy%'
                  AND c2.name NOT LIKE '%App Registration%'
                GROUP BY co.center_id, c2.name
                HAVING revenue_lakhs > 0 OR student_count > 0
                ORDER BY revenue_lakhs DESC
            """)
            centre_rows = [dict(r) for r in cur.fetchall()]
            tot_rev = sum(float(r.get("revenue_lakhs") or 0) for r in centre_rows)
            tot_stu = sum(int(r.get("student_count") or 0) for r in centre_rows)
            centre_share = []
            for r in centre_rows:
                rev = float(r.get("revenue_lakhs") or 0)
                stu = int(r.get("student_count") or 0)
                centre_share.append({
                    "centre": short_branch_name(r.get("centre_name") or ""),
                    "revenue_lakhs": rev,
                    "student_count": stu,
                    "rev_pct": round(rev / tot_rev * 100) if tot_rev else 0,
                    "stu_pct": round(stu / tot_stu * 100) if tot_stu else 0,
                })

            # ── Student Revenue Contribution donut ───────────────────────────
            total_rev = new_rev + prev_rev
            contribution = [
                {"name": "New Student",      "value": new_rev,  "pct": round(new_rev  / total_rev * 100) if total_rev else 0},
                {"name": "Previous Student", "value": prev_rev, "pct": round(prev_rev / total_rev * 100) if total_rev else 0},
            ]

            return {
                "kpis":             kpis,
                "course_table":     course_table,
                "monthly_revenue":  monthly_revenue,
                "monthly_rollover": monthly_rollover,
                "contribution":     contribution,
                "centre_share":     centre_share,
            }


_COURSE_REVENUE_KPI_METRICS = {
    "total_students": {
        "title": "Total Students",
        "note": "Distinct paying students in the period (excludes refund and registration payments).",
    },
    "total_revenue": {
        "title": "Total Revenue",
        "note": "Collection amount in the period (excludes refund and registration payments).",
    },
    "rev_per_student": {
        "title": "Revenue per Student",
        "note": "Centre-wise average = centre revenue ÷ centre students. Footer matches the KPI card (global).",
    },
    "num_courses": {
        "title": "No. of Courses",
        "note": "Active course catalog (status=1), not limited to courses with payments in the period.",
    },
    "rev_per_course": {
        "title": "Revenue per Course",
        "note": "Centre-wise revenue for courses that collected in the period. Footer matches the KPI card (global).",
    },
    "rollover_collectable": {
        "title": "Rollover Collectable",
        "note": "Pending payment on active admissions (statuses not in 4/8/11/20).",
    },
    "new_students": {
        "title": "New Students",
        "note": "Paying students whose admission month is on/after the payment month.",
    },
    "new_revenue": {
        "title": "New Revenue",
        "note": "Collections from new students in the period.",
    },
    "rev_per_student_new": {
        "title": "Rev/Student (New)",
        "note": "New revenue ÷ new students. Footer matches the KPI card (global).",
    },
    "prev_students": {
        "title": "Previous Students",
        "note": "Paying students whose admission month is before the payment month.",
    },
    "prev_revenue": {
        "title": "Previous Revenue",
        "note": "Collections from previous students in the period.",
    },
    "rev_per_student_prev": {
        "title": "Rev/Student (Prev)",
        "note": "Previous revenue ÷ previous students. Footer matches the KPI card (global).",
    },
}

_CR_PAY_EXCL = "co.payment_type NOT IN ('refund_payment','registration_payment')"
_CR_NEW = "DATE_FORMAT(sa.created_at,'%Y-%m') >= DATE_FORMAT(co.date_time,'%Y-%m')"
_CR_PREV = "DATE_FORMAT(sa.created_at,'%Y-%m') < DATE_FORMAT(co.date_time,'%Y-%m')"


def get_course_revenue_kpi_detail(
    metric: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    """Centre-wise (or course-type) breakdown for one Course Revenue KPI."""
    key = (metric or "").strip()
    meta = _COURSE_REVENUE_KPI_METRICS.get(key)
    if not meta:
        raise ValueError(f"Unknown course revenue KPI metric: {metric}")

    sorted_m, date_from, date_to, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    m_clause_co = ym_or_day_clause("co.date_time", sorted_m, date_from, date_to, use_days)
    b_col = _ids_clause(branch_ids, "co.center_id")
    b_sa_bare = _ids_clause(branch_ids, "center_id")
    b_sa = _ids_clause(branch_ids, "sa.center_id")
    bf = _batch_sql(batch_ids)

    def _rows(sql, params=None):
        # Do not pass empty args to pymysql — DATE_FORMAT('%Y-%m') would break.
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                out = []
                for r in cur.fetchall():
                    row = dict(r)
                    if "centre_name" in row:
                        row["centre"] = short_branch_name(row.pop("centre_name", "") or "")
                    out.append(row)
                return out

    def _one(sql, params=None):
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                return cur.fetchone() or {}

    def _pack(columns, rows, totals, dimension_label="Centre"):
        return {
            "metric": key,
            "title": meta["title"],
            "note": meta["note"],
            "dimension_label": dimension_label,
            "columns": columns,
            "rows": rows,
            "totals": totals,
        }

    # Shared centre breakdown from collections (students + revenue)
    if key in (
        "total_students",
        "total_revenue",
        "rev_per_student",
        "rev_per_course",
    ):
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(DISTINCT co.user_id) AS students,
                   ROUND(SUM(co.amount)/100000,2) AS revenue_lakhs,
                   COUNT(DISTINCT cr.id) AS courses
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            JOIN courses cr ON sa.course_id = cr.id
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND cr.deleted_at IS NULL
              AND {_CR_PAY_EXCL}
              {m_clause_co} {b_col} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
            HAVING students > 0 OR revenue_lakhs > 0
            ORDER BY revenue_lakhs DESC, students DESC, c2.name
        """)
        for r in rows:
            stu = int(r.get("students") or 0)
            rev = float(r.get("revenue_lakhs") or 0)
            courses = int(r.get("courses") or 0)
            r["students"] = stu
            r["revenue_lakhs"] = rev
            r["courses"] = courses
            r["rev_per_student"] = int(round(rev * 100000 / stu)) if stu else 0
            r["rev_per_course"] = round(rev / courses, 2) if courses else 0

        g = _one(f"""
            SELECT
                COUNT(DISTINCT co.user_id) AS students,
                ROUND(SUM(co.amount)/100000,2) AS revenue_lakhs,
                COUNT(DISTINCT cr.id) AS courses
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            JOIN courses cr ON sa.course_id = cr.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND cr.deleted_at IS NULL
              AND {_CR_PAY_EXCL}
              {m_clause_co} {b_col} {bf['co_adm']}
        """)
        g_stu = int(g.get("students") or 0)
        g_rev = float(g.get("revenue_lakhs") or 0)
        g_courses = int(g.get("courses") or 0)
        g_rps = int(round(g_rev * 100000 / g_stu)) if g_stu else 0
        g_rpc = round(g_rev / g_courses, 2) if g_courses else 0

        if key == "total_students":
            return _pack(
                [
                    {"key": "students", "label": "Students", "fmt": "count"},
                    {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                ],
                rows,
                {"students": g_stu, "revenue_lakhs": g_rev},
            )
        if key == "total_revenue":
            return _pack(
                [
                    {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                    {"key": "students", "label": "Students", "fmt": "count"},
                ],
                rows,
                {"revenue_lakhs": g_rev, "students": g_stu},
            )
        if key == "rev_per_student":
            return _pack(
                [
                    {"key": "rev_per_student", "label": "Rev/Student", "fmt": "rupees"},
                    {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                    {"key": "students", "label": "Students", "fmt": "count"},
                ],
                rows,
                {
                    "rev_per_student": g_rps,
                    "revenue_lakhs": g_rev,
                    "students": g_stu,
                },
            )
        # rev_per_course
        return _pack(
            [
                {"key": "rev_per_course", "label": "Rev/Course", "fmt": "lakhs"},
                {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                {"key": "courses", "label": "Courses", "fmt": "count"},
            ],
            rows,
            {
                "rev_per_course": g_rpc,
                "revenue_lakhs": g_rev,
                "courses": g_courses,
            },
        )

    if key == "num_courses":
        rows = _rows("""
            SELECT COALESCE(ct.type, 'Other') AS centre_name, COUNT(*) AS cnt
            FROM courses cr
            LEFT JOIN course_types ct ON cr.course_type = ct.id
            WHERE cr.deleted_at IS NULL AND cr.status = 1
            GROUP BY ct.type
            HAVING cnt > 0
            ORDER BY cnt DESC, centre_name
        """)
        for r in rows:
            r["count"] = int(r.pop("cnt") or 0)
        total = _one(
            "SELECT COUNT(*) AS cnt FROM courses WHERE deleted_at IS NULL AND status = 1"
        )
        return _pack(
            [{"key": "count", "label": "Courses", "fmt": "count"}],
            rows,
            {"count": int(total.get("cnt") or 0)},
            dimension_label="Course type",
        )

    if key == "rollover_collectable":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(*) AS students,
                   ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS revenue_lakhs
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              AND sa.status NOT IN ('4','8','11','20')
              AND sa.pending_payment > 0
              {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING revenue_lakhs > 0
            ORDER BY revenue_lakhs DESC, c2.name
        """)
        for r in rows:
            r["students"] = int(r.get("students") or 0)
            r["revenue_lakhs"] = float(r.get("revenue_lakhs") or 0)
        g = _one(f"""
            SELECT COUNT(*) AS students,
                   ROUND(SUM(pending_payment)/100000,2) AS revenue_lakhs
            FROM student_admissions
            WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20')
              AND pending_payment > 0
              {b_sa_bare} {bf['sa_id_bare']}
        """)
        return _pack(
            [
                {"key": "revenue_lakhs", "label": "Pending", "fmt": "lakhs"},
                {"key": "students", "label": "Students", "fmt": "count"},
            ],
            rows,
            {
                "revenue_lakhs": float(g.get("revenue_lakhs") or 0),
                "students": int(g.get("students") or 0),
            },
        )

    # New / previous student & revenue variants
    if key in (
        "new_students",
        "new_revenue",
        "rev_per_student_new",
        "prev_students",
        "prev_revenue",
        "rev_per_student_prev",
    ):
        is_new = key.endswith("_new") or key.startswith("new_")
        seg = _CR_NEW if is_new else _CR_PREV
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(DISTINCT CASE WHEN {seg} THEN co.user_id END) AS students,
                   ROUND(SUM(CASE WHEN {seg} THEN co.amount ELSE 0 END)/100000,2) AS revenue_lakhs
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              AND {_CR_PAY_EXCL}
              {m_clause_co} {b_col} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
            HAVING students > 0 OR revenue_lakhs > 0
            ORDER BY revenue_lakhs DESC, students DESC, c2.name
        """)
        for r in rows:
            stu = int(r.get("students") or 0)
            rev = float(r.get("revenue_lakhs") or 0)
            r["students"] = stu
            r["revenue_lakhs"] = rev
            r["rev_per_student"] = int(round(rev * 100000 / stu)) if stu else 0

        g = _one(f"""
            SELECT
                COUNT(DISTINCT CASE WHEN {seg} THEN co.user_id END) AS students,
                ROUND(SUM(CASE WHEN {seg} THEN co.amount ELSE 0 END)/100000,2) AS revenue_lakhs
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              AND {_CR_PAY_EXCL}
              {m_clause_co} {b_col} {bf['co_adm']}
        """)
        g_stu = int(g.get("students") or 0)
        g_rev = float(g.get("revenue_lakhs") or 0)
        g_rps = int(round(g_rev * 100000 / g_stu)) if g_stu else 0

        if key in ("new_students", "prev_students"):
            return _pack(
                [
                    {"key": "students", "label": "Students", "fmt": "count"},
                    {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                ],
                rows,
                {"students": g_stu, "revenue_lakhs": g_rev},
            )
        if key in ("new_revenue", "prev_revenue"):
            return _pack(
                [
                    {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                    {"key": "students", "label": "Students", "fmt": "count"},
                ],
                rows,
                {"revenue_lakhs": g_rev, "students": g_stu},
            )
        return _pack(
            [
                {"key": "rev_per_student", "label": "Rev/Student", "fmt": "rupees"},
                {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                {"key": "students", "label": "Students", "fmt": "count"},
            ],
            rows,
            {
                "rev_per_student": g_rps,
                "revenue_lakhs": g_rev,
                "students": g_stu,
            },
        )

    raise ValueError(f"Unknown course revenue KPI metric: {metric}")


# ─── Marketing Dashboard ──────────────────────────────────────────────────────

@_ttl_cached("marketing")
def get_marketing_data(
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    sorted_m, date_from, date_to, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    created_at_period = ym_or_day_clause("created_at", sorted_m, date_from, date_to, use_days)
    co_dt_period = ym_or_day_clause("co.date_time", sorted_m, date_from, date_to, use_days)
    sa_before = admitted_before_period("sa.created_at", sorted_m, date_from, use_days)
    e_created_period = ym_or_day_clause("e.created_at", sorted_m, date_from, date_to, use_days)

    # ── LMS: student KPIs ───────────────────────────────────────────────────
    with _conn() as lconn:
        with lconn.cursor() as lc:
            b_sa = ""
            if branch_ids:
                ids = ",".join(str(int(b)) for b in branch_ids)
                b_sa = f"AND center_id IN ({ids})"
            bf = _batch_sql(batch_ids)

            lc.execute(f"""
                SELECT
                    COUNT(DISTINCT student_id) AS new_students
                FROM student_admissions
                WHERE deleted_at IS NULL
                  {created_at_period}
                  {b_sa} {bf['sa_id_bare']}
            """)
            new_students = (lc.fetchone() or {}).get("new_students", 0)

            lc.execute(f"""
                SELECT COUNT(DISTINCT co.user_id) AS prev_students
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
                  {co_dt_period}
                  {sa_before}
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  {'AND co.center_id IN (' + ids + ')' if branch_ids else ''}
                  {bf['co_adm']}
            """)
            prev_students = (lc.fetchone() or {}).get("prev_students", 0)
            total_students = new_students + prev_students

    # ── CRM: lead / enquiry KPIs ────────────────────────────────────────────
    crm_branch_ids = lms_center_ids_to_crm_branch_ids(branch_ids)
    b_crm = _crm_branch_clause(crm_branch_ids)

    with _crm_conn() as cconn:
        with cconn.cursor() as cc:
            # Total leads in period
            cc.execute(f"""
                SELECT COUNT(*) AS total_leads
                FROM enquiries e
                WHERE 1=1 {e_created_period}
                {b_crm}
            """)
            total_leads = (cc.fetchone() or {}).get("total_leads", 0)

            # Lead status breakdown
            cc.execute(f"""
                SELECT qs.name AS status_name, COUNT(e.id) AS cnt
                FROM enquiries e
                LEFT JOIN inquiry_status qs ON e.status = qs.id
                WHERE 1=1 {e_created_period}
                {b_crm}
                GROUP BY qs.name
                ORDER BY cnt DESC
            """)
            status_rows = cc.fetchall()

            enrolled   = sum(r["cnt"] for r in status_rows if r["status_name"] == "Enrolled")
            registered = sum(r["cnt"] for r in status_rows if r["status_name"] == "Registered")
            cancelled  = sum(r["cnt"] for r in status_rows if r["status_name"] and "cancel" in r["status_name"].lower())
            conversion_rate = round(enrolled / total_leads * 100, 1) if total_leads else 0

            # Status pie — group small slices into "Others"
            status_pie = []
            others = 0
            for r in sorted(status_rows, key=lambda x: x["cnt"], reverse=True):
                name = r["status_name"] or "Unknown"
                pct  = round(r["cnt"] / total_leads * 100, 1) if total_leads else 0
                if pct >= 2:
                    status_pie.append({"name": name, "value": r["cnt"], "pct": pct})
                else:
                    others += r["cnt"]
            if others:
                status_pie.append({"name": "Others", "value": others,
                                   "pct": round(others / total_leads * 100, 1) if total_leads else 0})

            # Monthly lead trend + enrolled
            cc.execute(f"""
                SELECT DATE_FORMAT(e.created_at,'%b') AS lbl,
                       DATE_FORMAT(e.created_at,'%Y-%m') AS mk,
                       COUNT(*) AS total_leads,
                       SUM(CASE WHEN qs.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled
                FROM enquiries e
                LEFT JOIN inquiry_status qs ON e.status = qs.id
                WHERE 1=1 {e_created_period}
                {b_crm}
                GROUP BY mk, lbl ORDER BY mk
            """)
            monthly_leads = [dict(r) for r in cc.fetchall()]
            # Add conversion % per month
            for r in monthly_leads:
                r["conv_pct"] = round(r["enrolled"] / r["total_leads"] * 100, 1) if r["total_leads"] else 0

            # Top 15 branches by leads
            cc.execute(f"""
                SELECT b.name AS branch_name, COUNT(e.id) AS leads,
                       SUM(CASE WHEN qs.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled,
                       SUM(CASE WHEN LOWER(qs.name) LIKE '%cancel%' THEN 1 ELSE 0 END) AS cancelled,
                       SUM(CASE WHEN qs.name='Registered' THEN 1 ELSE 0 END) AS registered
                FROM enquiries e
                LEFT JOIN branch b ON e.branch_id = b.id
                LEFT JOIN inquiry_status qs ON e.status = qs.id
                WHERE 1=1 {e_created_period}
                  AND b.name IS NOT NULL
                {b_crm}
                GROUP BY b.name
                ORDER BY leads DESC
                LIMIT 15
            """)
            branch_leads = []
            for r in cc.fetchall():
                name = r["branch_name"] or "Unknown"
                name = name.replace("Jetking ","").replace(" Learning Centre","").replace(" Learning Center","")
                branch_leads.append({
                    "branch": name,
                    "leads":    r["leads"],
                    "enrolled": r["enrolled"],
                    "cancelled": r["cancelled"],
                    "registered": r["registered"],
                })

            # Campaign budget vs enquiry count
            campaign_branch = ""
            if crm_branch_ids:
                cids = ",".join(str(int(b)) for b in crm_branch_ids)
                campaign_branch = f"AND e.branch_id IN ({cids})"
            cc.execute(f"""
                SELECT c.name AS campaign, CAST(c.budget AS DECIMAL(15,2)) AS budget,
                       COUNT(e.id) AS leads,
                       SUM(CASE WHEN qs.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled
                FROM campaigns c
                LEFT JOIN enquiries e ON e.campaign_id = c.id
                  {e_created_period}
                  {campaign_branch}
                LEFT JOIN inquiry_status qs ON e.status = qs.id
                WHERE c.status = 1 AND CAST(c.budget AS DECIMAL(15,2)) > 0
                GROUP BY c.id, c.name, c.budget
                HAVING leads > 0
                ORDER BY leads DESC
                LIMIT 10
            """)
            campaigns = [dict(r) for r in cc.fetchall()]

    kpis = {
        "total_students":    total_students,
        "new_students":      new_students,
        "prev_students":     prev_students,
        "total_leads":       total_leads,
        "enrolled":          enrolled,
        "registered":        registered,
        "cancelled":         cancelled,
        "conversion_rate":   conversion_rate,
    }

    return {
        "kpis":          kpis,
        "monthly_leads": monthly_leads,
        "status_pie":    status_pie,
        "branch_leads":  branch_leads,
        "campaigns":     campaigns,
    }


_MARKETING_KPI_METRICS = {
    "total_students": {
        "title": "Total Students",
        "note": "LMS: new admissions in the period plus previous students who paid in the period.",
    },
    "new_students": {
        "title": "New Students",
        "note": "LMS: distinct students admitted in the selected period.",
    },
    "prev_students": {
        "title": "Previous Students",
        "note": "LMS: distinct paying students admitted before the period, with a collection in the period.",
    },
    "total_leads": {
        "title": "Total Leads",
        "note": "CRM: enquiries created in the selected period.",
    },
    "enrolled": {
        "title": "Enrolled",
        "note": "CRM: enquiries with status Enrolled in the selected period.",
    },
    "registered": {
        "title": "Registered",
        "note": "CRM: enquiries with status Registered in the selected period.",
    },
    "cancelled": {
        "title": "Cancelled",
        "note": "CRM: enquiries whose status name contains cancel.",
    },
    "conversion_rate": {
        "title": "Conversion Rate",
        "note": "CRM: enrolled ÷ total leads. Centre rows use centre rates; footer matches the KPI card (global).",
    },
}


def get_marketing_kpi_detail(
    metric: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    """Centre-wise breakdown for one Marketing dashboard KPI."""
    key = (metric or "").strip()
    meta = _MARKETING_KPI_METRICS.get(key)
    if not meta:
        raise ValueError(f"Unknown marketing KPI metric: {metric}")

    sorted_m, date_from, date_to, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    created_at_period = ym_or_day_clause("created_at", sorted_m, date_from, date_to, use_days)
    sa_created_period = ym_or_day_clause("sa.created_at", sorted_m, date_from, date_to, use_days)
    co_dt_period = ym_or_day_clause("co.date_time", sorted_m, date_from, date_to, use_days)
    sa_before = admitted_before_period("sa.created_at", sorted_m, date_from, use_days)
    e_created_period = ym_or_day_clause("e.created_at", sorted_m, date_from, date_to, use_days)
    b_sa = _ids_clause(branch_ids, "sa.center_id")
    b_sa_bare = _ids_clause(branch_ids, "center_id")
    b_co = _ids_clause(branch_ids, "co.center_id")
    bf = _batch_sql(batch_ids)
    crm_branch_ids = lms_center_ids_to_crm_branch_ids(branch_ids)
    b_crm = _crm_branch_clause(crm_branch_ids)

    def _lms_rows(sql, params=None):
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                out = []
                for r in cur.fetchall():
                    row = dict(r)
                    row["centre"] = short_branch_name(row.pop("centre_name", "") or "")
                    out.append(row)
                return out

    def _lms_one(sql, params=None):
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                return cur.fetchone() or {}

    def _crm_rows(sql, params=None):
        with _crm_conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                out = []
                for r in cur.fetchall():
                    row = dict(r)
                    row["centre"] = short_branch_name(row.pop("centre_name", "") or "")
                    out.append(row)
                return out

    def _crm_one(sql, params=None):
        with _crm_conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                return cur.fetchone() or {}

    def _pack(columns, rows, totals):
        return {
            "metric": key,
            "title": meta["title"],
            "note": meta["note"],
            "dimension_label": "Centre",
            "columns": columns,
            "rows": rows,
            "totals": totals,
        }

    # ── LMS student KPIs ────────────────────────────────────────────────────
    if key == "new_students":
        rows = _lms_rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT sa.student_id) AS count
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              {sa_created_period} {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING count > 0
            ORDER BY count DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
        g = _lms_one(f"""
            SELECT COUNT(DISTINCT student_id) AS count
            FROM student_admissions
            WHERE deleted_at IS NULL
              {created_at_period} {b_sa_bare} {bf['sa_id_bare']}
        """)
        return _pack(
            [{"key": "count", "label": "Students", "fmt": "count"}],
            rows,
            {"count": int(g.get("count") or 0)},
        )

    if key == "prev_students":
        rows = _lms_rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT co.user_id) AS count
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              {co_dt_period} {sa_before}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
            HAVING count > 0
            ORDER BY count DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
        g = _lms_one(f"""
            SELECT COUNT(DISTINCT co.user_id) AS count
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              {co_dt_period} {sa_before}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
        """)
        return _pack(
            [{"key": "count", "label": "Students", "fmt": "count"}],
            rows,
            {"count": int(g.get("count") or 0)},
        )

    if key == "total_students":
        new_rows = _lms_rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT sa.student_id) AS new_count
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              {sa_created_period} {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING new_count > 0
        """)
        prev_rows = _lms_rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT co.user_id) AS prev_count
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              {co_dt_period} {sa_before}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
            HAVING prev_count > 0
        """)
        by_centre: dict[str, dict] = {}
        for r in new_rows:
            c = r["centre"]
            by_centre.setdefault(c, {"centre": c, "new_count": 0, "prev_count": 0})
            by_centre[c]["new_count"] = int(r.get("new_count") or 0)
        for r in prev_rows:
            c = r["centre"]
            by_centre.setdefault(c, {"centre": c, "new_count": 0, "prev_count": 0})
            by_centre[c]["prev_count"] = int(r.get("prev_count") or 0)
        rows = []
        for c, r in by_centre.items():
            r["total"] = int(r["new_count"]) + int(r["prev_count"])
            rows.append(r)
        rows.sort(key=lambda x: (-x["total"], x["centre"]))
        g_new = int((_lms_one(f"""
            SELECT COUNT(DISTINCT student_id) AS count
            FROM student_admissions
            WHERE deleted_at IS NULL
              {created_at_period} {b_sa_bare} {bf['sa_id_bare']}
        """).get("count") or 0))
        g_prev = int((_lms_one(f"""
            SELECT COUNT(DISTINCT co.user_id) AS count
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              {co_dt_period} {sa_before}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
        """).get("count") or 0))
        return _pack(
            [
                {"key": "new_count", "label": "New", "fmt": "count"},
                {"key": "prev_count", "label": "Previous", "fmt": "count"},
                {"key": "total", "label": "Total", "fmt": "count"},
            ],
            rows,
            {"new_count": g_new, "prev_count": g_prev, "total": g_new + g_prev},
        )

    # ── CRM lead KPIs ───────────────────────────────────────────────────────
    if key in ("total_leads", "enrolled", "registered", "cancelled", "conversion_rate"):
        rows = _crm_rows(f"""
            SELECT COALESCE(b.name, 'Unknown') AS centre_name,
                   COUNT(e.id) AS leads,
                   SUM(CASE WHEN qs.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled,
                   SUM(CASE WHEN qs.name='Registered' THEN 1 ELSE 0 END) AS registered,
                   SUM(CASE WHEN LOWER(COALESCE(qs.name,'')) LIKE '%cancel%' THEN 1 ELSE 0 END) AS cancelled
            FROM enquiries e
            LEFT JOIN branch b ON e.branch_id = b.id
            LEFT JOIN inquiry_status qs ON e.status = qs.id
            WHERE 1=1 {e_created_period} {b_crm}
            GROUP BY b.id, b.name
            HAVING leads > 0
            ORDER BY leads DESC, centre_name
        """)
        for r in rows:
            leads = int(r.get("leads") or 0)
            enrolled_n = int(r.get("enrolled") or 0)
            registered_n = int(r.get("registered") or 0)
            cancelled_n = int(r.get("cancelled") or 0)
            r["leads"] = leads
            r["enrolled"] = enrolled_n
            r["registered"] = registered_n
            r["cancelled"] = cancelled_n
            r["conversion_rate"] = round(enrolled_n / leads * 100, 1) if leads else 0.0

        g = _crm_one(f"""
            SELECT COUNT(e.id) AS leads,
                   SUM(CASE WHEN qs.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled,
                   SUM(CASE WHEN qs.name='Registered' THEN 1 ELSE 0 END) AS registered,
                   SUM(CASE WHEN LOWER(COALESCE(qs.name,'')) LIKE '%cancel%' THEN 1 ELSE 0 END) AS cancelled
            FROM enquiries e
            LEFT JOIN inquiry_status qs ON e.status = qs.id
            WHERE 1=1 {e_created_period} {b_crm}
        """)
        g_leads = int(g.get("leads") or 0)
        g_enrolled = int(g.get("enrolled") or 0)
        g_registered = int(g.get("registered") or 0)
        g_cancelled = int(g.get("cancelled") or 0)
        g_conv = round(g_enrolled / g_leads * 100, 1) if g_leads else 0.0

        if key == "total_leads":
            return _pack(
                [
                    {"key": "leads", "label": "Leads", "fmt": "count"},
                    {"key": "enrolled", "label": "Enrolled", "fmt": "count"},
                ],
                rows,
                {"leads": g_leads, "enrolled": g_enrolled},
            )
        if key == "enrolled":
            return _pack(
                [
                    {"key": "enrolled", "label": "Enrolled", "fmt": "count"},
                    {"key": "leads", "label": "Leads", "fmt": "count"},
                ],
                [r for r in rows if r["enrolled"] > 0],
                {"enrolled": g_enrolled, "leads": g_leads},
            )
        if key == "registered":
            return _pack(
                [
                    {"key": "registered", "label": "Registered", "fmt": "count"},
                    {"key": "leads", "label": "Leads", "fmt": "count"},
                ],
                [r for r in rows if r["registered"] > 0],
                {"registered": g_registered, "leads": g_leads},
            )
        if key == "cancelled":
            return _pack(
                [
                    {"key": "cancelled", "label": "Cancelled", "fmt": "count"},
                    {"key": "leads", "label": "Leads", "fmt": "count"},
                ],
                [r for r in rows if r["cancelled"] > 0],
                {"cancelled": g_cancelled, "leads": g_leads},
            )
        # conversion_rate
        return _pack(
            [
                {"key": "conversion_rate", "label": "Conv %", "fmt": "pct"},
                {"key": "enrolled", "label": "Enrolled", "fmt": "count"},
                {"key": "leads", "label": "Leads", "fmt": "count"},
            ],
            rows,
            {
                "conversion_rate": g_conv,
                "enrolled": g_enrolled,
                "leads": g_leads,
            },
        )

    raise ValueError(f"Unknown marketing KPI metric: {metric}")


# ─── BEP Dashboard ───────────────────────────────────────────────────────────

@_ttl_cached("bep")
def get_bep_data(
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    sorted_m, date_from, date_to, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    created_at_period = ym_or_day_clause("created_at", sorted_m, date_from, date_to, use_days)
    co_dt_period = ym_or_day_clause("co.date_time", sorted_m, date_from, date_to, use_days)
    sa_before = admitted_before_period("sa.created_at", sorted_m, date_from, use_days)
    dt_period = ym_or_day_clause("date_time", sorted_m, date_from, date_to, use_days)

    with _conn() as conn:
        with conn.cursor() as cur:
            b_col = ""
            b_sa  = ""
            if branch_ids:
                ids   = ",".join(str(int(b)) for b in branch_ids)
                b_col = f"AND center_id IN ({ids})"
                b_sa  = f"AND sa.center_id IN ({ids})"
                b_ce  = f"AND co.center_id IN ({ids})"
            else:
                b_ce  = ""
            bf = _batch_sql(batch_ids)

            # ── Student KPIs ────────────────────────────────────────────────
            cur.execute(f"""
                SELECT COUNT(DISTINCT student_id) AS new_students
                FROM student_admissions
                WHERE deleted_at IS NULL
                  {created_at_period}
                  {b_col} {bf['sa_id_bare']}
            """)
            new_students = (cur.fetchone() or {}).get("new_students", 0)

            cur.execute(f"""
                SELECT COUNT(DISTINCT co.user_id) AS prev_students
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
                  {co_dt_period}
                  {sa_before}
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  {b_ce} {bf['co_adm']}
            """)
            prev_students = (cur.fetchone() or {}).get("prev_students", 0)
            total_students = new_students + prev_students

            # Centre capacity from active batches
            cur.execute(f"""
                SELECT COALESCE(SUM(student_capacity),0) AS capacity,
                       COUNT(*) AS active_batches
                FROM batches
                WHERE deleted_at IS NULL AND status = '1'
                {'AND center_id IN (' + ids + ')' if branch_ids else ''}
                {bf['batch_id']}
            """)
            cap_row = cur.fetchone() or {}
            centre_capacity  = int(cap_row.get("capacity") or 0)
            active_batches   = int(cap_row.get("active_batches") or 0)

            # Active enrolled in those batches
            cur.execute(f"""
                SELECT COUNT(DISTINCT bs.student_id) AS enrolled_in_batches
                FROM batch_students bs
                JOIN batches b ON bs.batch_id = b.id
                WHERE b.deleted_at IS NULL AND b.status = '1'
                {'AND b.center_id IN (' + ids + ')' if branch_ids else ''}
                {bf['bs_batch']}
            """)
            enrolled_in_batches = (cur.fetchone() or {}).get("enrolled_in_batches", 0)
            capacity_util = round(enrolled_in_batches / centre_capacity * 100, 1) if centre_capacity else 0

            # ── Revenue KPIs ────────────────────────────────────────────────
            cur.execute(f"""
                SELECT ROUND(SUM(amount)/100000,2) AS total_revenue,
                       COUNT(DISTINCT user_id)      AS paying_students
                FROM collections
                WHERE deleted_at IS NULL
                  {dt_period}
                  AND payment_type NOT IN ('refund_payment','registration_payment')
                  {b_col} {bf['admission']}
            """)
            rev_row        = cur.fetchone() or {}
            total_revenue  = rev_row.get("total_revenue") or 0
            paying_stu     = rev_row.get("paying_students") or 0
            rev_per_student= int(total_revenue * 100000 / paying_stu) if paying_stu else 0

            # Registration fees
            cur.execute(f"""
                SELECT ROUND(SUM(amount)/100000,2) AS reg_fees
                FROM collections WHERE deleted_at IS NULL
                  {dt_period}
                  AND payment_type = 'registration_payment' {b_col} {bf['admission']}
            """)
            reg_fees = (cur.fetchone() or {}).get("reg_fees") or 0

            # Refunds
            cur.execute(f"""
                SELECT ROUND(SUM(amount)/100000,2) AS refunds
                FROM refunds WHERE deleted_at IS NULL
                  {created_at_period}
                  {'AND center_id IN (' + ids + ')' if branch_ids else ''}
                  {bf['admission']}
            """)
            refunds = (cur.fetchone() or {}).get("refunds") or 0

            # Bad debt (dropout pending in period)
            cur.execute(f"""
                SELECT ROUND(SUM(COALESCE(pending_payment,0))/100000,2) AS bad_debt,
                       COUNT(*) AS dropout_count
                FROM student_admissions
                WHERE deleted_at IS NULL AND status = '4'
                  {created_at_period}
                  {b_col} {bf['sa_id_bare']}
            """)
            bd_row        = cur.fetchone() or {}
            bad_debt      = bd_row.get("bad_debt") or 0
            dropout_count = bd_row.get("dropout_count") or 0

            # Rollover collectable (all active students)
            cur.execute(f"""
                SELECT ROUND(SUM(pending_payment)/100000,2) AS rollover
                FROM student_admissions
                WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20')
                  AND pending_payment > 0 {b_col} {bf['sa_id_bare']}
            """)
            rollover = (cur.fetchone() or {}).get("rollover") or 0

            net_revenue = round(total_revenue + reg_fees - refunds, 2)
            collection_efficiency = round(
                total_revenue / (total_revenue + rollover) * 100, 1
            ) if (total_revenue + rollover) else 0

            # ── Income type breakdown ────────────────────────────────────────
            cur.execute(f"""
                SELECT payment_type,
                       ROUND(SUM(amount)/100000,2) AS lakhs,
                       COUNT(*) AS txn_count
                FROM collections
                WHERE deleted_at IS NULL
                  {dt_period}
                  {b_col} {bf['admission']}
                GROUP BY payment_type ORDER BY lakhs DESC
            """)
            raw_types = cur.fetchall()

            # Map to readable income categories
            label_map = {
                "enrollment_payment": "Enrollment Fees",
                "admission":          "Admission Fees",
                "advance_payment":    "EMI Collections",
                "upcoming_payment":   "Upcoming EMI",
                "sundry_payment":     "Sundry Income",
                "Sundry":             "Sundry Income",
                "registration_payment":"Registration Fees",
                "refund_payment":     "Refunds",
                "course_change":      "Course Change",
            }
            merged: dict[str, float] = {}
            for r in raw_types:
                lbl = label_map.get(r["payment_type"], r["payment_type"] or "Other")
                merged[lbl] = round(merged.get(lbl, 0) + (r["lakhs"] or 0), 2)
            income_breakdown = [
                {"type": k, "amount_lakhs": v}
                for k, v in sorted(merged.items(), key=lambda x: -x[1])
            ]

            # ── Monthly Revenue ──────────────────────────────────────────────
            cur.execute(f"""
                SELECT DATE_FORMAT(date_time,'%b') AS lbl,
                       DATE_FORMAT(date_time,'%Y-%m') AS mk,
                       ROUND(SUM(amount)/100000,2) AS revenue_lakhs,
                       COUNT(DISTINCT user_id) AS students
                FROM collections
                WHERE deleted_at IS NULL
                  {dt_period}
                  AND payment_type NOT IN ('refund_payment','registration_payment')
                  {b_col} {bf['admission']}
                GROUP BY mk, lbl ORDER BY mk
            """)
            monthly_revenue = [dict(r) for r in cur.fetchall()]
            for r in monthly_revenue:
                r["rev_per_student"] = int(r["revenue_lakhs"] * 100000 / r["students"]) if r["students"] else 0

            # ── Centre Revenue (top 15) ──────────────────────────────────────
            cur.execute(f"""
                SELECT ce.name AS centre,
                       COUNT(DISTINCT co.user_id) AS students,
                       ROUND(SUM(co.amount)/100000,2) AS revenue_lakhs,
                       ROUND(SUM(co.amount)/NULLIF(COUNT(DISTINCT co.user_id),0),0) AS rev_per_student
                FROM collections co
                JOIN centers ce ON co.center_id = ce.id
                WHERE co.deleted_at IS NULL
                  {co_dt_period}
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  AND ce.name NOT LIKE '%Test%' AND ce.name NOT LIKE '%Dummy%'
                  {b_ce} {bf['co_adm']}
                GROUP BY ce.name ORDER BY revenue_lakhs DESC LIMIT 15
            """)
            centre_revenue = []
            for r in cur.fetchall():
                name = r["centre"].replace("Jetking ","").replace(" Learning Centre","").replace(" Learning Center","")
                centre_revenue.append({**r, "centre": name})

            # ── Pending Rollover by Centre (top 15) ─────────────────────────
            cur.execute(f"""
                SELECT ce.name AS centre,
                       COUNT(sa.id) AS students,
                       ROUND(SUM(sa.pending_payment)/100000,2) AS pending_lakhs
                FROM student_admissions sa
                JOIN centers ce ON sa.center_id = ce.id
                WHERE sa.deleted_at IS NULL AND sa.status NOT IN ('4','8','11','20')
                  AND sa.pending_payment > 0
                  AND ce.name NOT LIKE '%Test%' AND ce.name NOT LIKE '%Dummy%'
                  {b_sa} {bf['sa_id']}
                GROUP BY ce.name ORDER BY pending_lakhs DESC LIMIT 15
            """)
            pending_rollover = []
            for r in cur.fetchall():
                name = r["centre"].replace("Jetking ","").replace(" Learning Centre","").replace(" Learning Center","")
                pending_rollover.append({**r, "centre": name})

            kpis = {
                "total_students":        total_students,
                "new_students":          new_students,
                "prev_students":         prev_students,
                "centre_capacity":       centre_capacity,
                "active_batches":        active_batches,
                "enrolled_in_batches":   enrolled_in_batches,
                "capacity_util":         capacity_util,
                "total_revenue":         total_revenue,
                "reg_fees":              reg_fees,
                "refunds":               refunds,
                "bad_debt":              bad_debt,
                "dropout_count":         dropout_count,
                "net_revenue":           net_revenue,
                "rollover_collectable":  rollover,
                "rev_per_student":       rev_per_student,
                "collection_efficiency": collection_efficiency,
            }

            return {
                "kpis":             kpis,
                "income_breakdown": income_breakdown,
                "monthly_revenue":  monthly_revenue,
                "centre_revenue":   centre_revenue,
                "pending_rollover": pending_rollover,
            }


_BEP_KPI_METRICS = {
    "total_students": {
        "title": "Total Students",
        "note": "New admissions in the period plus previous students who paid in the period.",
    },
    "new_students": {
        "title": "New Students",
        "note": "Distinct students admitted in the selected period.",
    },
    "prev_students": {
        "title": "Previous Students",
        "note": "Distinct paying students admitted before the period, with a collection in the period.",
    },
    "centre_capacity": {
        "title": "Centre Capacity",
        "note": "Seats in currently active batches (status=1). Not limited to the selected month range.",
    },
    "active_batches": {
        "title": "Active Batches",
        "note": "Currently active batches (status=1). Not limited to the selected month range.",
    },
    "enrolled_in_batches": {
        "title": "Enrolled in Batches",
        "note": "Distinct students in currently active batches. Not limited to the selected month range.",
    },
    "capacity_util": {
        "title": "Capacity Utilisation",
        "note": "Enrolled in batches ÷ centre capacity. Footer matches the KPI card (global).",
    },
    "total_revenue": {
        "title": "Total Revenue",
        "note": "Collections in the period excluding refund and registration payments.",
    },
    "reg_fees": {
        "title": "Registration Fees",
        "note": "registration_payment amounts in the period.",
    },
    "net_revenue": {
        "title": "Net Revenue",
        "note": "Total revenue + registration fees − refunds. Footer matches the KPI card (global).",
    },
    "rev_per_student": {
        "title": "Revenue per Student",
        "note": "Centre revenue ÷ paying students. Footer matches the KPI card (global).",
    },
    "rollover_collectable": {
        "title": "Rollover Collectable",
        "note": "Pending payment on active admissions (statuses not in 4/8/11/20).",
    },
    "collection_efficiency": {
        "title": "Collection Efficiency",
        "note": "Revenue ÷ (revenue + rollover). Footer matches the KPI card (global).",
    },
    "refunds": {
        "title": "Refunds",
        "note": "Refund amounts created in the selected period.",
    },
    "bad_debt": {
        "title": "Bad Debt (Dropouts)",
        "note": "Pending payment on dropouts (status=4) admitted in the selected period.",
    },
}


def get_bep_kpi_detail(
    metric: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    """Centre-wise breakdown for one BEP dashboard KPI."""
    key = (metric or "").strip()
    meta = _BEP_KPI_METRICS.get(key)
    if not meta:
        raise ValueError(f"Unknown BEP KPI metric: {metric}")

    sorted_m, date_from, date_to, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    created_at_period = ym_or_day_clause("created_at", sorted_m, date_from, date_to, use_days)
    sa_created_period = ym_or_day_clause("sa.created_at", sorted_m, date_from, date_to, use_days)
    co_dt_period = ym_or_day_clause("co.date_time", sorted_m, date_from, date_to, use_days)
    sa_before = admitted_before_period("sa.created_at", sorted_m, date_from, use_days)
    dt_period = ym_or_day_clause("date_time", sorted_m, date_from, date_to, use_days)
    r_created_period = ym_or_day_clause("r.created_at", sorted_m, date_from, date_to, use_days)

    b_sa = _ids_clause(branch_ids, "sa.center_id")
    b_sa_bare = _ids_clause(branch_ids, "center_id")
    b_co = _ids_clause(branch_ids, "co.center_id")
    b_bat = _ids_clause(branch_ids, "b.center_id")
    b_r = _ids_clause(branch_ids, "r.center_id")
    bf = _batch_sql(batch_ids)

    def _rows(sql, params=None):
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                out = []
                for r in cur.fetchall():
                    row = dict(r)
                    row["centre"] = short_branch_name(row.pop("centre_name", "") or "")
                    out.append(row)
                return out

    def _one(sql, params=None):
        with _conn() as conn:
            with conn.cursor() as cur:
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                return cur.fetchone() or {}

    def _pack(columns, rows, totals):
        return {
            "metric": key,
            "title": meta["title"],
            "note": meta["note"],
            "dimension_label": "Centre",
            "columns": columns,
            "rows": rows,
            "totals": totals,
        }

    # ── Students ────────────────────────────────────────────────────────────
    if key == "new_students":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT sa.student_id) AS count
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              {sa_created_period} {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING count > 0
            ORDER BY count DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
        g = _one(f"""
            SELECT COUNT(DISTINCT student_id) AS count
            FROM student_admissions
            WHERE deleted_at IS NULL
              {created_at_period} {b_sa_bare} {bf['sa_id_bare']}
        """)
        return _pack(
            [{"key": "count", "label": "Students", "fmt": "count"}],
            rows,
            {"count": int(g.get("count") or 0)},
        )

    if key == "prev_students":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT co.user_id) AS count
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              {co_dt_period} {sa_before}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
            HAVING count > 0
            ORDER BY count DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
        g = _one(f"""
            SELECT COUNT(DISTINCT co.user_id) AS count
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              {co_dt_period} {sa_before}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
        """)
        return _pack(
            [{"key": "count", "label": "Students", "fmt": "count"}],
            rows,
            {"count": int(g.get("count") or 0)},
        )

    if key == "total_students":
        new_rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT sa.student_id) AS new_count
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              {sa_created_period} {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING new_count > 0
        """)
        prev_rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT co.user_id) AS prev_count
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              {co_dt_period} {sa_before}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
            HAVING prev_count > 0
        """)
        by_centre: dict[str, dict] = {}
        for r in new_rows:
            c = r["centre"]
            by_centre.setdefault(c, {"centre": c, "new_count": 0, "prev_count": 0})
            by_centre[c]["new_count"] = int(r.get("new_count") or 0)
        for r in prev_rows:
            c = r["centre"]
            by_centre.setdefault(c, {"centre": c, "new_count": 0, "prev_count": 0})
            by_centre[c]["prev_count"] = int(r.get("prev_count") or 0)
        rows = []
        for r in by_centre.values():
            r["total"] = int(r["new_count"]) + int(r["prev_count"])
            rows.append(r)
        rows.sort(key=lambda x: (-x["total"], x["centre"]))
        g_new = int((_one(f"""
            SELECT COUNT(DISTINCT student_id) AS count FROM student_admissions
            WHERE deleted_at IS NULL {created_at_period} {b_sa_bare} {bf['sa_id_bare']}
        """).get("count") or 0))
        g_prev = int((_one(f"""
            SELECT COUNT(DISTINCT co.user_id) AS count
            FROM collections co
            JOIN student_admissions sa ON co.admission_id = sa.id
            WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
              {co_dt_period} {sa_before}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
        """).get("count") or 0))
        return _pack(
            [
                {"key": "new_count", "label": "New", "fmt": "count"},
                {"key": "prev_count", "label": "Previous", "fmt": "count"},
                {"key": "total", "label": "Total", "fmt": "count"},
            ],
            rows,
            {"new_count": g_new, "prev_count": g_prev, "total": g_new + g_prev},
        )

    # ── Capacity ────────────────────────────────────────────────────────────
    if key == "centre_capacity":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COALESCE(SUM(b.student_capacity),0) AS count
            FROM batches b
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['b_id']}
            GROUP BY b.center_id, c2.name
            HAVING count > 0
            ORDER BY count DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
        g = _one(f"""
            SELECT COALESCE(SUM(student_capacity),0) AS count
            FROM batches
            WHERE deleted_at IS NULL AND status = '1'
              {b_sa_bare} {bf['batch_id']}
        """)
        return _pack(
            [{"key": "count", "label": "Seats", "fmt": "count"}],
            rows,
            {"count": int(g.get("count") or 0)},
        )

    if key == "active_batches":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(*) AS count
            FROM batches b
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['b_id']}
            GROUP BY b.center_id, c2.name
            HAVING count > 0
            ORDER BY count DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
        g = _one(f"""
            SELECT COUNT(*) AS count FROM batches
            WHERE deleted_at IS NULL AND status = '1'
              {b_sa_bare} {bf['batch_id']}
        """)
        return _pack(
            [{"key": "count", "label": "Batches", "fmt": "count"}],
            rows,
            {"count": int(g.get("count") or 0)},
        )

    if key == "enrolled_in_batches":
        rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT bs.student_id) AS count
            FROM batch_students bs
            JOIN batches b ON bs.batch_id = b.id
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['bs_batch']}
            GROUP BY b.center_id, c2.name
            HAVING count > 0
            ORDER BY count DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
        g = _one(f"""
            SELECT COUNT(DISTINCT bs.student_id) AS count
            FROM batch_students bs
            JOIN batches b ON bs.batch_id = b.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['bs_batch']}
        """)
        return _pack(
            [{"key": "count", "label": "Students", "fmt": "count"}],
            rows,
            {"count": int(g.get("count") or 0)},
        )

    if key == "capacity_util":
        cap_rows = _rows(f"""
            SELECT c2.name AS centre_name, COALESCE(SUM(b.student_capacity),0) AS seats
            FROM batches b
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['b_id']}
            GROUP BY b.center_id, c2.name
        """)
        enr_rows = _rows(f"""
            SELECT c2.name AS centre_name, COUNT(DISTINCT bs.student_id) AS enrolled
            FROM batch_students bs
            JOIN batches b ON bs.batch_id = b.id
            JOIN centers c2 ON b.center_id = c2.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['bs_batch']}
            GROUP BY b.center_id, c2.name
        """)
        by_centre = {}
        for r in cap_rows:
            by_centre[r["centre"]] = {
                "centre": r["centre"],
                "seats": int(r.get("seats") or 0),
                "enrolled": 0,
            }
        for r in enr_rows:
            rec = by_centre.setdefault(r["centre"], {"centre": r["centre"], "seats": 0, "enrolled": 0})
            rec["enrolled"] = int(r.get("enrolled") or 0)
        rows = []
        for rec in by_centre.values():
            seats = rec["seats"]
            enrolled = rec["enrolled"]
            if not seats and not enrolled:
                continue
            rec["util"] = round(enrolled / seats * 100, 1) if seats else 0.0
            rows.append(rec)
        rows.sort(key=lambda r: (-r["util"], r["centre"]))
        g_seats = int((_one(f"""
            SELECT COALESCE(SUM(student_capacity),0) AS count FROM batches
            WHERE deleted_at IS NULL AND status = '1'
              {b_sa_bare} {bf['batch_id']}
        """).get("count") or 0))
        g_enrolled = int((_one(f"""
            SELECT COUNT(DISTINCT bs.student_id) AS count
            FROM batch_students bs
            JOIN batches b ON bs.batch_id = b.id
            WHERE b.deleted_at IS NULL AND b.status = '1'
              {b_bat} {bf['bs_batch']}
        """).get("count") or 0))
        return _pack(
            [
                {"key": "enrolled", "label": "Enrolled", "fmt": "count"},
                {"key": "seats", "label": "Seats", "fmt": "count"},
                {"key": "util", "label": "Util %", "fmt": "pct"},
            ],
            rows,
            {
                "enrolled": g_enrolled,
                "seats": g_seats,
                "util": round(g_enrolled / g_seats * 100, 1) if g_seats else 0.0,
            },
        )

    # ── Revenue ─────────────────────────────────────────────────────────────
    if key in ("total_revenue", "rev_per_student"):
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(DISTINCT co.user_id) AS students,
                   ROUND(SUM(co.amount)/100000,2) AS revenue_lakhs
            FROM collections co
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL
              {co_dt_period}
              AND co.payment_type NOT IN ('refund_payment','registration_payment')
              {b_co} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
            HAVING revenue_lakhs > 0 OR students > 0
            ORDER BY revenue_lakhs DESC, c2.name
        """)
        for r in rows:
            stu = int(r.get("students") or 0)
            rev = float(r.get("revenue_lakhs") or 0)
            r["students"] = stu
            r["revenue_lakhs"] = rev
            r["rev_per_student"] = int(round(rev * 100000 / stu)) if stu else 0
        g = _one(f"""
            SELECT COUNT(DISTINCT user_id) AS students,
                   ROUND(SUM(amount)/100000,2) AS revenue_lakhs
            FROM collections
            WHERE deleted_at IS NULL
              {dt_period}
              AND payment_type NOT IN ('refund_payment','registration_payment')
              {b_sa_bare} {bf['admission']}
        """)
        g_stu = int(g.get("students") or 0)
        g_rev = float(g.get("revenue_lakhs") or 0)
        g_rps = int(round(g_rev * 100000 / g_stu)) if g_stu else 0
        if key == "total_revenue":
            return _pack(
                [
                    {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                    {"key": "students", "label": "Students", "fmt": "count"},
                ],
                rows,
                {"revenue_lakhs": g_rev, "students": g_stu},
            )
        return _pack(
            [
                {"key": "rev_per_student", "label": "Rev/Student", "fmt": "rupees"},
                {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                {"key": "students", "label": "Students", "fmt": "count"},
            ],
            rows,
            {"rev_per_student": g_rps, "revenue_lakhs": g_rev, "students": g_stu},
        )

    if key == "reg_fees":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(DISTINCT co.user_id) AS students,
                   ROUND(SUM(co.amount)/100000,2) AS revenue_lakhs
            FROM collections co
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL
              {co_dt_period}
              AND co.payment_type = 'registration_payment'
              {b_co} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
            HAVING revenue_lakhs > 0
            ORDER BY revenue_lakhs DESC, c2.name
        """)
        for r in rows:
            r["students"] = int(r.get("students") or 0)
            r["revenue_lakhs"] = float(r.get("revenue_lakhs") or 0)
        g = _one(f"""
            SELECT COUNT(DISTINCT user_id) AS students,
                   ROUND(SUM(amount)/100000,2) AS revenue_lakhs
            FROM collections
            WHERE deleted_at IS NULL
              {dt_period}
              AND payment_type = 'registration_payment'
              {b_sa_bare} {bf['admission']}
        """)
        return _pack(
            [
                {"key": "revenue_lakhs", "label": "Fees", "fmt": "lakhs"},
                {"key": "students", "label": "Students", "fmt": "count"},
            ],
            rows,
            {
                "revenue_lakhs": float(g.get("revenue_lakhs") or 0),
                "students": int(g.get("students") or 0),
            },
        )

    if key == "refunds":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(*) AS count,
                   ROUND(SUM(r.amount)/100000,2) AS revenue_lakhs
            FROM refunds r
            JOIN centers c2 ON r.center_id = c2.id
            WHERE r.deleted_at IS NULL
              {r_created_period} {b_r} {bf['r_adm']}
            GROUP BY r.center_id, c2.name
            HAVING revenue_lakhs > 0 OR count > 0
            ORDER BY revenue_lakhs DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
            r["revenue_lakhs"] = float(r.get("revenue_lakhs") or 0)
        g = _one(f"""
            SELECT COUNT(*) AS count, ROUND(SUM(amount)/100000,2) AS revenue_lakhs
            FROM refunds
            WHERE deleted_at IS NULL
              {created_at_period} {b_sa_bare} {bf['admission']}
        """)
        return _pack(
            [
                {"key": "revenue_lakhs", "label": "Refunds", "fmt": "lakhs"},
                {"key": "count", "label": "Count", "fmt": "count"},
            ],
            rows,
            {
                "revenue_lakhs": float(g.get("revenue_lakhs") or 0),
                "count": int(g.get("count") or 0),
            },
        )

    if key == "bad_debt":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(*) AS count,
                   ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS revenue_lakhs
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL AND sa.status = '4'
              {sa_created_period} {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING count > 0 OR revenue_lakhs > 0
            ORDER BY revenue_lakhs DESC, c2.name
        """)
        for r in rows:
            r["count"] = int(r.get("count") or 0)
            r["revenue_lakhs"] = float(r.get("revenue_lakhs") or 0)
        g = _one(f"""
            SELECT COUNT(*) AS count,
                   ROUND(SUM(COALESCE(pending_payment,0))/100000,2) AS revenue_lakhs
            FROM student_admissions
            WHERE deleted_at IS NULL AND status = '4'
              {created_at_period} {b_sa_bare} {bf['sa_id_bare']}
        """)
        return _pack(
            [
                {"key": "revenue_lakhs", "label": "Bad Debt", "fmt": "lakhs"},
                {"key": "count", "label": "Dropouts", "fmt": "count"},
            ],
            rows,
            {
                "revenue_lakhs": float(g.get("revenue_lakhs") or 0),
                "count": int(g.get("count") or 0),
            },
        )

    if key == "rollover_collectable":
        rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   COUNT(*) AS students,
                   ROUND(SUM(sa.pending_payment)/100000,2) AS revenue_lakhs
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              AND sa.status NOT IN ('4','8','11','20')
              AND sa.pending_payment > 0
              {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
            HAVING revenue_lakhs > 0
            ORDER BY revenue_lakhs DESC, c2.name
        """)
        for r in rows:
            r["students"] = int(r.get("students") or 0)
            r["revenue_lakhs"] = float(r.get("revenue_lakhs") or 0)
        g = _one(f"""
            SELECT COUNT(*) AS students,
                   ROUND(SUM(pending_payment)/100000,2) AS revenue_lakhs
            FROM student_admissions
            WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20')
              AND pending_payment > 0
              {b_sa_bare} {bf['sa_id_bare']}
        """)
        return _pack(
            [
                {"key": "revenue_lakhs", "label": "Pending", "fmt": "lakhs"},
                {"key": "students", "label": "Students", "fmt": "count"},
            ],
            rows,
            {
                "revenue_lakhs": float(g.get("revenue_lakhs") or 0),
                "students": int(g.get("students") or 0),
            },
        )

    if key in ("net_revenue", "collection_efficiency"):
        rev_rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   ROUND(SUM(CASE WHEN co.payment_type NOT IN ('refund_payment','registration_payment')
                                  THEN co.amount ELSE 0 END)/100000,2) AS revenue_lakhs,
                   ROUND(SUM(CASE WHEN co.payment_type = 'registration_payment'
                                  THEN co.amount ELSE 0 END)/100000,2) AS reg_lakhs
            FROM collections co
            JOIN centers c2 ON co.center_id = c2.id
            WHERE co.deleted_at IS NULL
              {co_dt_period} {b_co} {bf['co_adm']}
            GROUP BY co.center_id, c2.name
        """)
        refund_rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   ROUND(SUM(r.amount)/100000,2) AS refund_lakhs
            FROM refunds r
            JOIN centers c2 ON r.center_id = c2.id
            WHERE r.deleted_at IS NULL
              {r_created_period} {b_r} {bf['r_adm']}
            GROUP BY r.center_id, c2.name
        """)
        rollover_rows = _rows(f"""
            SELECT c2.name AS centre_name,
                   ROUND(SUM(sa.pending_payment)/100000,2) AS rollover_lakhs
            FROM student_admissions sa
            JOIN centers c2 ON sa.center_id = c2.id
            WHERE sa.deleted_at IS NULL
              AND sa.status NOT IN ('4','8','11','20')
              AND sa.pending_payment > 0
              {b_sa} {bf['sa_id']}
            GROUP BY sa.center_id, c2.name
        """)
        by_centre: dict[str, dict] = {}
        for r in rev_rows:
            c = r["centre"]
            by_centre.setdefault(c, {
                "centre": c, "revenue_lakhs": 0.0, "reg_lakhs": 0.0,
                "refund_lakhs": 0.0, "rollover_lakhs": 0.0,
            })
            by_centre[c]["revenue_lakhs"] = float(r.get("revenue_lakhs") or 0)
            by_centre[c]["reg_lakhs"] = float(r.get("reg_lakhs") or 0)
        for r in refund_rows:
            c = r["centre"]
            by_centre.setdefault(c, {
                "centre": c, "revenue_lakhs": 0.0, "reg_lakhs": 0.0,
                "refund_lakhs": 0.0, "rollover_lakhs": 0.0,
            })
            by_centre[c]["refund_lakhs"] = float(r.get("refund_lakhs") or 0)
        for r in rollover_rows:
            c = r["centre"]
            by_centre.setdefault(c, {
                "centre": c, "revenue_lakhs": 0.0, "reg_lakhs": 0.0,
                "refund_lakhs": 0.0, "rollover_lakhs": 0.0,
            })
            by_centre[c]["rollover_lakhs"] = float(r.get("rollover_lakhs") or 0)

        rows = []
        for rec in by_centre.values():
            rev = float(rec["revenue_lakhs"])
            reg = float(rec["reg_lakhs"])
            refund = float(rec["refund_lakhs"])
            rollover = float(rec["rollover_lakhs"])
            rec["net_revenue"] = round(rev + reg - refund, 2)
            rec["efficiency"] = round(rev / (rev + rollover) * 100, 1) if (rev + rollover) else 0.0
            if key == "net_revenue" and rec["net_revenue"] == 0 and rev == 0 and reg == 0 and refund == 0:
                continue
            if key == "collection_efficiency" and rev == 0 and rollover == 0:
                continue
            rows.append(rec)

        g_rev = float((_one(f"""
            SELECT ROUND(SUM(amount)/100000,2) AS v FROM collections
            WHERE deleted_at IS NULL {dt_period}
              AND payment_type NOT IN ('refund_payment','registration_payment')
              {b_sa_bare} {bf['admission']}
        """).get("v") or 0))
        g_reg = float((_one(f"""
            SELECT ROUND(SUM(amount)/100000,2) AS v FROM collections
            WHERE deleted_at IS NULL {dt_period}
              AND payment_type = 'registration_payment'
              {b_sa_bare} {bf['admission']}
        """).get("v") or 0))
        g_refund = float((_one(f"""
            SELECT ROUND(SUM(amount)/100000,2) AS v FROM refunds
            WHERE deleted_at IS NULL {created_at_period}
              {b_sa_bare} {bf['admission']}
        """).get("v") or 0))
        g_rollover = float((_one(f"""
            SELECT ROUND(SUM(pending_payment)/100000,2) AS v FROM student_admissions
            WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20')
              AND pending_payment > 0 {b_sa_bare} {bf['sa_id_bare']}
        """).get("v") or 0))
        g_net = round(g_rev + g_reg - g_refund, 2)
        g_eff = round(g_rev / (g_rev + g_rollover) * 100, 1) if (g_rev + g_rollover) else 0.0

        if key == "net_revenue":
            rows.sort(key=lambda r: (-r["net_revenue"], r["centre"]))
            return _pack(
                [
                    {"key": "net_revenue", "label": "Net Revenue", "fmt": "lakhs"},
                    {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                    {"key": "reg_lakhs", "label": "Reg Fees", "fmt": "lakhs"},
                    {"key": "refund_lakhs", "label": "Refunds", "fmt": "lakhs"},
                ],
                rows,
                {
                    "net_revenue": g_net,
                    "revenue_lakhs": g_rev,
                    "reg_lakhs": g_reg,
                    "refund_lakhs": g_refund,
                },
            )

        rows.sort(key=lambda r: (-r["efficiency"], r["centre"]))
        return _pack(
            [
                {"key": "efficiency", "label": "Efficiency %", "fmt": "pct"},
                {"key": "revenue_lakhs", "label": "Revenue", "fmt": "lakhs"},
                {"key": "rollover_lakhs", "label": "Rollover", "fmt": "lakhs"},
            ],
            rows,
            {
                "efficiency": g_eff,
                "revenue_lakhs": g_rev,
                "rollover_lakhs": g_rollover,
            },
        )

    raise ValueError(f"Unknown BEP KPI metric: {metric}")


# ─── Comparison Dashboard ─────────────────────────────────────────────────────

@_ttl_cached("comparison")
def get_comparison_data(
    branch_ids: list[int] | None,
    months: list[str] | None,
    filter_from: str | None = None,
    filter_to: str | None = None,
    batch_ids: list[int] | None = None,
):
    sorted_m, date_from, date_to, use_days = resolve_period(
        months, filter_from, filter_to, default_last_12=True
    )
    created_at_period = ym_or_day_clause("created_at", sorted_m, date_from, date_to, use_days)
    co_dt_period = ym_or_day_clause("co.date_time", sorted_m, date_from, date_to, use_days)
    sa_before = admitted_before_period("sa.created_at", sorted_m, date_from, use_days)
    dt_period = ym_or_day_clause("date_time", sorted_m, date_from, date_to, use_days)
    e_created_period = ym_or_day_clause("e.created_at", sorted_m, date_from, date_to, use_days)

    with _conn() as conn:
        with conn.cursor() as cur:
            # Determine which centre_ids to include
            if branch_ids:
                ids = ",".join(str(int(b)) for b in branch_ids)
                centre_filter = f"AND co.center_id IN ({ids})"
            else:
                centre_filter = ""
            bf = _batch_sql(batch_ids)

            # Revenue + paying students per centre (drives top-15 selection)
            cur.execute(f"""
                SELECT co.center_id, ce.name AS full_name,
                       REPLACE(REPLACE(REPLACE(ce.name,'Jetking ',''),' Learning Centre',''),' Learning Center','') AS centre,
                       ROUND(SUM(co.amount)/100000,2) AS revenue_lakhs,
                       COUNT(DISTINCT co.user_id) AS paying_students
                FROM collections co JOIN centers ce ON co.center_id=ce.id
                WHERE co.deleted_at IS NULL
                  {co_dt_period}
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  AND ce.name NOT LIKE '%Test%' AND ce.name NOT LIKE '%Dummy%'
                  {centre_filter} {bf['co_adm']}
                GROUP BY co.center_id, ce.name
                ORDER BY revenue_lakhs DESC
                {'LIMIT 15' if not branch_ids else ''}
            """)
            rev_rows = {r['center_id']: r for r in cur.fetchall()}
            if not rev_rows:
                return {"data": [], "period": sorted_m}

            cids = ",".join(str(c) for c in rev_rows)

            # New students per centre
            cur.execute(f"""
                SELECT center_id, COUNT(DISTINCT student_id) AS new_students
                FROM student_admissions
                WHERE deleted_at IS NULL
                  {created_at_period}
                  AND center_id IN ({cids})
                  {bf['sa_id_bare']}
                GROUP BY center_id
            """)
            new_stu = {r['center_id']: r['new_students'] for r in cur.fetchall()}

            # Previous students (paying in period but admitted before period)
            cur.execute(f"""
                SELECT co.center_id, COUNT(DISTINCT co.user_id) AS prev_students
                FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
                  {co_dt_period}
                  {sa_before}
                  AND co.payment_type NOT IN ('refund_payment','registration_payment')
                  AND co.center_id IN ({cids})
                  {bf['co_adm']}
                GROUP BY co.center_id
            """)
            prev_stu = {r['center_id']: r['prev_students'] for r in cur.fetchall()}

            # Dropouts + bad debt per centre
            cur.execute(f"""
                SELECT center_id, COUNT(*) AS dropout_count,
                       ROUND(SUM(COALESCE(pending_payment,0))/100000,2) AS bad_debt_lakhs
                FROM student_admissions
                WHERE deleted_at IS NULL AND status='4'
                  {created_at_period}
                  AND center_id IN ({cids})
                  {bf['sa_id_bare']}
                GROUP BY center_id
            """)
            dropout = {r['center_id']: r for r in cur.fetchall()}

            # Recovered writeoffs per centre
            cur.execute(f"""
                SELECT center_id, COUNT(*) AS rec_count,
                       ROUND(SUM(COALESCE(amount,0))/100000,2) AS rec_lakhs
                FROM writeoffs
                WHERE deleted_at IS NULL AND status=1
                  {created_at_period}
                  AND center_id IN ({cids})
                  {bf['w_bare']}
                GROUP BY center_id
            """)
            writeoffs = {r['center_id']: r for r in cur.fetchall()}

            # Active batch capacity + count per centre
            cur.execute(f"""
                SELECT center_id,
                       COALESCE(SUM(student_capacity),0) AS capacity,
                       COUNT(*) AS active_batches
                FROM batches
                WHERE deleted_at IS NULL AND status='1'
                  AND center_id IN ({cids})
                  {bf['batch_id']}
                GROUP BY center_id
            """)
            capacity = {r['center_id']: r for r in cur.fetchall()}

            # Students enrolled in active batches
            cur.execute(f"""
                SELECT b.center_id, COUNT(DISTINCT bs.student_id) AS enrolled
                FROM batch_students bs JOIN batches b ON bs.batch_id=b.id
                WHERE b.deleted_at IS NULL AND b.status='1'
                  AND b.center_id IN ({cids})
                  {bf['bs_batch']}
                GROUP BY b.center_id
            """)
            enrolled = {r['center_id']: r['enrolled'] for r in cur.fetchall()}

            # Rollover (pending dues for active students)
            cur.execute(f"""
                SELECT center_id, ROUND(SUM(pending_payment)/100000,2) AS rollover_lakhs
                FROM student_admissions
                WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20')
                  AND pending_payment > 0
                  AND center_id IN ({cids})
                  {bf['sa_id_bare']}
                GROUP BY center_id
            """)
            rollover = {r['center_id']: r['rollover_lakhs'] for r in cur.fetchall()}

            # Registration fees per centre
            cur.execute(f"""
                SELECT center_id, ROUND(SUM(amount)/100000,2) AS reg_fees
                FROM collections
                WHERE deleted_at IS NULL
                  {dt_period}
                  AND payment_type='registration_payment'
                  AND center_id IN ({cids})
                  {bf['admission']}
                GROUP BY center_id
            """)
            reg = {r['center_id']: r['reg_fees'] for r in cur.fetchall()}

            # Refunds per centre
            cur.execute(f"""
                SELECT center_id, ROUND(SUM(amount)/100000,2) AS refunds_lakhs
                FROM collections
                WHERE deleted_at IS NULL
                  {dt_period}
                  AND payment_type='refund_payment'
                  AND center_id IN ({cids})
                  {bf['admission']}
                GROUP BY center_id
            """)
            refunds = {r['center_id']: r['refunds_lakhs'] for r in cur.fetchall()}

    # CRM leads — match by exact full centre name
    full_names = {r['full_name'] for r in rev_rows.values()}
    crm_data   = {}
    try:
        with _crm_conn() as cconn:
            with cconn.cursor() as cc:
                # Build IN clause for CRM branch names
                quoted_names = ",".join(f"'{n.replace(chr(39), chr(39)+chr(39))}'" for n in full_names)
                cc.execute(f"""
                    SELECT b.name AS full_name,
                           COUNT(e.id) AS total_leads,
                           SUM(CASE WHEN qs.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled_leads
                    FROM enquiries e
                    JOIN branch b ON e.branch_id=b.id
                    LEFT JOIN inquiry_status qs ON e.status=qs.id
                    WHERE 1=1 {e_created_period}
                      AND b.name IN ({quoted_names})
                    GROUP BY b.name
                """)
                for r in cc.fetchall():
                    crm_data[r['full_name']] = r
    except Exception:
        pass  # CRM unavailable — still return LMS data

    # Assemble per-centre rows
    data = []
    for cid, r in rev_rows.items():
        cap     = capacity.get(cid, {})
        cap_val = int(cap.get('capacity') or 0)
        enr     = enrolled.get(cid, 0)
        occ     = round(enr / cap_val * 100, 1) if cap_val else 0

        ns  = new_stu.get(cid, 0)
        ps  = prev_stu.get(cid, 0)
        rev = float(r['revenue_lakhs'] or 0)
        pay = r['paying_students'] or 0

        d   = dropout.get(cid, {})
        w   = writeoffs.get(cid, {})
        crm = crm_data.get(r['full_name'], {})

        total_leads   = int(crm.get('total_leads') or 0)
        enrolled_leads = int(crm.get('enrolled_leads') or 0)
        conv_rate     = round(enrolled_leads / total_leads * 100, 1) if total_leads else 0

        data.append({
            'centre_id':       cid,
            'centre':          r['centre'],
            # Students
            'total_students':  ns + ps,
            'new_students':    ns,
            'prev_students':   ps,
            # Dropout / Bad Debt
            'dropout_count':   int(d.get('dropout_count') or 0),
            'bad_debt_lakhs':  float(d.get('bad_debt_lakhs') or 0),
            'rec_count':       int(w.get('rec_count') or 0),
            'rec_lakhs':       float(w.get('rec_lakhs') or 0),
            # Capacity
            'centre_capacity': cap_val,
            'active_batches':  int(cap.get('active_batches') or 0),
            'enrolled_seats':  enr,
            'occupancy_pct':   occ,
            # Revenue
            'revenue_lakhs':   rev,
            'reg_fees_lakhs':  float(reg.get(cid) or 0),
            'rev_per_student': int(rev * 100000 / pay) if pay else 0,
            'rollover_lakhs':  float(rollover.get(cid) or 0),
            'refunds_lakhs':   float(refunds.get(cid) or 0),
            # CRM Leads
            'total_leads':      total_leads,
            'enrolled_leads':   enrolled_leads,
            'conv_rate_pct':    conv_rate,
        })

    return {"data": data, "period": sorted_m}


# ─── Assistant helpers (dashboard-parity; same date/branch logic as above) ───

