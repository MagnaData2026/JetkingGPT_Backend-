"""
Row-level LMS / CRM queries when the user asks for records (list, show all, details)
—not dashboard KPI summaries.
"""
from __future__ import annotations

import features.analytics.core.db as analytics_db


def _date_range(months: list[str] | None) -> tuple[str, str, list[str]]:
    sorted_m = analytics_db._assistant_months(months)
    date_from = sorted_m[0] + "-01"
    last = sorted_m[-1]
    yl, ml = int(last[:4]), int(last[5:7])
    ml += 1
    if ml > 12:
        ml, yl = 1, yl + 1
    return date_from, f"{yl}-{ml:02d}-01", sorted_m


def _lms_branch_ids(question: str, ui_branch_ids: list[int] | None) -> list[int] | None:
    from features.analytics.core.metrics import _extract_branch_keyword, _BRANCH_KEYWORD_STOP

    named = analytics_db.find_centers_in_question(question)
    if len(named) == 1:
        return [int(named[0]["id"])]

    kw = _extract_branch_keyword(question)
    if kw and kw not in _BRANCH_KEYWORD_STOP:
        center = analytics_db.lookup_center_by_keyword(kw)
        if center:
            return [int(center["id"])]
    return ui_branch_ids


def _crm_branch_ids(lms_ids: list[int] | None) -> list[int] | None:
    if not lms_ids:
        return None
    crm = analytics_db.lms_center_ids_to_crm_branch_ids(lms_ids)
    return crm if crm else [-1]


def _domain(question: str) -> str | None:
    q = question.lower()
    if any(w in q for w in ("lead", "enquir", "prospect", "inquiry")):
        return "crm_enquiries"
    if any(w in q for w in ("collection", "payment", "transaction", "receipt")):
        if "student" not in q and "admission" not in q and "enroll" not in q:
            return "lms_collections"
    if any(w in q for w in ("admission", "admit", "enroll", "student")):
        return "lms_admissions"
    return None


def _fetch_lms_admissions(
    branch_ids: list[int] | None,
    months: list[str] | None,
    branch_label: str = "",
) -> list[dict]:
    date_from, date_to, _ = _date_range(months)
    b = analytics_db._branch_clause_lms(branch_ids, "sa")
    with analytics_db._conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT sa.id AS admission_id,
                       sa.student_id,
                       sa.enrollment_number,
                       TRIM(CONCAT(COALESCE(u.first_name, ''), ' ', COALESCE(u.last_name, '')))
                           AS student_name,
                       c.course AS course_name,
                       DATE(sa.created_at) AS admitted_on
                FROM student_admissions sa
                LEFT JOIN users u ON sa.student_id = u.id AND u.deleted_at IS NULL
                LEFT JOIN courses c ON sa.course_id = c.id AND c.deleted_at IS NULL
                WHERE sa.deleted_at IS NULL
                  AND sa.created_at >= %s AND sa.created_at < %s
                  {b}
                ORDER BY sa.created_at DESC, sa.id DESC
                LIMIT 500
            """, (date_from, date_to))
            rows = []
            for r in cur.fetchall():
                row = dict(r)
                if branch_label:
                    row["branch"] = branch_label
                name = (row.get("student_name") or "").strip()
                row["student_name"] = name or f"Student #{row.get('student_id', '')}"
                if row.get("admitted_on") is not None:
                    row["admitted_on"] = str(row["admitted_on"])
                rows.append(row)
            return rows


def _fetch_lms_collections(
    branch_ids: list[int] | None,
    months: list[str] | None,
) -> list[dict]:
    date_from, date_to, _ = _date_range(months)
    b = analytics_db._branch_clause_lms(branch_ids, "sa")
    with analytics_db._conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT co.id AS transaction_id,
                       TRIM(CONCAT(COALESCE(u.first_name, ''), ' ', COALESCE(u.last_name, '')))
                           AS student_name,
                       c.course AS course_name,
                       co.payment_type,
                       ROUND(COALESCE(co.amount, 0) / 100000, 2) AS amount_lakhs,
                       DATE(co.date_time) AS payment_date
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                LEFT JOIN users u ON sa.student_id = u.id AND u.deleted_at IS NULL
                LEFT JOIN courses c ON sa.course_id = c.id AND c.deleted_at IS NULL
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment')
                  AND co.date_time >= %s AND co.date_time < %s
                  {b}
                ORDER BY co.date_time DESC, co.id DESC
                LIMIT 500
            """, (date_from, date_to))
            rows = []
            for r in cur.fetchall():
                row = dict(r)
                name = (row.get("student_name") or "").strip()
                if name:
                    row["student_name"] = name
                if row.get("payment_date") is not None:
                    row["payment_date"] = str(row["payment_date"])
                rows.append(row)
            return rows


def _fetch_crm_enquiries(
    crm_branch_ids: list[int] | None,
    months: list[str] | None,
) -> list[dict]:
    sorted_m = analytics_db._assistant_months(months)
    m_in = ",".join(f"'{m}'" for m in sorted_m)
    b = analytics_db._crm_branch_clause(crm_branch_ids, "e")
    with analytics_db._crm_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT e.id AS enquiry_id,
                       e.reference_no,
                       qs.name AS status_name,
                       b.name AS branch_name,
                       e.interested_in,
                       DATE(e.created_at) AS created_on
                FROM enquiries e
                LEFT JOIN inquiry_status qs ON e.status = qs.id
                LEFT JOIN branch b ON e.branch_id = b.id
                WHERE DATE_FORMAT(e.created_at, '%Y-%m') IN ({m_in})
                {b}
                ORDER BY e.created_at DESC, e.id DESC
                LIMIT 500
            """)
            rows = []
            for r in cur.fetchall():
                row = dict(r)
                if row.get("created_on") is not None:
                    row["created_on"] = str(row["created_on"])
                rows.append(row)
            return rows


def fetch_detail_rows(
    question: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
) -> tuple[str, list[dict]] | None:
    """
    Return (database, rows) for list/detail questions, or None if not applicable.
    """
    from features.analytics.core.coherence import question_wants_detail_records

    if not question_wants_detail_records(question):
        return None

    domain = _domain(question)
    if not domain:
        return None

    lms_ids = _lms_branch_ids(question, branch_ids)
    branch_label = ""
    if lms_ids and len(lms_ids) == 1:
        for b in analytics_db.get_branches():
            if int(b["id"]) == lms_ids[0]:
                branch_label = analytics_db.short_branch_name(b["name"])
                break

    if domain == "lms_admissions":
        return "lms", _fetch_lms_admissions(lms_ids, months, branch_label)
    if domain == "lms_collections":
        return "lms", _fetch_lms_collections(lms_ids, months)
    if domain == "crm_enquiries":
        return "crm", _fetch_crm_enquiries(_crm_branch_ids(lms_ids), months)

    return None
