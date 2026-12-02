"""
Analytics assistant query helpers — narrow, single-purpose queries built
specifically for chat-assistant metric intents that don't map 1:1 to a full
dashboard payload (unlike features.analytics.core.dashboard_loaders).
"""

from features.analytics.core.db_connection import _conn, _crm_conn
from features.analytics.core.branch_mapping import (
    short_branch_name,
    lms_center_ids_to_crm_branch_ids,
    _crm_branch_clause,
)
from features.analytics.core.dashboard_loaders import get_marketing_data


def _assistant_months(months: list[str] | None) -> list[str]:
    from features.analytics.core.time import last_n_months
    if months:
        return sorted(months)
    return last_n_months(12)


def _branch_clause_lms(branch_ids: list[int] | None, alias: str = "") -> str:
    if not branch_ids:
        return ""
    p = f"{alias}." if alias else ""
    ids = ",".join(str(int(b)) for b in branch_ids)
    col = f"{p}center_id" if alias else "center_id"
    return f"AND {col} IN ({ids})"


def get_branch_enrollment_rows(branch_ids: list[int] | None, months: list[str] | None) -> list[dict]:
    sorted_m = _assistant_months(months)
    date_from = sorted_m[0] + "-01"
    last = sorted_m[-1]
    yl, ml = int(last[:4]), int(last[5:7])
    ml += 1
    if ml > 12:
        ml, yl = 1, yl + 1
    date_to = f"{yl}-{ml:02d}-01"
    b = _branch_clause_lms(branch_ids, "sa")
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT c.name AS branch, COUNT(DISTINCT sa.student_id) AS students
                FROM student_admissions sa
                JOIN centers c ON sa.center_id = c.id
                WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL
                  AND sa.created_at >= %s AND sa.created_at < %s
                  AND c.name NOT LIKE '%%TEST%%' AND c.name NOT LIKE '%%Dummy%%'
                  {b}
                GROUP BY c.id, c.name
                ORDER BY students DESC
                LIMIT 15
            """, (date_from, date_to))
            return [dict(r) for r in cur.fetchall()]


def get_branch_dropout_rows(branch_ids: list[int] | None, months: list[str] | None) -> list[dict]:
    b = _branch_clause_lms(branch_ids, "sa")
    m_clause = ""
    if months:
        sorted_m = _assistant_months(months)
        m_in = ",".join(f"'{m}'" for m in sorted_m)
        m_clause = f"AND DATE_FORMAT(sa.created_at,'%Y-%m') IN ({m_in})"
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT c.name AS branch,
                       COUNT(sa.id) AS dropout_count,
                       ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS bad_debt_lakhs
                FROM student_admissions sa
                JOIN centers c ON sa.center_id = c.id
                WHERE sa.deleted_at IS NULL AND sa.status = '4'
                  AND c.name NOT LIKE '%%TEST%%' AND c.name NOT LIKE '%%Dummy%%'
                  AND c.name NOT LIKE '%%App Registration%%'
                  {m_clause}
                  {b}
                GROUP BY c.id, c.name
                HAVING bad_debt_lakhs > 0
                ORDER BY bad_debt_lakhs DESC
                LIMIT 15
            """)
            return [dict(r) for r in cur.fetchall()]


def get_branch_recovered_rows(branch_ids: list[int] | None) -> list[dict]:
    """Recovered bad debt (approved writeoffs) per branch — not month-scoped,
    same as the scalar recovered KPI, since recoveries are recorded at
    approval time and often fall outside the dropout's original period."""
    b = _branch_clause_lms(branch_ids, "w")
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT c.name AS branch,
                       COUNT(w.id) AS recovered_count,
                       ROUND(SUM(COALESCE(w.amount,0))/100000,2) AS recovered_lakhs
                FROM writeoffs w
                JOIN centers c ON w.center_id = c.id
                WHERE w.deleted_at IS NULL AND w.status = 1
                  AND c.name NOT LIKE '%%TEST%%' AND c.name NOT LIKE '%%Dummy%%'
                  {b}
                GROUP BY c.id, c.name
                HAVING recovered_lakhs > 0
                ORDER BY recovered_lakhs DESC
                LIMIT 15
            """)
            return [dict(r) for r in cur.fetchall()]


def get_payment_type_rows(branch_ids: list[int] | None, months: list[str] | None) -> list[dict]:
    sorted_m = _assistant_months(months)
    m_in = ",".join(f"'{m}'" for m in sorted_m)
    b = _branch_clause_lms(branch_ids)
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT payment_type,
                       ROUND(SUM(COALESCE(amount,0))/100000,2) AS amount_lakhs,
                       COUNT(*) AS txn_count
                FROM collections
                WHERE deleted_at IS NULL
                  AND DATE_FORMAT(date_time,'%Y-%m') IN ({m_in})
                  {b}
                GROUP BY payment_type
                ORDER BY amount_lakhs DESC
            """)
            return [dict(r) for r in cur.fetchall()]


def get_branch_avg_revenue_rows(branch_ids: list[int] | None, months: list[str] | None) -> list[dict]:
    sorted_m = _assistant_months(months)
    m_in = ",".join(f"'{m}'" for m in sorted_m)
    b = _branch_clause_lms(branch_ids, "sa")
    b_co = _branch_clause_lms(branch_ids, "co")
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT c.name AS branch,
                       ROUND(SUM(COALESCE(co.amount,0)) / NULLIF(COUNT(DISTINCT sa.student_id), 0) / 1000, 2)
                           AS avg_revenue_per_student_K,
                       COUNT(DISTINCT sa.student_id) AS students
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                JOIN centers c ON sa.center_id = c.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND c.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment')
                  AND DATE_FORMAT(co.date_time,'%Y-%m') IN ({m_in})
                  AND c.name NOT LIKE '%TEST%' AND c.name NOT LIKE '%Dummy%%'
                  {b_co}
                GROUP BY c.id, c.name
                HAVING students > 0
                ORDER BY avg_revenue_per_student_K DESC
                LIMIT 15
            """)
            return [dict(r) for r in cur.fetchall()]


def get_branch_batch_capacity_rows(branch_ids: list[int] | None) -> list[dict]:
    b = _branch_clause_lms(branch_ids, "b")
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT c.name AS branch,
                       COALESCE(SUM(b.student_capacity), 0) AS batch_capacity,
                       COUNT(*) AS active_batches
                FROM batches b
                JOIN centers c ON b.center_id = c.id
                WHERE b.deleted_at IS NULL AND b.status = '1' AND c.deleted_at IS NULL
                  AND c.name NOT LIKE '%TEST%' AND c.name NOT LIKE '%Dummy%%'
                  {b}
                GROUP BY c.id, c.name
                HAVING batch_capacity > 0
                ORDER BY batch_capacity DESC
                LIMIT 15
            """)
            return [dict(r) for r in cur.fetchall()]


def get_course_enrollment_rows(branch_ids: list[int] | None, months: list[str] | None) -> list[dict]:
    sorted_m = _assistant_months(months)
    date_from = sorted_m[0] + "-01"
    last = sorted_m[-1]
    yl, ml = int(last[:4]), int(last[5:7])
    ml += 1
    if ml > 12:
        ml, yl = 1, yl + 1
    date_to = f"{yl}-{ml:02d}-01"
    b = _branch_clause_lms(branch_ids, "sa")
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT c.course AS course_name, COUNT(DISTINCT sa.student_id) AS students
                FROM student_admissions sa
                JOIN courses c ON sa.course_id = c.id
                WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL
                  AND sa.created_at >= %s AND sa.created_at < %s
                  {b}
                GROUP BY c.id, c.course
                ORDER BY students DESC
                LIMIT 10
            """, (date_from, date_to))
            return [dict(r) for r in cur.fetchall()]


def get_course_revenue_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
    limit: int = 10,
) -> list[dict]:
    """Individual courses ranked by fee revenue — matches registry course_revenue SQL."""
    sorted_m = _assistant_months(months)
    m_in = ",".join(f"'{m}'" for m in sorted_m)
    b = _branch_clause_lms(branch_ids, "sa")
    lim = max(1, min(int(limit or 10), 25))
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT c.course AS course_name,
                       ROUND(SUM(COALESCE(co.amount, 0)) / 100000, 2) AS revenue_lakhs,
                       COUNT(DISTINCT sa.student_id) AS students
                FROM collections co
                JOIN student_admissions sa ON co.admission_id = sa.id
                JOIN courses c ON sa.course_id = c.id
                WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND c.deleted_at IS NULL
                  AND co.payment_type NOT IN ('refund_payment', 'registration_payment')
                  AND DATE_FORMAT(co.date_time, '%Y-%m') IN ({m_in})
                  {b}
                GROUP BY c.id, c.course
                ORDER BY revenue_lakhs DESC
                LIMIT {lim}
            """)
            return [dict(r) for r in cur.fetchall()]


def get_pending_dues_row(branch_ids: list[int] | None) -> dict:
    b = _branch_clause_lms(branch_ids)
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT ROUND(SUM(COALESCE(pending_payment,0))/100000,2) AS pending_lakhs,
                       COUNT(DISTINCT student_id) AS student_count
                FROM student_admissions
                WHERE deleted_at IS NULL
                  AND status NOT IN ('4','8','11','20') AND pending_payment > 0
                  {b}
            """)
            return dict(cur.fetchone() or {"pending_lakhs": 0, "student_count": 0})


def get_refunds_row(branch_ids: list[int] | None, months: list[str] | None) -> dict:
    sorted_m = _assistant_months(months)
    m_in = ",".join(f"'{m}'" for m in sorted_m)
    b = _branch_clause_lms(branch_ids)
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ROUND(SUM(COALESCE(amount,0))/100000,2) AS refund_lakhs,
                       COUNT(*) AS refund_count
                FROM refunds
                WHERE deleted_at IS NULL
                  AND DATE_FORMAT(created_at,'%Y-%m') IN ("""
                + m_in
                + """)
                """
                + b
            )
            row = dict(cur.fetchone() or {})
            return {
                "refund_lakhs": row.get("refund_lakhs") or 0,
                "refund_count": row.get("refund_count") or 0,
            }


def get_yoy_collection_row(
    branch_ids: list[int] | None = None,
    months: list[str] | None = None,
) -> dict:
    b = _branch_clause_lms(branch_ids, "co")
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    ROUND(SUM(CASE WHEN co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')
                        THEN COALESCE(co.amount,0) ELSE 0 END)/100000,2) AS this_year_lakhs,
                    ROUND(SUM(CASE WHEN co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 23 MONTH),'%Y-%m-01')
                        AND co.date_time < DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')
                        THEN COALESCE(co.amount,0) ELSE 0 END)/100000,2) AS last_year_lakhs
                FROM collections co
                WHERE co.deleted_at IS NULL AND co.payment_type NOT IN ('refund_payment')
                """
                + b
            )
            return dict(cur.fetchone() or {})


def get_this_month_collection_row(branch_ids: list[int] | None = None) -> dict:
    from features.analytics.core.time import current_month, today_ist

    b = _branch_clause_lms(branch_ids)
    month_key = current_month()
    month_label = today_ist().strftime("%b %Y")
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT ROUND(SUM(COALESCE(amount,0))/100000,2) AS collection_lakhs,
                       COUNT(*) AS transactions
                FROM collections
                WHERE deleted_at IS NULL
                  AND DATE_FORMAT(date_time,%s) = %s
                  AND payment_type NOT IN ('refund_payment')
                """
                + b,
                ("%Y-%m", month_key),
            )
            row = dict(cur.fetchone() or {})
            return {
                "month": month_label,
                "collection_lakhs": row.get("collection_lakhs") or 0,
                "transactions": row.get("transactions") or 0,
            }


def get_avg_collection_per_transaction_row(
    branch_ids: list[int] | None,
    months: list[str] | None,
) -> dict:
    """Average fee collection amount per collection transaction."""
    sorted_m = _assistant_months(months)
    m_in = ",".join(f"'{m}'" for m in sorted_m)
    b = _branch_clause_lms(branch_ids)
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f"""
                SELECT ROUND(SUM(COALESCE(amount, 0)) / 100000, 2) AS total_collection_lakhs,
                       COUNT(*) AS transactions,
                       ROUND(SUM(COALESCE(amount, 0)) / NULLIF(COUNT(*), 0), 0)
                           AS avg_per_transaction_rupees
                FROM collections
                WHERE deleted_at IS NULL
                  AND payment_type NOT IN ('refund_payment')
                  AND DATE_FORMAT(date_time, '%Y-%m') IN ({m_in})
                  {b}
            """)
            row = dict(cur.fetchone() or {})
            txns = int(row.get("transactions") or 0)
            total = float(row.get("total_collection_lakhs") or 0)
            avg_rupees = int(row.get("avg_per_transaction_rupees") or 0)
            return {
                "total_collection_lakhs": total,
                "transactions": txns,
                "avg_per_transaction_rupees": avg_rupees,
            }


def get_this_month_enrollment_row(branch_ids: list[int] | None = None) -> dict:
    from features.analytics.core.time import current_month, today_ist

    b = _branch_clause_lms(branch_ids)
    month_key = current_month()
    month_label = today_ist().strftime("%b %Y")
    with _conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(DISTINCT student_id) AS new_students
                FROM student_admissions
                WHERE deleted_at IS NULL
                  AND DATE_FORMAT(created_at,%s) = %s
                """
                + b,
                ("%Y-%m", month_key),
            )
            row = dict(cur.fetchone() or {})
            return {"month": month_label, "new_students": row.get("new_students") or 0}


def get_this_month_marketing_row(branch_ids: list[int] | None = None) -> dict:
    from features.analytics.core.time import current_month
    m = current_month()
    data = get_marketing_data(branch_ids, [m])
    k = data["kpis"]
    return {
        "month": m,
        "total_leads": k["total_leads"],
        "enrolled": k["enrolled"],
        "conversion_pct": k["conversion_rate"],
    }


def fetch_collection_centre_wise_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
) -> list[dict]:
    """Verified LMS SQL — centre-wise collection (fallback when dashboard centre_data empty)."""
    branch_clause = ""
    if branch_ids:
        ids = ",".join(str(int(b)) for b in branch_ids)
        branch_clause = f"AND c.center_id IN ({ids})"

    month_clause = ""
    if months:
        quoted = ",".join(f"'{m}'" for m in months)
        month_clause = f"AND DATE_FORMAT(c.date_time, '%Y-%m') IN ({quoted})"

    with _conn() as conn:
        with conn.cursor() as cur:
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
                  {branch_clause} {month_clause}
                GROUP BY c2.id, c2.name
                HAVING total_lakhs > 0
                ORDER BY total_lakhs DESC
            """)
            return [
                {
                    "branch": short_branch_name(r["centre_name"]),
                    "collection_lakhs": r["total_lakhs"] or 0,
                }
                for r in cur.fetchall()
            ]


def _crm_month_clause(months: list[str] | None, alias: str = "e") -> str:
    if not months:
        return ""
    quoted = ",".join(f"'{m}'" for m in months)
    return f"AND DATE_FORMAT({alias}.created_at, '%Y-%m') IN ({quoted})"


def fetch_total_enquiries_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
) -> list[dict]:
    """Verified CRM SQL — total enquiry count with branch/month filters."""
    crm_ids = lms_center_ids_to_crm_branch_ids(branch_ids)
    b = _crm_branch_clause(crm_ids)
    m = _crm_month_clause(months)
    with _crm_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT COUNT(*) AS total_enquiries
                FROM enquiries e
                WHERE e.deleted_at IS NULL
                {b} {m}
                """
            )
            row = dict(cur.fetchone() or {})
            count = row.get("total_enquiries")
            if count is None:
                return []
            return [{"total_enquiries": int(count)}]


def fetch_marketing_enrolled_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
) -> list[dict]:
    """Verified CRM SQL — enrolled lead count with filters."""
    crm_ids = lms_center_ids_to_crm_branch_ids(branch_ids)
    b = _crm_branch_clause(crm_ids)
    m = _crm_month_clause(months)
    with _crm_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT COUNT(*) AS count
                FROM enquiries e
                JOIN inquiry_status ins ON e.status = ins.id
                WHERE e.deleted_at IS NULL
                  AND ins.name = 'Enrolled'
                {b} {m}
                """
            )
            row = dict(cur.fetchone() or {})
            count = row.get("count")
            if count is None:
                return []
            return [{"status": "Enrolled", "count": int(count)}]

