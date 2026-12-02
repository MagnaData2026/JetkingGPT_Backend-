"""
Curated LMS + CRM schema for analytics assistant text-to-SQL fallback.
Derived from dashboard queries in analytics_db.py — not full information_schema dump.
"""
from __future__ import annotations


LMS_SCHEMA = """
DATABASE: LMS (api_smartrain) — students, fees, courses, batches

TABLE centers (id, name, deleted_at)
  — training branches / learning centres. Exclude TEST/Dummy names when ranking.

TABLE student_admissions (id, student_id, center_id, course_id, status, created_at, deleted_at,
  pending_payment, total_fees, discount_amount, final_amount)
  — status '4' = dropout/bad debt; active = status NOT IN ('4','8','11','20')

TABLE collections (id, admission_id, user_id, center_id, amount, date_time, payment_type, deleted_at)
  — payment_type NOT IN ('refund_payment') for net collections; 'registration_payment' = registration only

TABLE courses (id, course, course_type, deleted_at)
TABLE course_types (id, type)

TABLE batches (id, center_id, student_capacity, status, deleted_at) — status '1' = active
TABLE batch_students (batch_id, student_id)

TABLE writeoffs (id, admission_id, center_id, course_id, amount, status, deleted_at) — status 1 = recovered
TABLE refunds (id, admission_id, amount, created_at, deleted_at)

KEY JOINS:
  collections.admission_id = student_admissions.id
  student_admissions.center_id = centers.id
  student_admissions.course_id = courses.id
  courses.course_type = course_types.id

MONEY: divide amount by 100000 for lakhs (alias *_lakhs). Per-student averages often /1000 as *_K.
"""

CRM_SCHEMA = """
DATABASE: CRM (crm_smartrain) — leads, campaigns

TABLE enquiries (id, branch_id, status, campaign_id, created_at, ...)
TABLE inquiry_status (id, name) — e.g. Enrolled, Registered, Cancelled
TABLE branch (id, name)
TABLE campaigns (id, name, budget, spent, ...)

KEY JOINS:
  enquiries.status = inquiry_status.id
  enquiries.branch_id = branch.id
  enquiries.campaign_id = campaigns.id
"""

COMMON_RULES = """
CONVENTIONS:
- Read-only SELECT. Always LIMIT <= 100.
- Filter deleted_at IS NULL when the column exists.
- Date filter: DATE_FORMAT(column,'%Y-%m') IN ('YYYY-MM', ...) or created_at >= first day of range.
- Branch filter LMS: student_admissions.center_id IN (...) or collections.center_id IN (...)
- Branch filter CRM: enquiries.branch_id IN (...)
- centres in LMS = table `centers`; branches in CRM = table `branch` (different names).
"""


def build_schema_prompt(
    branch_ids: list[int] | None,
    crm_branch_ids: list[int] | None,
    months: list[str] | None,
    period_label: str,
) -> str:
    parts = [LMS_SCHEMA.strip(), CRM_SCHEMA.strip(), COMMON_RULES.strip()]
    if branch_ids:
        parts.append(f"UI LMS center_id filter (apply when question is branch-scoped): {branch_ids}")
    if crm_branch_ids:
        parts.append(f"UI CRM branch_id filter (apply when question is branch-scoped): {crm_branch_ids}")
    if months:
        quoted = ", ".join(f"'{m}'" for m in months)
        parts.append(f"UI month filter — DATE_FORMAT(date_column,'%Y-%m') IN ({quoted})")
    else:
        parts.append(f"Default time scope when question has no explicit range: {period_label}")
    return "\n\n".join(parts)
