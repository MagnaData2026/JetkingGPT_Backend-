"""
LLM text-to-SQL fallback for analytics questions outside verified dashboard intents.
Read-only LMS / CRM queries with validation and one retry on execution error.
"""
from __future__ import annotations

import logging
import re

from features.analytics.fallback.schema import build_schema_prompt

_SQL_GEN_SYSTEM = """\
You are a MySQL analyst for Jetking (IT training institute).
The user question may require data from LMS and/or CRM. Pick exactly ONE database per query.

Return JSON only:
{{"db": "lms" or "crm", "sql": "SELECT ..."}}

Rules:
- db=lms: student_admissions, collections, courses, centers, batches, writeoffs, refunds
- db=crm: enquiries, inquiry_status, branch, campaigns
- SELECT only. One statement. End with LIMIT <= 100.
- NEVER use SELECT * — always name every column with a descriptive snake_case alias.
- UNITS: collections.amount and student_admissions.pending_payment are stored in PAISE (1 lakh = 100000).
  Always convert money: ROUND(SUM(amount)/100000,2) AS total_lakhs  OR  ROUND(AVG(amount)/1000,2) AS avg_K
  Do NOT present raw paise values to the user.
- collections: exclude payment_type='refund_payment' unless question is about refunds
- student_admissions status '4' = dropout; active students status NOT IN ('4','8','11','20')
- Always filter deleted_at IS NULL on every table that has it.
- CRM lead status via inquiry_status.name (Enrolled, Registered, Cancelled, ...)
- Apply UI branch/month filters from schema context when relevant.
- When the question asks to LIST ALL, SHOW ALL, or enumerate individual records, return one row per record (names, dates, IDs) — NOT a single COUNT() summary.
- Date filter pattern: DATE_FORMAT(date_column,'%Y-%m') IN ('YYYY-MM', ...)
- Do not invent tables or columns not described in the schema.
"""

_MAX_ROWS = 100


def _ensure_limit(sql: str) -> str:
    s = sql.strip().rstrip(";")
    if not re.search(r"\blimit\b", s, re.IGNORECASE):
        s = f"{s} LIMIT {_MAX_ROWS}"
    return s


def _parse_sql_json(raw: str) -> dict | None:
    from main import _parse_json_response

    try:
        return _parse_json_response(raw)
    except ValueError:
        m = re.search(r"\{[^{}]*\"db\"[^{}]*\"sql\"[^{}]*\}", raw, re.DOTALL)
        if m:
            try:
                return _parse_json_response(m.group(0))
            except ValueError:
                return None
    return None


def generate_explore_sql(
    bedrock,
    question: str,
    dashboard: str,
    branch_ids: list[int] | None,
    crm_branch_ids: list[int] | None,
    months: list[str] | None,
    period_label: str,
) -> tuple[str, str] | None:
    """Return (db, sql) or None if generation failed."""
    from main import _extract_text

    schema = build_schema_prompt(branch_ids, crm_branch_ids, months, period_label)
    system = _SQL_GEN_SYSTEM
    user = (
        f"Active dashboard tab: {dashboard}\n"
        f"Period context: {period_label}\n\n"
        f"SCHEMA:\n{schema}\n\n"
        f"Question: {question}\n\n"
        "Return JSON with db and sql."
    )
    try:
        result = bedrock.converse(
            [{"role": "user", "content": [{"text": user}]}],
            system=system,
        )
        parsed = _parse_sql_json(_extract_text(result))
        if not parsed:
            return None
        db = (parsed.get("db") or "").strip().lower()
        sql = (parsed.get("sql") or "").strip()
        if db not in ("lms", "crm") or not sql:
            return None
        return db, _ensure_limit(sql)
    except Exception as exc:
        logging.warning("SQL generation failed: %s", exc)
        return None


def run_explore_query(
    bedrock,
    question: str,
    dashboard: str,
    branch_ids: list[int] | None,
    crm_branch_ids: list[int] | None,
    months: list[str] | None,
    period_label: str,
    validate_sql,
    run_query,
) -> tuple[str, str, list[dict]] | None:
    """
    Generate SQL, execute (with one retry on error). Returns (db, sql, rows) or None.
    """
    from main import _extract_text

    gen = generate_explore_sql(
        bedrock, question, dashboard, branch_ids, crm_branch_ids, months, period_label,
    )
    if not gen:
        return None

    db, sql = gen
    last_err: str | None = None

    for attempt in range(2):
        try:
            validate_sql(sql, db)
            rows = run_query(sql, db)
            return db, sql, rows
        except Exception as exc:
            last_err = str(exc)
            logging.warning("Explore SQL attempt %s failed: %s | %s", attempt + 1, exc, sql[:200])
            if attempt == 0:
                schema = build_schema_prompt(branch_ids, crm_branch_ids, months, period_label)
                fix_user = (
                    f"The following SQL failed on {db}:\n{sql}\n\n"
                    f"Error: {last_err}\n\n"
                    f"Original question: {question}\n\n"
                    f"SCHEMA:\n{schema}\n\n"
                    "Return corrected JSON with db and sql only."
                )
                try:
                    result = bedrock.converse(
                        [{"role": "user", "content": [{"text": fix_user}]}],
                        system=_SQL_GEN_SYSTEM,
                    )
                    parsed = _parse_sql_json(_extract_text(result))
                    if parsed and parsed.get("sql"):
                        db = (parsed.get("db") or db).strip().lower()
                        sql = _ensure_limit((parsed.get("sql") or "").strip())
                    else:
                        break
                except Exception:
                    break
            else:
                break

    logging.warning("Explore query gave up: %s", last_err)
    return None
