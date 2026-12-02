"""
Verified LMS/CRM SQL fallback — used when dashboard loaders return no rows.
No LLM-generated SQL; registry builders, build_filtered_sql, detail_query, registry library.
"""
from __future__ import annotations

from typing import Any

from features.analytics.core.db_fallback import run_verified_db_fallback as _registry_fallback


def run_verified_fallback(
    intent: str,
    raw_question: str,
    normalized: str,
    dashboard: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    eff_filters: Any,
    *,
    prefer_detail: bool = False,
) -> tuple[str, str, list[dict], str] | None:
    """
    Returns (db, sql, rows, source_tag) when verified SQL produces rows, else None.
    """
    from features.analytics.api.chat import _validate_sql
    from features.analytics.core.coherence import question_wants_detail_records
    from features.analytics.core.detail_query import fetch_detail_rows
    from features.analytics.core.metrics import build_filtered_sql
    from main import _match_query_library, _run_query

    if prefer_detail or question_wants_detail_records(raw_question):
        detail = fetch_detail_rows(raw_question, branch_ids, months)
        if detail:
            db, rows = detail
            if rows:
                return db, f"detail:{db}", rows, "verified_detail_lms_crm"

    reg = _registry_fallback(
        intent,
        branch_ids=branch_ids,
        months=months,
        raw_question=raw_question,
    )
    if reg:
        return reg

    built = build_filtered_sql(intent, branch_ids, months)
    if built:
        db, sql = built
        _validate_sql(sql, db)
        rows = _run_query(sql, db)
        if rows:
            return db, sql, rows, "verified_registry_filtered"

    match = _match_query_library(raw_question, dashboard)
    if match:
        db, sql = match
        _validate_sql(sql, db)
        rows = _run_query(sql, db)
        if rows:
            return db, sql, rows, "verified_registry_sql"

    return None
