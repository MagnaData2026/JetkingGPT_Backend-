"""
LMS / CRM SQL builders — route metrics to the correct database and loader.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import features.analytics.core.db as analytics_db

_CRM_INTENTS = frozenset({
    "marketing_campaigns", "marketing_branch_leads", "marketing_monthly_leads",
    "marketing_conversion_kpi", "marketing_enrolled_kpi", "marketing_cancelled_kpi",
    "marketing_registered_kpi", "marketing_conversion", "marketing_conversion_this_month",
    "total_enquiries", "enquiry_status", "branch_enquiry", "monthly_enquiry",
    "branch_wise_enquiry", "marketing_branch_leads",
})


@dataclass
class ExecutionResult:
    intent: str
    intent_source: str
    db: str
    sql: str
    rows: list[dict]
    sql_source: str
    used_db_explore: bool
    semantic_note: str | None = None
    dashboard_source: str | None = None
    dashboard_rows_count: int = 0
    fallback_attempted: bool = False
    fallback_used: bool = False
    db_fallback_rows_count: int = 0


def database_for_intent(intent: str, sql_source: str) -> str:
    """Map intent / loader source to lms or crm."""
    if intent in _CRM_INTENTS or "marketing" in (sql_source or ""):
        return "crm"
    from features.analytics.catalog.catalog import get_metric

    spec = get_metric(intent)
    if spec and spec.db == "crm":
        return "crm"
    return "lms"


def map_lms_to_crm_branches(branch_ids: list[int] | None) -> list[int] | None:
    """Semantic mapping: LMS center_id filters → CRM branch_id filters."""
    if not branch_ids:
        return None
    crm_ids = analytics_db.lms_center_ids_to_crm_branch_ids(branch_ids)
    return crm_ids if crm_ids else [-1]


def _run_fallback(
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
    from features.analytics.core.verified_fallback import run_verified_fallback

    return run_verified_fallback(
        intent, raw_question, normalized, dashboard,
        branch_ids, months, eff_filters, prefer_detail=prefer_detail,
    )


def _try_db_explore(
    bedrock: Any,
    raw_question: str,
    dashboard: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    period_label: str,
    *,
    intent_source: str = "db_explore",
) -> ExecutionResult | None:
    """LLM text-to-SQL against LMS/CRM when no dashboard metric or verified SQL matches."""
    from features.analytics.core.coherence import question_wants_detail_records

    if question_wants_detail_records(raw_question):
        return None
    if not bedrock or not hasattr(bedrock, "converse"):
        return None
    from features.analytics.api.chat import _attempt_db_explore

    explored = _attempt_db_explore(
        bedrock,
        raw_question,
        dashboard,
        list(branch_ids or []),
        months,
        period_label,
    )
    if not explored:
        return None
    db, sql, rows = explored
    return ExecutionResult(
        intent="db_explore",
        intent_source=intent_source,
        db=db,
        sql=sql,
        rows=rows,
        sql_source="db_explore",
        used_db_explore=True,
        semantic_note="db_explore",
        fallback_attempted=True,
        fallback_used=True,
        db_fallback_rows_count=len(rows),
    )


def execute_metric(
    intent: str,
    normalized: str,
    raw_question: str,
    dashboard: str,
    eff_filters: Any,
    bedrock: Any,
    branch_ids: list[int] | None,
    months: list[str] | None,
    period_label: str,
    intent_source: str = "rules",
) -> ExecutionResult:
    from features.analytics.core.coherence import question_wants_detail_records
    from features.analytics.core.detail_query import fetch_detail_rows

    if question_wants_detail_records(raw_question):
        detail = fetch_detail_rows(raw_question, branch_ids, months)
        if detail is not None:
            db, rows = detail
            return ExecutionResult(
                intent=intent,
                intent_source=intent_source,
                db=db,
                sql=f"detail:{db}",
                rows=rows,
                sql_source="verified_detail_lms_crm",
                used_db_explore=False,
                semantic_note="detail_first",
                fallback_used=True,
                fallback_attempted=True,
                db_fallback_rows_count=len(rows),
            )

    from features.analytics.api.chat import (
        _intent_unresolved,
        _validate_sql,
    )
    from features.analytics.core.metrics import resolve_intent
    from main import _run_query

    db_or_none, sql_or_rows, source = resolve_intent(
        intent, normalized, raw_question, dashboard, eff_filters,
        branch_ids_override=branch_ids,
    )

    db = "lms"
    sql = ""
    rows: list[dict] = []
    sql_source = source or "none"
    dashboard_source = source if str(source).startswith("dashboard") else None
    dashboard_rows_count = 0
    fallback_attempted = False
    fallback_used = False

    # Unhandled resolver (no source / unknown shape) — try verified fallback
    if _intent_unresolved(intent, sql_or_rows, db_or_none, source) and intent != "unknown":
        fallback_attempted = True
        fb = _run_fallback(
            intent, raw_question, normalized, dashboard, branch_ids, months, eff_filters,
        )
        if fb:
            return _result_from_fallback(
                intent, intent_source, fb, "verified_db_fallback_unhandled",
                fallback_attempted=True, fallback_used=True,
                dashboard_source=dashboard_source,
            )
        explored = _try_db_explore(
            bedrock, raw_question, dashboard, branch_ids, months, period_label,
            intent_source=f"{intent_source}_db_explore",
        )
        if explored:
            return explored
        return ExecutionResult(
            intent=intent,
            intent_source=intent_source,
            db="lms",
            sql="",
            rows=[],
            sql_source=source or "none",
            used_db_explore=False,
            semantic_note=f"unhandled_intent:{intent}",
            dashboard_source=dashboard_source,
            fallback_attempted=fallback_attempted,
        )

    if isinstance(sql_or_rows, str):
        db, sql = db_or_none or "lms", sql_or_rows
        _validate_sql(sql, db)
        rows = _run_query(sql, db)
        sql_source = source
        if not rows:
            fallback_attempted = True
            fb = _run_fallback(
                intent, raw_question, normalized, dashboard, branch_ids, months, eff_filters,
            )
            if fb:
                return _result_from_fallback(
                    intent, intent_source, fb, "verified_db_fallback_empty_sql",
                    fallback_attempted=True, fallback_used=True,
                    dashboard_source=dashboard_source,
                )
        return ExecutionResult(
            intent=intent,
            intent_source=intent_source,
            db=db,
            sql=sql,
            rows=rows,
            sql_source=sql_source,
            used_db_explore=False,
            semantic_note="registry_sql" if rows else "no_data",
            dashboard_source=dashboard_source,
            fallback_attempted=fallback_attempted,
            fallback_used=fallback_used,
            db_fallback_rows_count=len(rows) if fallback_used else 0,
        )

    if sql_or_rows is not None:
        rows = sql_or_rows if isinstance(sql_or_rows, list) else []
        sql = f"dashboard:{source}"
        db = database_for_intent(intent, source)
        sql_source = source
        dashboard_rows_count = len(rows)

        if rows:
            return ExecutionResult(
                intent=intent,
                intent_source=intent_source,
                db=db,
                sql=sql,
                rows=rows,
                sql_source=sql_source,
                used_db_explore=False,
                semantic_note="dashboard_loader",
                dashboard_source=dashboard_source,
                dashboard_rows_count=dashboard_rows_count,
            )

        # Dashboard returned empty — verified DB fallback (no LLM)
        fallback_attempted = True
        fb = _run_fallback(
            intent, raw_question, normalized, dashboard, branch_ids, months, eff_filters,
        )
        if fb:
            return _result_from_fallback(
                intent, intent_source, fb, "verified_db_fallback_empty",
                fallback_attempted=True,
                fallback_used=True,
                dashboard_source=dashboard_source,
                dashboard_rows_count=0,
            )

        return ExecutionResult(
            intent=intent,
            intent_source=intent_source,
            db=db,
            sql=sql,
            rows=[],
            sql_source=sql_source,
            used_db_explore=False,
            semantic_note="no_data",
            dashboard_source=dashboard_source,
            dashboard_rows_count=0,
            fallback_attempted=True,
            fallback_used=False,
        )

    if intent == "unknown":
        fallback_attempted = True
        fb = _run_fallback(
            intent, raw_question, normalized, dashboard, branch_ids, months, eff_filters,
        )
        if fb:
            return _result_from_fallback(
                intent, intent_source, fb, "verified_db_fallback_unknown",
                fallback_attempted=True, fallback_used=True,
            )
        explored = _try_db_explore(
            bedrock, raw_question, dashboard, branch_ids, months, period_label,
            intent_source=f"{intent_source}_db_explore",
        )
        if explored:
            return explored
        return ExecutionResult(
            intent="unknown",
            intent_source=intent_source,
            db="lms",
            sql="",
            rows=[],
            sql_source="none",
            used_db_explore=False,
            semantic_note="no_resolver",
            fallback_attempted=fallback_attempted,
        )

    fallback_attempted = True
    fb = _run_fallback(
        intent, raw_question, normalized, dashboard, branch_ids, months, eff_filters,
    )
    if fb:
        return _result_from_fallback(
            intent, intent_source, fb, "verified_db_fallback",
            fallback_attempted=True, fallback_used=True,
            dashboard_source=dashboard_source,
        )

    return ExecutionResult(
        intent=intent,
        intent_source=intent_source,
        db=db,
        sql=sql,
        rows=[],
        sql_source=sql_source,
        used_db_explore=False,
        semantic_note="no_data",
        dashboard_source=dashboard_source,
        fallback_attempted=fallback_attempted,
    )


def _result_from_fallback(
    intent: str,
    intent_source: str,
    fb: tuple[str, str, list[dict], str],
    note: str,
    *,
    fallback_attempted: bool = True,
    fallback_used: bool = True,
    dashboard_source: str | None = None,
    dashboard_rows_count: int = 0,
) -> ExecutionResult:
    db, sql, rows, sql_source = fb
    return ExecutionResult(
        intent=intent,
        intent_source=intent_source,
        db=db,
        sql=sql,
        rows=rows,
        sql_source=sql_source,
        used_db_explore=False,
        semantic_note=note,
        dashboard_source=dashboard_source,
        dashboard_rows_count=dashboard_rows_count,
        fallback_attempted=fallback_attempted,
        fallback_used=fallback_used,
        db_fallback_rows_count=len(rows),
    )
