"""
Verified LMS/CRM SQL fallback registry — used when dashboard loaders return no rows.

No LLM-generated SQL. Builders use existing analytics_db helpers and filter-aware SQL only.
"""
from __future__ import annotations

from typing import Any, Callable

import features.analytics.core.db as analytics_db

BuilderFn = Callable[..., tuple[str, str, list[dict]] | None]


def _collection_centre_wise_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
    **_: Any,
) -> tuple[str, str, list[dict]] | None:
    rows = analytics_db.fetch_collection_centre_wise_rows(branch_ids, months)
    if not rows:
        return None
    return "lms", "verified:collection_centre_wise_sql", rows


def _branch_collection_compare_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
    *,
    centers: list[dict] | None = None,
    **_: Any,
) -> tuple[str, str, list[dict]] | None:
    if not centers or len(centers) < 2:
        return None
    rows = analytics_db.get_branch_collection_compare_rows(centers, months)
    if not rows:
        return None
    return "lms", "verified:branch_collection_compare_sql", rows


def _collection_this_month_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
    **_: Any,
) -> tuple[str, str, list[dict]] | None:
    row = analytics_db.get_this_month_collection_row(branch_ids)
    if not row or row.get("collection_lakhs") is None:
        return None
    return "lms", "verified:collection_this_month_sql", [row]


def _total_enquiries_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
    **_: Any,
) -> tuple[str, str, list[dict]] | None:
    rows = analytics_db.fetch_total_enquiries_rows(branch_ids, months)
    if not rows:
        return None
    return "crm", "verified:total_enquiries_sql", rows


def _marketing_enrolled_rows(
    branch_ids: list[int] | None,
    months: list[str] | None,
    **_: Any,
) -> tuple[str, str, list[dict]] | None:
    rows = analytics_db.fetch_marketing_enrolled_rows(branch_ids, months)
    if not rows:
        return None
    return "crm", "verified:marketing_enrolled_sql", rows


DB_FALLBACK_BUILDERS: dict[str, dict[str, Any]] = {
    "collection_centre_wise": {
        "database": "lms",
        "builder": _collection_centre_wise_rows,
    },
    "branch_wise_collection": {
        "database": "lms",
        "builder": _collection_centre_wise_rows,
    },
    "branch_collection": {
        "database": "lms",
        "builder": _collection_centre_wise_rows,
    },
    "branch_collection_compare": {
        "database": "lms",
        "builder": _branch_collection_compare_rows,
        "requires_explicit_branches": True,
    },
    "collection_this_month": {
        "database": "lms",
        "builder": _collection_this_month_rows,
    },
    "total_enquiries": {
        "database": "crm",
        "builder": _total_enquiries_rows,
    },
    "marketing_enrolled_kpi": {
        "database": "crm",
        "builder": _marketing_enrolled_rows,
    },
}


def run_verified_db_fallback(
    intent: str,
    *,
    branch_ids: list[int] | None,
    months: list[str] | None,
    raw_question: str = "",
    centers: list[dict] | None = None,
) -> tuple[str, str, list[dict], str] | None:
    """
    Run registry fallback for intent. Returns (db, sql, rows, source_tag) or None.
    """
    config = DB_FALLBACK_BUILDERS.get(intent)
    if not config:
        return None

    if config.get("requires_explicit_branches"):
        named = centers or analytics_db.find_centers_in_question(raw_question)
        if len(named) < 2:
            if branch_ids and len(branch_ids) >= 2:
                named = analytics_db.centers_from_branch_ids(branch_ids)
            else:
                return None
        centers = named

    builder: BuilderFn = config["builder"]
    try:
        built = builder(branch_ids, months, centers=centers, raw_question=raw_question)
    except Exception:
        return None

    if not built:
        return None

    db, sql, rows = built
    if not rows:
        return None
    return db, sql, rows, "verified_db_fallback"
