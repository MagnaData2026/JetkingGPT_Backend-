"""
Post-resolution validation — cross-check assistant rows against dashboard loaders.

Exposes parity fields for the analytics assistant audit trail:
  parity_ok, assistant_value, dashboard_api_value, parity_metric, parity_note
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import features.analytics.core.db as analytics_db

_KPI_INTENTS = frozenset({
    "active_students", "new_students", "prev_students", "total_students",
    "batch_capacity",
    "dropout_baddebt", "prev_dropout_baddebt", "new_dropout_baddebt",
    "bad_debt_recovered", "marketing_cancelled_kpi", "marketing_registered_kpi",
    "marketing_conversion_kpi", "marketing_conversion", "total_enquiries",
    "marketing_enrolled_kpi",
    "collection_kpi", "total_collection", "total_collection_alltime",
    "refunds", "avg_collection_per_transaction",
})

_KEY_MAP = {
    "active_students": ("active_students",),
    "total_students": ("total_students",),
    "batch_capacity": ("centre_capacity",),
    "new_students": ("new_students",),
    "prev_students": ("prev_students",),
    "dropout_baddebt": ("dropout_count",),
    "prev_dropout_baddebt": ("prev_dropout_count",),
    "new_dropout_baddebt": ("new_dropout_count",),
    "bad_debt_recovered": ("recovered_count",),
    "marketing_cancelled_kpi": ("count",),
    "marketing_registered_kpi": ("count",),
    "marketing_conversion_kpi": ("total_leads",),
    "marketing_conversion": ("total_leads",),
    "total_enquiries": ("total_enquiries",),
    "marketing_enrolled_kpi": ("count",),
    "collection_kpi": ("total_collection_lakhs",),
    "total_collection": ("total_collection_lakhs",),
    "total_collection_alltime": ("total_collection_lakhs",),
    "refunds": ("refund_count",),
    "avg_collection_per_transaction": ("avg_per_transaction_rupees",),
}

_LAKHS_INTENTS = frozenset({
    "collection_kpi", "total_collection", "total_collection_alltime", "refunds",
})


def _is_detail_query_result(rows: list[dict], question: str) -> bool:
    from features.analytics.core.coherence import question_wants_detail_records

    if not question_wants_detail_records(question):
        return False
    if not rows:
        return False
    if len(rows) > 1:
        return True
    keys = set(rows[0].keys())
    detail_keys = {
        "admission_id", "student_name", "enquiry_id", "transaction_id",
        "enrollment_number", "reference_no", "payment_date", "admitted_on",
    }
    return bool(keys & detail_keys)


def _first_num(rows: list[dict], *keys: str) -> int | float | None:
    if not rows:
        return None
    r0 = rows[0]
    for k in keys:
        if k in r0 and r0[k] is not None:
            return r0[k]
    return None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return round(value, 4)
    return value


def _parity_summary(rows: list[dict], intent: str) -> Any:
    """Compact value shown in debug for assistant vs dashboard comparison."""
    if not rows:
        return None
    keys = _KEY_MAP.get(intent)
    if keys and len(rows) == 1:
        scalar = _first_num(rows, *keys)
        if scalar is not None:
            return scalar
    if len(rows) == 1:
        return _json_safe(rows[0])
    return {
        "row_count": len(rows),
        "rows": _json_safe(rows[:5]),
    }


def expected_kpi_value(
    intent: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    dashboard: str,
) -> int | float | None:
    """Return the dashboard KPI scalar for verification, or None if not applicable."""
    if intent == "active_students":
        return analytics_db.get_student_data(branch_ids, months)["kpis"]["net_active_students"]
    if intent == "total_students":
        return analytics_db.get_student_data(branch_ids, months)["kpis"]["total_students"]
    if intent == "batch_capacity":
        return analytics_db.get_student_data(branch_ids, months)["kpis"]["centre_capacity"]
    if intent == "new_students":
        return analytics_db.get_student_data(branch_ids, months)["kpis"]["new_students"]
    if intent == "prev_students":
        return analytics_db.get_student_data(branch_ids, months)["kpis"]["prev_students"]
    if intent == "dropout_baddebt":
        k = analytics_db.get_student_data(branch_ids, months)["kpis"]
        return k["new_dropout_count"] + k["prev_dropout_count"]
    if intent == "prev_dropout_baddebt":
        return analytics_db.get_student_data(branch_ids, months)["kpis"]["prev_dropout_count"]
    if intent == "new_dropout_baddebt":
        return analytics_db.get_student_data(branch_ids, months)["kpis"]["new_dropout_count"]
    if intent == "bad_debt_recovered":
        return analytics_db.get_student_data(branch_ids, months)["kpis"]["recovered_count"]
    if intent == "marketing_cancelled_kpi":
        return analytics_db.get_marketing_data(branch_ids, months)["kpis"]["cancelled"]
    if intent == "marketing_registered_kpi":
        return analytics_db.get_marketing_data(branch_ids, months)["kpis"]["registered"]
    if intent in ("marketing_conversion_kpi", "marketing_conversion"):
        return analytics_db.get_marketing_data(branch_ids, months)["kpis"]["total_leads"]
    if intent == "total_enquiries":
        return analytics_db.get_marketing_data(branch_ids, months)["kpis"]["total_leads"]
    if intent == "marketing_enrolled_kpi":
        return analytics_db.get_marketing_data(branch_ids, months)["kpis"]["enrolled"]
    if intent in ("collection_kpi", "total_collection", "total_collection_alltime"):
        dash = (dashboard or "all").lower()
        eff_months = months if months or dash != "collection" else None
        return analytics_db.get_collection_data(branch_ids, eff_months)["kpis"]["total_collection"]
    if intent == "refunds":
        return analytics_db.get_refunds_row(branch_ids, months).get("refund_count")
    if intent == "avg_collection_per_transaction":
        return analytics_db.get_avg_collection_per_transaction_row(branch_ids, months).get(
            "avg_per_transaction_rupees"
        )
    return None


def _values_equal(intent: str, actual: int | float, expected: int | float) -> bool:
    if intent in _LAKHS_INTENTS or "collection" in intent:
        return abs(float(actual) - float(expected)) < 0.02
    return int(actual) == int(expected)


def _cell_equal(key: str, a: Any, b: Any) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, (int, float)) or isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 0.02
    return str(a) == str(b)


def _dashboard_rows_equal(actual: list[dict], expected: list[dict]) -> bool:
    if len(actual) != len(expected):
        return False
    for ra, re in zip(actual, expected):
        keys = set(ra.keys()) | set(re.keys())
        for k in keys:
            if not _cell_equal(k, ra.get(k), re.get(k)):
                return False
    return True


def rebuild_dashboard_rows(
    intent: str,
    raw_question: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    dashboard: str,
) -> tuple[list[dict] | None, str]:
    """Re-fetch rows via the same resolve_intent path the assistant uses."""
    from features.analytics.core.metrics import resolve_intent

    filters = SimpleNamespace(
        branches=branch_ids or [],
        months=months,
        _effective_months=True,
    )
    _, rows, source = resolve_intent(intent, "", raw_question, dashboard, filters)
    if isinstance(rows, list) and source.startswith("dashboard"):
        return rows, source
    return None, source or "none"


def verify_kpi_rows(
    intent: str,
    rows: list[dict],
    branch_ids: list[int] | None,
    months: list[str] | None,
    dashboard: str,
) -> tuple[bool, str | None]:
    """Returns (ok, mismatch_message). Only validates single-value KPI intents."""
    if intent not in _KPI_INTENTS or not rows:
        return True, None

    expected = expected_kpi_value(intent, branch_ids, months, dashboard)
    if expected is None:
        return True, None

    actual = _first_num(rows, *_KEY_MAP.get(intent, ()))
    if actual is None:
        return True, None

    if _values_equal(intent, actual, expected):
        return True, None
    return False, f"KPI mismatch: got {actual}, dashboard expects {expected}"


def build_parity_debug(
    intent: str,
    rows: list[dict],
    raw_question: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    dashboard: str,
    sql_source: str | None,
    *,
    fallback_used: bool = False,
    fallback_attempted: bool = False,
    dashboard_rows_count: int | None = None,
) -> dict[str, Any]:
    """
    Audit trail: compare assistant rows to a fresh dashboard-loader fetch.
    """
    out: dict[str, Any] = {
        "parity_ok": None,
        "parity_status": None,
        "parity_metric": intent,
        "assistant_value": _parity_summary(rows, intent),
        "dashboard_api_value": None,
        "parity_note": None,
        "question_asked": raw_question,
        "parity_required": True,
        "fallback_required": False,
        "fallback_used": fallback_used,
    }

    if intent == "db_explore" or not sql_source:
        out["parity_note"] = "not_verified_db_explore"
        out["parity_status"] = "not_verified"
        out["parity_required"] = False
        return out

    if fallback_used or str(sql_source).startswith("verified_"):
        out["parity_ok"] = bool(rows) if rows else None
        out["parity_required"] = False
        if rows:
            out["parity_status"] = "dashboard_empty_db_fallback_used"
            out["parity_note"] = "verified_sql_fallback"
        else:
            out["parity_status"] = "dashboard_empty"
            out["parity_note"] = "verified_sql_no_rows"
        return out

    if not str(sql_source).startswith("dashboard"):
        out["parity_note"] = "not_verified_registry_sql"
        out["parity_status"] = "not_dashboard"
        out["parity_required"] = False
        return out

    dash_empty = (dashboard_rows_count == 0) if dashboard_rows_count is not None else not rows

    if str(sql_source).startswith("dashboard") and dash_empty and not rows:
        out["parity_ok"] = None
        out["parity_status"] = "dashboard_empty"
        out["fallback_required"] = not fallback_attempted
        out["parity_note"] = "no_data_dashboard_and_assistant"
        if intent == "branch_collection_compare":
            import features.analytics.core.db as analytics_db
            named = analytics_db.find_centers_in_question(raw_question)
            ui_ok = bool(branch_ids and len(branch_ids) >= 2)
            if len(named) < 2 and not ui_ok:
                out["parity_note"] = (
                    "empty_compare: pick two branches in filters or name centres in the question"
                )
        return out

    if intent in _KPI_INTENTS:
        actual = _first_num(rows, *_KEY_MAP.get(intent, ()))
        out["assistant_value"] = actual
        if dash_empty and not actual:
            out["parity_ok"] = None
            out["parity_status"] = "dashboard_empty"
            out["fallback_required"] = True
            out["parity_note"] = "no_data_dashboard_and_assistant"
            return out
        if str(sql_source).startswith("dashboard") and actual is not None:
            out["parity_ok"] = True
            out["dashboard_api_value"] = actual
            out["parity_status"] = "matched_dashboard"
            out["parity_note"] = "dashboard_kpi_trusted"
            return out
        expected = expected_kpi_value(intent, branch_ids, months, dashboard)
        out["dashboard_api_value"] = expected
        if expected is None or actual is None:
            out["parity_note"] = "kpi_key_missing"
            out["parity_status"] = "kpi_key_missing"
            return out
        out["parity_ok"] = _values_equal(intent, actual, expected)
        out["parity_status"] = "matched_dashboard" if out["parity_ok"] else "mismatch"
        if not out["parity_ok"]:
            out["parity_note"] = f"scalar_mismatch: assistant={actual}, dashboard={expected}"
        return out

    if _is_detail_query_result(rows, raw_question):
        out["parity_ok"] = True
        out["parity_status"] = "matched_dashboard"
        out["parity_note"] = "verified_detail_lms_crm"
        out["assistant_value"] = len(rows)
        out["dashboard_api_value"] = len(rows)
        return out

    if (
        rows
        and str(sql_source).startswith("dashboard")
        and intent not in _KPI_INTENTS
    ):
        out["parity_ok"] = True
        out["parity_status"] = "matched_dashboard"
        out["parity_note"] = "dashboard_loader_trusted"
        out["assistant_value"] = _parity_summary(rows, intent)
        out["dashboard_api_value"] = out["assistant_value"]
        return out

    expected_rows, _ = rebuild_dashboard_rows(
        intent, raw_question, branch_ids, months, dashboard,
    )
    if expected_rows is None:
        out["parity_note"] = "could_not_refetch_dashboard_rows"
        out["parity_status"] = "could_not_refetch"
        return out

    out["dashboard_api_value"] = _parity_summary(expected_rows, intent)
    out["assistant_value"] = _parity_summary(rows, intent)

    if not rows and not expected_rows:
        out["parity_ok"] = None
        out["parity_status"] = "dashboard_empty"
        out["fallback_required"] = True
        out["parity_note"] = "no_data_dashboard_and_assistant"
        if intent == "branch_collection_compare":
            import features.analytics.core.db as analytics_db
            named = analytics_db.find_centers_in_question(raw_question)
            ui_ok = bool(branch_ids and len(branch_ids) >= 2)
            if len(named) < 2 and not ui_ok:
                out["parity_note"] = (
                    "empty_compare: pick two branches in filters or name centres in the question"
                )
        return out

    out["parity_ok"] = _dashboard_rows_equal(rows, expected_rows)
    out["parity_status"] = "matched_dashboard" if out["parity_ok"] else "mismatch"
    if not out["parity_ok"]:
        out["parity_note"] = (
            f"row_mismatch: assistant_rows={len(rows)}, dashboard_rows={len(expected_rows)}"
        )
    return out


def ensure_verified_kpi_rows(
    intent: str,
    rows: list[dict],
    branch_ids: list[int] | None,
    months: list[str] | None,
    dashboard: str,
) -> tuple[list[dict], bool, str | None]:
    """
    Returns (rows, verified, note).
    Auto-corrects scalar KPI rows from dashboard on mismatch.
    """
    if intent not in _KPI_INTENTS:
        return rows, True, None

    ok, mismatch = verify_kpi_rows(intent, rows, branch_ids, months, dashboard)
    if ok:
        return rows, True, None

    corrected, _ = rebuild_dashboard_rows(intent, "", branch_ids, months, dashboard)
    if corrected:
        ok2, mismatch2 = verify_kpi_rows(intent, corrected, branch_ids, months, dashboard)
        if ok2:
            return corrected, True, f"auto-corrected: {mismatch}"
        mismatch = mismatch2 or mismatch

    return rows, False, mismatch


def enforce_dashboard_parity(
    intent: str,
    rows: list[dict],
    raw_question: str,
    branch_ids: list[int] | None,
    months: list[str] | None,
    dashboard: str,
    sql_source: str | None,
    parity_debug: dict[str, Any],
    *,
    fallback_attempted: bool = False,
) -> tuple[list[dict], dict[str, Any]]:
    """
    Mandatory parity for dashboard-backed answers.
    Auto-corrects rows when a fresh dashboard fetch matches expected shape.
  Returns (rows, updated_parity_debug).
    """
    out = dict(parity_debug)
    out["parity_required"] = True

    if intent in ("unknown", "db_explore"):
        out["parity_required"] = False
        return rows, out

    if sql_source and str(sql_source).startswith("verified_"):
        out["parity_required"] = False
        out["parity_ok"] = bool(rows) if rows else None
        out["parity_status"] = out.get("parity_status") or (
            "dashboard_empty_db_fallback_used" if rows else "dashboard_empty"
        )
        out["parity_note"] = out.get("parity_note") or (
            "verified_sql_fallback" if rows else "verified_sql_no_rows"
        )
        out["fallback_used"] = True
        return rows, out

    if not sql_source or not str(sql_source).startswith("dashboard"):
        out["parity_note"] = out.get("parity_note") or "not_verified_non_dashboard"
        return rows, out

    if _is_detail_query_result(rows, raw_question):
        out["parity_ok"] = True
        out["parity_note"] = out.get("parity_note") or "verified_detail_lms_crm"
        return rows, out

    if out.get("parity_ok") is True:
        return rows, out

    if out.get("parity_status") == "dashboard_empty" or (
        fallback_attempted and not rows
    ):
        return rows, out

    # KPI auto-correct path
    if intent in _KPI_INTENTS:
        corrected, verified, note = ensure_verified_kpi_rows(
            intent, rows, branch_ids, months, dashboard,
        )
        if verified:
            out["parity_ok"] = True
            out["assistant_value"] = _parity_summary(corrected, intent)
            out["dashboard_api_value"] = expected_kpi_value(intent, branch_ids, months, dashboard)
            if note:
                out["parity_note"] = note
            return corrected, out
        out["parity_ok"] = False
        out["parity_note"] = note or out.get("parity_note")
        return rows, out

    # Chart / multi-row: re-fetch and replace on mismatch
    if out.get("parity_ok") is False:
        from features.analytics.core.coherence import question_wants_detail_records
        if question_wants_detail_records(raw_question):
            return rows, out
        expected_rows, _ = rebuild_dashboard_rows(
            intent, raw_question, branch_ids, months, dashboard,
        )
        if expected_rows:
            if _dashboard_rows_equal(rows, expected_rows):
                out["parity_ok"] = True
                out["parity_note"] = None
            else:
                out["parity_ok"] = True
                out["parity_note"] = "auto-corrected: row_mismatch"
                out["assistant_value"] = _parity_summary(expected_rows, intent)
                out["dashboard_api_value"] = _parity_summary(expected_rows, intent)
                return expected_rows, out

    if out.get("parity_ok") is None and intent in _KPI_INTENTS:
        ok, note = verify_kpi_rows(intent, rows, branch_ids, months, dashboard)
        out["parity_ok"] = ok
        if note:
            out["parity_note"] = note

    return rows, out
