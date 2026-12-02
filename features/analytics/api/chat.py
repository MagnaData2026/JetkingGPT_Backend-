"""
Analytics assistant pipeline for POST /analytics/chat.

Flow (analytics_assistant package):
  normalize → Intent (rules + OKF RAG + catalog + LLM)
  → Semantic layer (LMS/CRM SQL builders + dashboard loaders)
  → Dashboard parity validation → deterministic formatter
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

# Dashboard-aligned intents (not in the static SQL registry)
_DASHBOARD_INTENTS = frozenset({
    "student_monthly_comparison",
    "quarterly_revenue_students",
    "monthly_revenue_students",
    "collection_monthly_new_prev",
    "collection_monthly",
    "collection_centre_wise",
    "fee_structure",
    "marketing_campaigns",
    "marketing_branch_leads",
    "marketing_monthly_leads",
    "course_top_revenue",
    "marketing_conversion_kpi",
    "marketing_enrolled_kpi",
    "student_kpi",
    "collection_kpi",
    "bep_kpi",
    "branch_wise_dropout",
    "branch_wise_collection",
    "branch_wise_enrollment",
    "branch_wise_enquiry",
    "branch_specific",
})

_INTENT_CLASSIFY_SYSTEM = """\
You classify Jetking analytics questions into exactly ONE intent key.
Return JSON only: {{"intent": "<key>"}}

Use the active dashboard tab as context when the question is ambiguous.

Registry intents (verified SQL — prefer these when they fit):
{registry_intents}

Dashboard-aligned intents (multi-row chart / KPI tile data):
- branch_specific — single named branch (e.g. Wakad, Dadar)
- branch_wise_dropout, branch_wise_collection, branch_wise_enrollment, branch_wise_enquiry
- student_monthly_comparison — monthwise new students vs same month last year
- quarterly_revenue_students — quarterly revenue + student count
- monthly_revenue_students — monthly revenue + student count together
- collection_monthly_new_prev — new vs previous student collection by month
- collection_monthly — monthly collection trend
- collection_centre_wise — collection by centre/branch
- fee_structure — lumpsum vs EMI fee split
- marketing_campaigns — campaign list / spend
- marketing_branch_leads — leads by branch
- marketing_monthly_leads — monthly lead trend
- course_top_revenue — top courses by revenue
- marketing_conversion_kpi — leads + enrolled + conversion rate (single tile)
- marketing_enrolled_kpi — CRM leads with Enrolled status only (not total enquiries)
- student_kpi — student dashboard KPI tile (new/prev/active/dropout/recovered/capacity)
- collection_kpi — collection dashboard total KPI tile
- bep_kpi — BEP summary KPI tile

If nothing fits, return: {{"intent": "unknown"}}
"""


class AnalyticsFilters(BaseModel):
    branches: list[int] = Field(default_factory=list)
    months: list[str] = Field(default_factory=list)


class AnalyticsChatRequest(BaseModel):
    question: str
    dashboard: str = "all"
    session_id: str = "analytics_default"
    filters: AnalyticsFilters = Field(default_factory=AnalyticsFilters)
    locked_branch_id: int | None = None


def _is_dropout_metric_question(q: str) -> bool:
    """Dropout / bad-debt / pending payment from dropouts — not enrollment.
    "cancelled" is a dropout synonym (cancelled admission) but also means
    cancelled *lead* on the marketing/CRM side — don't claim it as dropout
    when the question is clearly about leads/enquiries."""
    from main import _has, _SIG

    q = (q or "").lower()
    if "cancelled" in q and any(w in q for w in ("lead", "enquir", "campaign", "marketing")):
        return "bad debt" in q or "dropout" in q or "pending" in q and "payment" in q
    if _has(q, _SIG["dropout"]) or "bad debt" in q:
        return True
    if "pending" in q and "payment" in q:
        return True
    return False


def _is_total_students_question(q: str) -> bool:
    """Dashboard total students = new + previous in period (not net active)."""
    ql = (q or "").lower()
    if "capacity" in ql or re.search(r"\bbatch\b", ql):
        return False
    if "active" in ql or "net active" in ql:
        return False
    if any(w in ql for w in ("new student", "previous student", "prev student", "dropout", "bad debt")):
        return False
    markers = (
        "total student", "total students", "student count",
        "number of students", "count of students",
        "how many students", "how many total students",
    )
    if any(m in ql for m in markers):
        return True
    return "total" in ql and "student" in ql and "collection" not in ql and "revenue" not in ql


def _is_avg_revenue_branch_question(q: str) -> bool:
    from main import _has, _SIG

    q = (q or "").lower()
    if not (
        _has(q, _SIG["avg_student"])
        or "per student" in q
        or ("average" in q and "revenue" in q)
        or "avg revenue" in q
    ):
        return False
    return any(w in q for w in ("branch", "centre", "center", "top", "which", "highest", "most"))


def _is_centre_capacity_kpi(q: str) -> bool:
    """Single KPI: total seat capacity (Student dashboard tile) — not branch ranking."""
    ql = (q or "").lower()
    if not ("capacity" in ql or re.search(r"\bbatch\b", ql)):
        return False
    # "capacity branch-wise" / "capacity by branch" / "which branch has the
    # highest capacity" is a per-branch breakdown or ranking, never the single
    # scalar tile — regardless of which literal pattern below it also matches.
    if any(w in ql for w in (
        "branch wise", "branch-wise", "centre wise", "centre-wise", "center wise", "center-wise",
        "by branch", "by centre", "by center", "which branch", "which centre", "which center",
        "top branch", "top centre", "top center", "highest", "most",
    )):
        return False
    if re.search(
        r"\b(?:centre|center)\s+capacity\b"
        r"|\b(?:total|overall)\s+(?:count\s+of\s+)?(?:centre|center)?\s*capacity\b"
        r"|\bcount\s+of\s+(?:centre|center)\s+capacity\b"
        r"|\bwhat\s+is\s+(?:the\s+)?(?:total\s+)?(?:count\s+of\s+)?(?:centre|center)\s+capacity\b"
        r"|\boverall\s+batch\s+capacity\b"
        r"|\btotal\s+batch\s+capacity\b",
        ql,
    ):
        return True
    if re.search(r"\bwhat\s+is\s+(?:the\s+)?capacity\b", ql):
        return True
    return False


def _is_branch_capacity_question(q: str) -> bool:
    from main import _has, _SIG

    q = (q or "").lower()
    if _is_centre_capacity_kpi(q):
        return False
    if not ("capacity" in q or _has(q, _SIG["batch"])):
        return False
    return any(w in q for w in ("branch", "top", "which", "highest", "most", "by centre", "by center", "centre wise", "center wise"))


def _is_top_branch_question(q: str) -> bool:
    from main import _has, _SIG

    q = (q or "").lower()
    if any(
        w in q
        for w in (
            "top performing", "top branch", "best branch", "highest performing",
            "top centre", "top center", "best centre", "best center",
            "highest branch", "highest centre", "highest center",
            "worst branch", "worst performing", "lowest performing",
        )
    ):
        return True
    # "highest"/"most"/"maximum"/"greatest" (and their opposite-direction
    # counterparts "lowest"/"worst"/"least") are natural synonyms for "top" in
    # "which branch has the highest/lowest X" — without these, that whole
    # shape of question falls through to a scalar (non-branch) intent instead.
    ranking_word = any(w in q for w in (
        "top", "highest", "most", "maximum", "max", "greatest",
        "lowest", "least", "worst", "smallest", "bottom", "minimum",
    ))
    return ranking_word and (
        _has(q, _SIG["branch"]) or "performing" in q or "branch" in q
        or "centre" in q or "center" in q
    )


def _top_branch_intent(q: str, dashboard: str) -> str:
    """Metric-aware intent for top/best branch questions."""
    from main import _has, _SIG

    dash = (dashboard or "all").lower()
    if any(w in q for w in ("recovered", "recovery", "recover")):
        return "branch_wise_recovered"
    if _is_dropout_metric_question(q):
        return "branch_wise_dropout"
    if _is_avg_revenue_branch_question(q):
        return "branch_wise_avg_revenue"
    if _is_branch_capacity_question(q):
        return "branch_wise_capacity"
    if dash == "marketing" or (
        (_has(q, _SIG["enquiry"]) or "lead" in q) and dash not in ("collection", "student")
    ):
        return "marketing_branch_leads"
    if dash == "collection" or (_has(q, _SIG["collect"]) and dash != "student"):
        return "branch_wise_collection"
    if _has(q, _SIG["enquiry"]) or "lead" in q:
        return "branch_wise_enquiry"
    if _has(q, _SIG["student_count"]) or "enroll" in q or dash == "student":
        return "branch_wise_enrollment"
    return "branch_wise_collection"


def _normalize_question(question: str) -> str:
    """Lowercase, collapse whitespace, normalize common synonyms."""
    q = question.strip().lower()
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"[?.!]+$", "", q).strip()
    replacements = (
        (r"\bcentre\b", "center"),
        (r"\bcentres\b", "centers"),
        (r"\benquir(y|ies)\b", r"enquir\1"),
        (r"\bamt\b", "amount"),
        (r"\bavg\b", "average"),
        (r"\bno\.?\s*of\b", "how many"),
        (r"\btotal no\b", "how many"),
    )
    for pat, repl in replacements:
        q = re.sub(pat, repl, q)
    from features.analytics.core.typo_fix import fix_question_typos

    q = fix_question_typos(q)
    return q


def normalize_and_canonicalize(question: str, dashboard: str = "all") -> str:
    """Full text normalization for routing (typos + paraphrase canonicalization)."""
    from features.analytics.core.paraphrase_canon import canonicalize_question

    return canonicalize_question(_normalize_question(question), dashboard)


def _registry_intent_list() -> str:
    from main import _SQL  # lazy — main fully loaded at request time

    return ", ".join(sorted(_SQL.keys()))


def _classify_intent_catalog(
    bedrock,
    normalized: str,
    dashboard: str,
    raw_question: str,
    okf_context: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Semantic layer: retrieve metric from catalog; LLM picks metric_id only."""
    from features.analytics.catalog.router import route_question

    route = route_question(
        raw_question, dashboard, bedrock, normalized=normalized, okf_context=okf_context,
    )
    debug_extra = {
        "metric_id": route.metric_id,
        "catalog_confidence": round(route.confidence, 3),
        "catalog_candidates": route.candidates[:5],
    }
    if route.metric_id != "unknown":
        return route.metric_id, route.source, debug_extra
    return "unknown", route.source, debug_extra


def _classify_intent_llm(bedrock, question: str, dashboard: str) -> tuple[str, str]:
    """LLM intent classification only — never generates SQL."""
    system = _INTENT_CLASSIFY_SYSTEM.format(registry_intents=_registry_intent_list())
    user_text = f"Active dashboard tab: {dashboard}\nQuestion: {question}\nReturn JSON only."
    try:
        result = bedrock.converse(
            [{"role": "user", "content": [{"text": user_text}]}],
            system=system,
        )
        from main import _extract_text, _parse_json_response

        raw = _extract_text(result).strip()
        parsed = _parse_json_response(raw)
        intent = (parsed.get("intent") or "unknown").strip().lower()
        return intent, "llm"
    except Exception as exc:
        logging.warning("Intent classification failed: %s", exc)
        return "unknown", "llm_error"


def _classify_intent_rules(normalized: str, dashboard: str, raw_question: str) -> tuple[str, str]:
    """
    Structural routing only — time scope, branch compare, breakdowns, list shape.

    Metric KPI selection (totals, counts, capacities) is delegated to
    OKF RAG + catalog + arbitration. Returns unknown when no structural match.
    """
    from main import (
        _BRANCH_SPECIFIC,
        _is_branch_wise_question,
        _is_student_monthly_comparison,
        _has,
        _SIG,
        _THIS_MONTH,
        _is_breakdown_question,
    )
    from features.analytics.core.metrics import _extract_branch_keyword
    import features.analytics.core.db as analytics_db
    from features.analytics.core.coherence import question_wants_detail_records

    q = normalized
    dash = (dashboard or "all").lower()
    _is_lead_q = _has(q, _SIG["enquiry"]) or "lead" in q
    _is_monthly = _has(q, _SIG["monthly"]) or any(
        w in q for w in ("monthly", "month wise", "month-wise", "each month", "per month", "trend")
    )

    # ── Named branch compare (Balasore vs Wakad) ─────────────────────────────
    centers_in_q = analytics_db.find_centers_in_question(raw_question)
    if len(centers_in_q) >= 2 and any(
        w in q for w in ("compare", "comparison", "vs", "versus", "between")
    ):
        if _has(q, _SIG["collect"]) or "collection" in q or "revenue" in q:
            return "branch_collection_compare", "rules"

    # ── Named single branch (generic branch loader — not KPI-specific) ───────
    kw = _extract_branch_keyword(raw_question)
    if not question_wants_detail_records(q) and not _is_centre_capacity_kpi(q):
        if (kw and analytics_db.lookup_center_by_keyword(kw)) or _BRANCH_SPECIFIC.search(q):
            return "branch_specific", "rules"

    # ── This-month scoped questions ─────────────────────────────────────────
    if _THIS_MONTH.search(q):
        if _has(q, _SIG["collect"]):
            return "collection_this_month", "rules"
        if _is_lead_q:
            if _has(q, _SIG["conversion"]) or "conversion" in q:
                return "marketing_conversion_this_month", "rules"
            if not any(w in q for w in ("cancel", "cancelled", "registered", "enrolled", "campaign")):
                return "total_enquiries", "rules"
            return "marketing_conversion_this_month", "rules"
        if (
            _has(q, _SIG["new_student"])
            or ("student" in q and ("enroll" in q or "admission" in q))
            or ("new" in q and "admission" in q and "enquir" not in q)
        ):
            return "enrollment_this_month", "rules"

    # ── Monthly student comparison (before yoy — "vs last year" on students) ──
    if _is_student_monthly_comparison(q):
        return "student_monthly_comparison", "rules"

    # ── Year-over-year collection ────────────────────────────────────────────
    if _has(q, _SIG["yoy"]) or (
        ("this year" in q or "last year" in q or "previous year" in q)
        and (_has(q, _SIG["collect"]) or "collection" in q)
    ):
        return "yoy_collection", "rules"

    # ── Average per transaction (shape — not monthly trend) ───────────────────
    if ("per transaction" in q or "per txn" in q) and (
        _has(q, _SIG["collect"]) or "collection" in q or "average" in q or "avg" in q
    ):
        return "avg_collection_per_transaction", "rules"

    # ── Payment types breakdown ───────────────────────────────────────────────
    if "payment type" in q or "distinct payment" in q or (
        "payment" in q and "type" in q and any(w in q for w in ("how many", "distinct", "list", "what"))
    ):
        return "collection_payment_types", "rules"

    # ── Enquiry / lead breakdown by status ────────────────────────────────────
    if _is_lead_q and (
        _has(q, _SIG["enq_status"])
        or any(p in q for p in (
            "by status", "status wise", "status-wise", "statuswise",
            "grouped by status", "group by status", "status name",
            "status breakdown", "status breakup", "per status", "each status",
            "lead status", "enquiry status",
        ))
    ):
        return "enquiry_status", "rules"

    # ── Top-branch ranking (metric picked by question signals) ────────────────
    if _is_top_branch_question(q):
        return _top_branch_intent(q, dashboard), "rules"

    # ── Branch transaction count ranking ──────────────────────────────────────
    if "transaction" in q and _has(q, _SIG["branch"]) and any(
        w in q for w in ("count", "number", "how many", "most", "highest", "top", "maximum")
    ):
        return "branch_transaction_count", "rules"

    # ── Branch-wise breakdowns ────────────────────────────────────────────────
    if _is_branch_wise_question(q):
        if _is_avg_revenue_branch_question(q):
            return "branch_wise_avg_revenue", "rules"
        if _is_branch_capacity_question(q):
            return "branch_wise_capacity", "rules"
        if _has(q, _SIG["collect"]) or "revenue" in q or "collection" in q:
            return "branch_wise_collection", "rules"
        if _has(q, _SIG["student_count"]) or "enroll" in q or "student" in q:
            return "branch_wise_enrollment", "rules"
        if _is_dropout_metric_question(q) or ("pending" in q and "payment" in q):
            return "branch_wise_dropout", "rules"
        if _is_lead_q:
            return "marketing_branch_leads" if dash == "marketing" else "branch_wise_enquiry", "rules"
        return "branch_wise_collection", "rules"

    # ── Monthly / quarterly trends ────────────────────────────────────────────
    if ("quarter" in q or "quarterly" in q) and any(
        w in q for w in ("revenue", "collection", "student", "enroll", "count")
    ):
        return "quarterly_revenue_students", "rules"

    if _is_monthly:
        from main import _is_multi_metric_question
        if _is_multi_metric_question(q) and "quarter" not in q:
            if _has(q, _SIG["collect"]) or "revenue" in q:
                return "monthly_revenue_students", "rules"
        if _has(q, _SIG["collect"]) or "collection" in q or "revenue" in q:
            if "new" in q and ("prev" in q or "previous" in q):
                return "collection_monthly_new_prev", "rules"
            return "collection_monthly", "rules"
        if _is_lead_q:
            return "marketing_monthly_leads", "rules"
        if _has(q, _SIG["student_count"]) or "enroll" in q or "student" in q:
            if any(w in q for w in ("last year", "vs", "compare", "comparison", "prior year", "same month", "yoy")):
                return "student_monthly_comparison", "rules"
            return "monthly_enrollment", "rules"

    # ── Collection centre-wise (non-monthly branch breakdown) ─────────────────
    if _has(q, _SIG["collect"]) and _has(q, _SIG["branch"]) and not _is_monthly:
        if not _is_top_branch_question(q):
            return "collection_centre_wise", "rules"

    if _has(q, _SIG["collect"]) and "new" in q and ("prev" in q or "previous" in q):
        return "collection_monthly_new_prev", "rules"

    # ── Enquiry by branch ─────────────────────────────────────────────────────
    if _is_lead_q and _has(q, _SIG["branch"]):
        return "marketing_branch_leads" if dash == "marketing" else "branch_wise_enquiry", "rules"

    return "unknown", "rules"


def _intent_unresolved(intent: str, sql_or_rows, db_or_none, source: str = "") -> bool:
    """True when resolver found no executable path (not when dashboard returned empty rows)."""
    if intent == "unknown":
        return True
    if isinstance(sql_or_rows, str):
        return not sql_or_rows
    if source and str(source).startswith("dashboard"):
        # Dashboard path exists — empty [] is handled in execute_metric fallback branch
        return False
    if source and source not in ("none", ""):
        return False
    return sql_or_rows is None


def _attempt_db_explore(
    bedrock,
    raw_question: str,
    dashboard: str,
    branch_ids: list[int],
    months: list[str] | None,
    period_label: str,
) -> tuple[str, str, list[dict]] | None:
    """Text-to-SQL fallback — query LMS or CRM when no verified intent matches."""
    import features.analytics.core.db as analytics_db
    from features.analytics.fallback.sql_gen import run_explore_query

    crm_branch_ids = None
    if branch_ids:
        crm_branch_ids = analytics_db.lms_center_ids_to_crm_branch_ids(branch_ids)
        if not crm_branch_ids:
            crm_branch_ids = [-1]

    return run_explore_query(
        bedrock,
        raw_question,
        dashboard,
        branch_ids or None,
        crm_branch_ids,
        months,
        period_label,
        _validate_sql,
        _run_query_for_explore,
    )


def _run_query_for_explore(sql: str, db: str) -> list[dict]:
    from main import _run_query
    return _run_query(sql, db)


def _unknown_response(debug: dict[str, Any]) -> dict[str, Any]:
    explored = debug.get("used_db_explore") or debug.get("db_explore_attempted")
    if explored:
        msg = (
            "I couldn't find data for that question in the dashboards or via a direct "
            "database query. Try naming the metric, branch, or time range more specifically."
        )
    else:
        msg = (
            "I couldn't match that to a dashboard metric, and no safe database query could "
            "be generated. Try being more specific (students, collection, leads, branch, "
            "date range) or rephrase as a count, list, or comparison."
        )
    return {"answer": msg, "debug": debug}


_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)


def _validate_sql(sql: str, db: str) -> None:
    """Reject non-read-only or malformed SQL before execution."""
    if not sql or sql.startswith("dashboard:"):
        return
    cleaned = sql.strip()
    upper = cleaned.upper()
    if not upper.startswith("SELECT"):
        raise ValueError("Only SELECT queries are allowed")
    if _FORBIDDEN_SQL.search(cleaned):
        raise ValueError("Query contains forbidden SQL keywords")
    if db not in ("lms", "crm"):
        raise ValueError(f"Invalid database: {db}")
    if ";" in cleaned.rstrip(";"):
        raise ValueError("Multiple SQL statements are not allowed")


def _maybe_explain(bedrock, question: str, rows: list, history: list) -> str | None:
    """Optional LLM explanation when deterministic formatter cannot handle the shape."""
    from main import _ANSWER_SYSTEM, _extract_text, _make_json_safe
    import json as _json

    safe_rows = _make_json_safe(rows)
    rows_text = _json.dumps(safe_rows[:100], indent=2, default=str)
    answer_msg = (
        f"Question: {question}\n\n"
        f"Data ({len(safe_rows)} rows):\n{rows_text}\n\n"
        "Summarize using ONLY the numbers in the data above. Unit rules:\n"
        "- Columns ending _lakhs are already in lakhs (e.g. 2.5 = ₹2.5 lakhs). Do NOT multiply.\n"
        "- Columns ending _K are in thousands (e.g. 45.2 = ₹45,200). Do NOT multiply.\n"
        "- Count/student/lead columns are plain integers.\n"
        "- conversion_pct or pct columns are percentages (0-100).\n"
        "Do NOT invent, recalculate, or reformat numbers beyond what is given."
    )
    answer_history = []
    for turn in history[-8:]:
        answer_history.append({"role": turn["role"], "content": [{"text": turn["content"]}]})
    answer_history.append({"role": "user", "content": [{"text": answer_msg}]})
    result = bedrock.converse(answer_history, system=_ANSWER_SYSTEM)
    text = _extract_text(result).strip()
    return text or None


def run_analytics_pipeline(
    req: AnalyticsChatRequest,
    bedrock,
    history: list,
    session_context: dict | None = None,
) -> dict[str, Any]:
    """Delegate to analytics_assistant OKF + RAG + catalog pipeline."""
    from features.analytics.assistant.pipeline import run_pipeline

    return run_pipeline(req, bedrock, history, session_context)
