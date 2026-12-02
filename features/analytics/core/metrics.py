"""
Dashboard-aligned metric resolution.
Uses the same analytics_db loaders and date/branch logic as the UI dashboards.
"""
from __future__ import annotations

import re
from typing import Any

import features.analytics.core.db as analytics_db
from features.analytics.core import branch_wise
from features.analytics.core.time import today_ist

# ── Branch-ranking helpers ─────────────────────────────────────────────────
# A branch-wise metric can be asked either as a full breakdown ("dropout by
# centre") or a ranking ("which centre has the highest dropout count", "top
# five centres by pending payment"). The underlying data fetchers always
# return the full (sorted-by-default-field, capped-at-15) set — this applies
# the question's own ranking word and sort-field wording on top of that.

_TOP_N_RE = re.compile(r"\btop\s+(\d+)\b")
_TOP_N_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20,
}
_TOP_N_WORD_RE = re.compile(r"\btop\s+(" + "|".join(_TOP_N_WORDS) + r")\b")


_HIGH_WORDS = ("highest", "most", "maximum", "greatest", "best", "top")
_LOW_WORDS = ("lowest", "least", "worst", "smallest", "bottom", "minimum")


def _ranking_limit_from_question(q: str) -> int | None:
    """'top N' / 'top five' -> N; a singular 'which branch has the highest/
    most/lowest/worst X' -> 1; no ranking word -> None (keep the full
    breakdown, unchanged)."""
    m = _TOP_N_RE.search(q)
    if m:
        return int(m.group(1))
    m = _TOP_N_WORD_RE.search(q)
    if m:
        return _TOP_N_WORDS[m.group(1)]
    ranking_word = any(w in q for w in _HIGH_WORDS + _LOW_WORDS)
    if ranking_word and re.search(r"\bwhich\s+(branch|centre|center)\b", q):
        return 1
    return None


def _ranking_ascending(q: str) -> bool:
    """'lowest'/'worst'/'least'/'bottom'/'smallest' rank ascending; everything
    else (including plain 'top N' with no explicit direction word) ranks
    descending, matching the existing/expected default."""
    return any(w in q for w in _LOW_WORDS) and not any(w in q for w in _HIGH_WORDS)


def _rank_and_limit(rows: list[dict], q: str, sort_key: str) -> list[dict]:
    limit = _ranking_limit_from_question(q)
    if limit is None or not rows:
        return rows
    ranked = sorted(rows, key=lambda r: (r.get(sort_key) or 0), reverse=not _ranking_ascending(q))
    return ranked[:limit]


# ── Filter helpers (match dashboard API: empty months → None) ─────────────────

def parse_filters(filters) -> tuple[list[int] | None, list[str] | None]:
    branch_ids = [int(b) for b in (filters.branches or []) if b] or None
    if getattr(filters, "_effective_months", False):
        return branch_ids, filters.months
    months = [m.strip() for m in (filters.months or []) if m.strip()] or None
    return branch_ids, months


def default_months() -> list[str]:
    """Last 12 calendar months — same default as student/marketing/BEP dashboards."""
    today = today_ist()
    out, y, mo = [], today.year, today.month
    for _ in range(12):
        out.append(f"{y}-{mo:02d}")
        mo -= 1
        if mo == 0:
            mo, y = 12, y - 1
    return sorted(out)


def month_date_range(months: list[str] | None) -> tuple[str, str, list[str]]:
    if not months:
        months = default_months()
    sorted_m = sorted(months)
    date_from = sorted_m[0] + "-01"
    last = sorted_m[-1]
    yl, ml = int(last[:4]), int(last[5:7])
    ml += 1
    if ml > 12:
        ml, yl = 1, yl + 1
    date_to = f"{yl}-{ml:02d}-01"
    return date_from, date_to, sorted_m


def _branch_in_lms(branch_ids: list[int] | None, alias: str = "") -> str:
    if not branch_ids:
        return ""
    p = f"{alias}." if alias else ""
    ids = ",".join(str(int(b)) for b in branch_ids)
    col = f"{p}center_id" if alias else "center_id"
    return f"AND {col} IN ({ids})"


def _branch_in_crm(branch_ids: list[int] | None) -> str:
    if not branch_ids:
        return ""
    ids = ",".join(str(int(b)) for b in branch_ids)
    return f"AND e.branch_id IN ({ids})"


def _months_in(column: str, months: list[str]) -> str:
    quoted = ",".join(f"'{m}'" for m in months)
    return f"AND DATE_FORMAT({column},'%Y-%m') IN ({quoted})"


# ── Row normalizers ───────────────────────────────────────────────────────────

def _normalize_rows(rows: list[dict], mapping: dict) -> list[dict]:
    out = []
    for r in rows:
        row = dict(r)
        for src, dst in mapping.items():
            if src in row and dst not in row:
                row[dst] = row[src]
        out.append(row)
    return out


def _student_kpi_pick(normalized: str, kpis: dict) -> list[dict]:
    from main import _has, _SIG, _mentions_previous

    q = normalized
    if "recover" in q and ("bad debt" in q or "dropout" in q or _has(q, _SIG["writeoff"])):
        return [{"recovered_count": kpis["recovered_count"], "recovered_lakhs": kpis["recovered_lakhs"]}]
    if _mentions_previous(q) and ("dropout" in q or "bad debt" in q):
        return [{
            "prev_dropout_count": kpis["prev_dropout_count"],
            "prev_bad_debt_lakhs": kpis["prev_dropout_lakhs"],
        }]
    if ("new" in q or "newly" in q) and ("dropout" in q or "bad debt" in q):
        return [{
            "new_dropout_count": kpis["new_dropout_count"],
            "new_bad_debt_lakhs": kpis["new_dropout_lakhs"],
        }]
    if _has(q, _SIG["new_student"]) or ("new" in q and "student" in q and "bad" not in q and "dropout" not in q):
        return [{"new_students": kpis["new_students"]}]
    if _mentions_previous(q) and "student" in q and "dropout" not in q and "bad" not in q:
        return [{"prev_students": kpis["prev_students"]}]
    if "active" in q and "student" in q:
        return [{"active_students": kpis["net_active_students"]}]
    if "total" in q and "student" in q:
        return [{"total_students": kpis["total_students"]}]
    if "capacity" in q or "batch" in q:
        return [{"centre_capacity": kpis["centre_capacity"]}]
    return [{"new_students": kpis["new_students"]}]


# Intents always served from features.analytics.core.db (dashboard parity)
_DASHBOARD_KPI_INTENTS = frozenset({
    "active_students", "new_students", "prev_students", "total_students",
    "prev_dropout_baddebt", "new_dropout_baddebt", "bad_debt_recovered",
    "dropout_baddebt", "student_kpi", "batch_capacity",
})

_DASHBOARD_CHART_INTENTS = frozenset({
    "student_monthly_comparison", "quarterly_revenue_students",
    "monthly_revenue_students", "collection_monthly_new_prev",
    "collection_monthly", "collection_centre_wise", "fee_structure",
    # discount_fees uses build_filtered_sql, not a dashboard loader
    "marketing_campaigns", "marketing_branch_leads",
    "marketing_monthly_leads", "course_top_revenue", "course_revenue",
    "course_enrollment",     "marketing_conversion_kpi", "collection_kpi",
    "bep_kpi", "bep_summary", "marketing_conversion", "marketing_conversion_this_month",
    "marketing_enrolled_kpi", "marketing_cancelled_kpi", "marketing_registered_kpi",
    "total_enquiries", "enquiry_status", "branch_enquiry", "monthly_enquiry",
    "monthly_enrollment", "branch_enrollment", "branch_wise_enrollment",
    "branch_wise_dropout", "branch_wise_collection", "branch_wise_enquiry",
    "branch_dropout", "branch_collection", "monthly_collection",
    "branch_wise_avg_revenue", "branch_wise_capacity", "collection_payment_types",
    "branch_collection_compare", "branch_wise_recovered",
})

# Registry intents that map to collection KPI with dashboard tab rules
_COLLECTION_INTENTS = frozenset({"total_collection", "total_collection_alltime"})


def _collection_total_rows(branch_ids, months, dashboard: str) -> list[dict]:
    """Collection dashboard: all-time when no months; filtered when months/branches set."""
    dash = (dashboard or "all").lower()
    if dash == "collection" and not months:
        kpis = analytics_db.get_collection_data(branch_ids, None)["kpis"]
    else:
        kpis = analytics_db.get_collection_data(branch_ids, months)["kpis"]
    return [{"total_collection_lakhs": kpis["total_collection"]}]


_BRANCH_KEYWORD_STOP = frozenset({
    "top", "all", "each", "every", "any", "which", "best", "worst",
    "show", "what", "how", "give", "tell", "list", "find", "most", "highest",
    "list all", "show all", "show me", "give me", "tell me",
})


def _extract_branch_keyword(raw_question: str) -> str | None:
    """Extract branch name keyword from a branch-specific question."""
    import re as _re

    q = raw_question.lower()
    keyword = None

    # "in New Vashi for this month" / "admissions in Dadar for ..."
    m = _re.search(
        r"\bin\s+([\w\s\-]+?)\s+for\s+(?:this|last|the|current)\s",
        q,
    )
    if m:
        candidate = m.group(1).strip()
        if candidate and candidate not in _BRANCH_KEYWORD_STOP and len(candidate) >= 3:
            keyword = candidate

    m = _re.search(r"\b(?:for|at|in|of)\s+([\w\s\-]+?)\s*(?:branch|centre|center|learning)\b", q)
    if not keyword and m:
        keyword = m.group(1).strip()

    if not keyword:
        m = _re.search(r"\b([\w\-]+(?:\s[\w\-]+)?)\s+(?:branch|centre|center)\b", q)
        if m:
            candidate = m.group(1).strip()
            if candidate not in _BRANCH_KEYWORD_STOP:
                keyword = candidate

    if not keyword:
        m = _re.search(
            r"^(?:show|what|how many|get|tell me|list(?:\s+all)?)?\s*(?:is|are|was|were)?\s*"
            r"([\w\-]+(?:\s[\w\-]+)?)\s+"
            r"(?:collections?|students?|enrollment|enroll|admissions?|dropouts?|bad debt|pending|occupancy|revenue|leads?)\b",
            q,
        )
        if m:
            candidate = m.group(1).strip()
            stop_words = _BRANCH_KEYWORD_STOP | {
                "total", "the", "monthly", "new", "active", "average", "avg",
            }
            if candidate not in stop_words and len(candidate) >= 3:
                keyword = candidate

    if not keyword:
        m = _re.search(r"\bin\s+([\w\s\-]+?)\s*$", q)
        if m:
            candidate = m.group(1).strip()
            stop = _BRANCH_KEYWORD_STOP | {
                "total", "the", "this", "last", "each", "every", "any",
                "month", "quarter", "year", "week", "today",
            }
            if candidate and candidate not in stop and len(candidate) >= 3:
                keyword = candidate

    if not keyword:
        # "collection for wakad", "students at dadar", "revenue of surat" — a
        # bare branch name after for/at/in/of with no trailing "branch"/"centre"
        # word. Safe to try broadly: the caller only trusts this candidate if
        # it resolves to a real centre via lookup_center_by_keyword, so a false
        # match (e.g. "for this month") is simply ignored, not acted on.
        m = _re.search(r"\b(?:for|at|of)\s+([\w\-]+(?:\s[\w\-]+)?)\s*[?.!]?\s*$", q)
        if m:
            candidate = m.group(1).strip()
            stop = _BRANCH_KEYWORD_STOP | {
                "total", "the", "this", "last", "each", "every", "any",
                "month", "quarter", "year", "week", "today", "this month",
                "last month", "this year", "last year", "this quarter",
            }
            if candidate and candidate not in stop and len(candidate) >= 3:
                keyword = candidate

    if not keyword or len(keyword) < 3 or keyword in _BRANCH_KEYWORD_STOP:
        return None
    return keyword


def _resolve_branch_specific(
    raw_question: str,
    normalized: str,
    months: list[str] | None,
    filter_branch_ids: list[int] | None = None,
) -> list[dict]:
    """Branch-specific answers via dashboard loaders (respects effective months)."""
    keyword = _extract_branch_keyword(raw_question)
    center = analytics_db.lookup_center_by_keyword(keyword) if keyword else None
    if not center:
        named = analytics_db.find_centers_in_question(raw_question)
        if len(named) == 1:
            center = named[0]

    branch_ids: list[int] | None = None
    short: str | None = None
    if center:
        branch_ids = [int(center["id"])]
        short = analytics_db.short_branch_name(center["name"])
    elif filter_branch_ids:
        branch_ids = [int(b) for b in filter_branch_ids if b]
        if len(branch_ids) == 1:
            centers = analytics_db.centers_from_branch_ids(branch_ids)
            if centers:
                short = analytics_db.short_branch_name(centers[0]["name"])
        elif len(branch_ids) > 1:
            short = f"{len(branch_ids)} selected branches"

    if not branch_ids:
        return []

    q = normalized

    if any(w in q for w in ("collect", "revenue", "fee", "amount")):
        kpis = analytics_db.get_collection_data(branch_ids, months)["kpis"]
        return [{"branch": short, "collection_lakhs": kpis["total_collection"]}]

    if any(w in q for w in ("dropout", "bad debt")):
        kpis = analytics_db.get_student_data(branch_ids, months)["kpis"]
        return [{
            "branch": short,
            "dropout_count": kpis["new_dropout_count"] + kpis["prev_dropout_count"],
            "bad_debt_lakhs": round(
                float(kpis["new_dropout_lakhs"] or 0) + float(kpis["prev_dropout_lakhs"] or 0), 2
            ),
        }]

    if any(w in q for w in ("lead", "enquir", "conversion", "marketing")):
        kpis = analytics_db.get_marketing_data(branch_ids, months)["kpis"]
        return [{
            "branch": short,
            "total_leads": kpis["total_leads"],
            "enrolled": kpis["enrolled"],
            "conversion_pct": kpis["conversion_rate"],
        }]

    if any(w in q for w in ("admission", "admit", "enroll")):
        kpis = analytics_db.get_student_data(branch_ids, months)["kpis"]
        return [{
            "branch": short,
            "new_students": kpis["new_students"],
            "active_students": kpis["net_active_students"],
        }]

    if any(w in q for w in ("pending",)):
        row = analytics_db.get_pending_dues_row(branch_ids)
        return [{"branch": short, **row}]

    if "capacity" in q or re.search(r"\bbatch\b", q):
        kpis = analytics_db.get_student_data(branch_ids, months)["kpis"]
        return [{"branch": short, "centre_capacity": kpis["centre_capacity"]}]

    # Default: student KPIs for named branch
    kpis = analytics_db.get_student_data(branch_ids, months)["kpis"]
    return [{
        "branch": short,
        "new_students": kpis["new_students"],
        "active_students": kpis["net_active_students"],
    }]


def build_filtered_sql(intent: str, branch_ids: list[int] | None, months: list[str] | None) -> tuple[str, str] | None:
    """Filter-aware verified SQL only — never returns unfiltered static registry SQL."""
    b_sa = _branch_in_lms(branch_ids, "sa")
    b_co = _branch_in_lms(branch_ids, "co")

    date_from, date_to, sorted_m = month_date_range(months)
    m_co = _months_in("co.date_time", sorted_m)
    m_sa = _months_in("sa.created_at", sorted_m)

    if intent == "discount_fees":
        df, dt, _ = month_date_range(months)
        m = f"AND sa.created_at >= '{df}' AND sa.created_at < '{dt}'"
        b = _branch_in_lms(branch_ids, "sa")
        sql = (
            "SELECT ROUND(SUM(COALESCE(sa.total_fees,0))/100000,2) AS total_fee_lakhs, "
            "ROUND(SUM(COALESCE(sa.discount_amount,0))/100000,2) AS discount_lakhs, "
            "ROUND(SUM(COALESCE(sa.final_amount,0))/100000,2) AS net_fee_lakhs, "
            "COUNT(DISTINCT sa.student_id) AS students "
            f"FROM student_admissions sa WHERE sa.deleted_at IS NULL {m} {b}"
        )
        return "lms", sql

    if intent == "avg_revenue_student":
        df, dt, _ = month_date_range(months)
        m = f"AND co.date_time >= '{df}' AND co.date_time < '{dt}'"
        b = _branch_in_lms(branch_ids, "sa")
        sql = (
            "SELECT ROUND(SUM(COALESCE(co.amount,0)) / COUNT(DISTINCT sa.student_id) / 1000, 2) "
            "AS avg_revenue_per_student_K FROM collections co "
            "JOIN student_admissions sa ON co.admission_id=sa.id "
            f"WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL {m} "
            f"AND co.payment_type NOT IN ('refund_payment') {b}"
        )
        return "lms", sql

    if intent == "writeoffs":
        sql = (
            "SELECT COUNT(*) AS writeoff_count, "
            "ROUND(SUM(COALESCE(amount,0))/100000,2) AS writeoff_lakhs "
            f"FROM writeoffs WHERE deleted_at IS NULL {_branch_in_lms(branch_ids)}"
        )
        return "lms", sql

    if intent == "course_type_revenue":
        sql = (
            "SELECT ct.type AS course_type, ROUND(SUM(COALESCE(co.amount,0))/100000,2) AS revenue_lakhs "
            "FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id "
            "JOIN courses c ON sa.course_id=c.id JOIN course_types ct ON c.course_type=ct.id "
            "WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL "
            f"{m_co} AND co.payment_type NOT IN ('refund_payment') {b_co}"
            " GROUP BY ct.id, ct.type ORDER BY revenue_lakhs DESC"
        )
        return "lms", sql

    if intent == "branch_transaction_count":
        m = _months_in("co.date_time", sorted_m)
        b = _branch_in_lms(branch_ids, "sa")
        sql = (
            "SELECT c.name AS branch, COUNT(*) AS transaction_count, "
            "ROUND(SUM(COALESCE(co.amount,0))/100000,2) AS collection_lakhs "
            "FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id "
            "JOIN centers c ON sa.center_id=c.id "
            f"WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND c.deleted_at IS NULL {m} "
            "AND co.payment_type NOT IN ('refund_payment') "
            "AND c.name NOT LIKE '%TEST%' AND c.name NOT LIKE '%Dummy%' "
            f"{b} GROUP BY c.id, c.name ORDER BY transaction_count DESC LIMIT 10"
        )
        return "lms", sql

    return None


def resolve_intent(
    intent: str,
    normalized: str,
    raw_question: str,
    dashboard: str,
    filters,
    *,
    branch_ids_override: list[int] | None = None,
) -> tuple[str | None, str | list[dict], str]:
    """
    Resolve intent to dashboard rows or (db, sql).
    Returns (db_or_none, sql_or_rows, source).
    """
    branch_ids, months = parse_filters(filters)
    if branch_ids_override:
        branch_ids = list(branch_ids_override)
    q = normalized

    # ── Branch-specific (dashboard loaders, respects filters) ─────────────
    if intent == "branch_specific":
        rows = _resolve_branch_specific(raw_question, q, months, filter_branch_ids=branch_ids)
        return None, rows, "dashboard_branch"

    if intent == "branch_collection_compare":
        centers = analytics_db.find_centers_in_question(raw_question)
        if len(centers) < 2 and branch_ids and len(branch_ids) >= 2:
            centers = analytics_db.centers_from_branch_ids(branch_ids)
        if len(centers) < 2:
            return None, [], "dashboard_collection"
        # Dashboard-aware: compares whichever metric the ACTIVE tab is about
        # (student count, leads, revenue, ...) instead of always defaulting to
        # collection regardless of which dashboard the question was asked on.
        rows = analytics_db.get_branch_metric_compare_rows(centers, months, dashboard)
        return None, rows, f"dashboard_{(dashboard or 'collection').lower()}"

    # ── Student KPIs (always dashboard) ─────────────────────────────────────
    if intent in _DASHBOARD_KPI_INTENTS or intent == "student_kpi":
        kpis = analytics_db.get_student_data(branch_ids, months)["kpis"]
        if intent == "active_students":
            return None, [{"active_students": kpis["net_active_students"]}], "dashboard_student"
        if intent == "total_students":
            return None, [{"total_students": kpis["total_students"]}], "dashboard_student"
        if intent == "new_students":
            return None, [{"new_students": kpis["new_students"]}], "dashboard_student"
        if intent == "prev_students":
            return None, [{"prev_students": kpis["prev_students"]}], "dashboard_student"
        if intent == "prev_dropout_baddebt":
            return None, [{
                "prev_dropout_count": kpis["prev_dropout_count"],
                "prev_bad_debt_lakhs": kpis["prev_dropout_lakhs"],
            }], "dashboard_student"
        if intent == "new_dropout_baddebt":
            return None, [{
                "new_dropout_count": kpis["new_dropout_count"],
                "new_bad_debt_lakhs": kpis["new_dropout_lakhs"],
            }], "dashboard_student"
        if intent == "bad_debt_recovered":
            return None, [{
                "recovered_count": kpis["recovered_count"],
                "recovered_lakhs": kpis["recovered_lakhs"],
            }], "dashboard_student"
        if intent == "dropout_baddebt":
            return None, [{
                "dropout_count": kpis["new_dropout_count"] + kpis["prev_dropout_count"],
                "bad_debt_lakhs": round(
                    float(kpis["new_dropout_lakhs"] or 0) + float(kpis["prev_dropout_lakhs"] or 0), 2
                ),
            }], "dashboard_student"
        if intent == "batch_capacity":
            row: dict[str, Any] = {"centre_capacity": kpis["centre_capacity"]}
            if branch_ids and len(branch_ids) == 1:
                centers = analytics_db.centers_from_branch_ids(branch_ids)
                if centers:
                    row["branch"] = analytics_db.short_branch_name(centers[0]["name"])
            return None, [row], "dashboard_student"
        return None, _student_kpi_pick(q, kpis), "dashboard_student"

    # ── Collection totals & aux KPIs ────────────────────────────────────────
    if intent in _COLLECTION_INTENTS or intent == "collection_kpi":
        return None, _collection_total_rows(branch_ids, months, dashboard), "dashboard_collection"

    if intent == "collection_this_month":
        return None, [analytics_db.get_this_month_collection_row(branch_ids)], "dashboard_collection"

    if intent == "enrollment_this_month":
        return None, [analytics_db.get_this_month_enrollment_row(branch_ids)], "dashboard_student"

    if intent == "pending_dues":
        return None, [analytics_db.get_pending_dues_row(branch_ids)], "dashboard_student"

    if intent == "refunds":
        return None, [analytics_db.get_refunds_row(branch_ids, months)], "dashboard_collection"

    if intent == "avg_collection_per_transaction":
        return None, [analytics_db.get_avg_collection_per_transaction_row(branch_ids, months)], "dashboard_collection"

    if intent == "yoy_collection":
        return None, [analytics_db.get_yoy_collection_row(branch_ids, months)], "dashboard_collection"

    # ── Marketing conversion ────────────────────────────────────────────────
    if intent in ("marketing_conversion", "marketing_conversion_kpi", "marketing_conversion_this_month"):
        if intent == "marketing_conversion_this_month":
            return None, [analytics_db.get_this_month_marketing_row(branch_ids)], "dashboard_marketing"
        kpis = analytics_db.get_marketing_data(branch_ids, months)["kpis"]
        return None, [{
            "total_leads": kpis["total_leads"],
            "enrolled": kpis["enrolled"],
            "registered": kpis["registered"],
            "conversion_pct": kpis["conversion_rate"],
        }], "dashboard_marketing"

    if intent == "marketing_cancelled_kpi":
        kpis = analytics_db.get_marketing_data(branch_ids, months)["kpis"]
        return None, [{"status": "Cancelled", "count": kpis["cancelled"]}], "dashboard_marketing"

    if intent == "marketing_registered_kpi":
        kpis = analytics_db.get_marketing_data(branch_ids, months)["kpis"]
        return None, [{"status": "Registered", "count": kpis["registered"]}], "dashboard_marketing"

    if intent == "marketing_enrolled_kpi":
        kpis = analytics_db.get_marketing_data(branch_ids, months)["kpis"]
        return None, [{"status": "Enrolled", "count": kpis["enrolled"]}], "dashboard_marketing"

    # ── BEP ─────────────────────────────────────────────────────────────────
    if intent in ("bep_kpi", "bep_summary"):
        return None, [analytics_db.get_bep_data(branch_ids, months)["kpis"]], "dashboard_bep"

    # ── Charts / tables ─────────────────────────────────────────────────────
    if intent == "student_monthly_comparison":
        rows = analytics_db.get_student_data(branch_ids, months).get("monthly_comparison") or []
        return None, rows, "dashboard_student"

    if intent == "quarterly_revenue_students":
        rows = analytics_db.get_student_data(branch_ids, months).get("quarterly_data") or []
        return None, rows, "dashboard_student"

    if intent in branch_wise.REGISTRY:
        resolved = branch_wise.resolve(intent, q, branch_ids, months)
        rows, _sf, source = resolved
        return None, rows, source

    if intent == "collection_payment_types":
        return None, analytics_db.get_payment_type_rows(branch_ids, months), "dashboard_collection"

    if intent == "monthly_collection":
        monthly = analytics_db.get_collection_data(branch_ids, months).get("monthly") or []
        rows = _normalize_rows(monthly, {"month_label": "month", "amount_lakhs": "collection_lakhs"})
        return None, rows, "dashboard_collection"

    if intent == "collection_monthly":
        return resolve_intent("monthly_collection", normalized, raw_question, dashboard, filters)

    if intent == "collection_monthly_new_prev":
        rows = analytics_db.get_collection_data(branch_ids, months).get("monthly_details") or []
        return None, rows, "dashboard_collection"

    if intent == "collection_centre_wise":
        return resolve_intent("branch_collection", normalized, raw_question, dashboard, filters)

    if intent == "fee_structure":
        fs = analytics_db.get_collection_data(branch_ids, months).get("fee_structure") or []
        rows = [{"type": r["name"], "amount_lakhs": r["value"], "pct": r["pct"]} for r in fs]
        return None, rows, "dashboard_collection"
    # discount_fees falls through to build_filtered_sql (filter-aware SQL)

    if intent == "monthly_revenue_students":
        raw = analytics_db.get_course_revenue_data(branch_ids, months).get("monthly_revenue") or []
        rows = _normalize_rows(raw, {"lbl": "month", "mk": "month_key"}) if raw else []
        return None, rows, "dashboard_course"

    if intent in ("course_top_revenue", "course_revenue"):
        from main import _top_n_from_question

        limit = _top_n_from_question(raw_question, default=10)
        rows = analytics_db.get_course_revenue_rows(branch_ids, months, limit=limit)
        return None, rows, "dashboard_course"

    if intent == "course_type_revenue":
        rows = analytics_db.get_course_revenue_data(branch_ids, months).get("course_table") or []
        return None, rows, "dashboard_course"

    if intent == "course_enrollment":
        return None, analytics_db.get_course_enrollment_rows(branch_ids, months), "dashboard_course"

    if intent == "marketing_campaigns":
        rows = analytics_db.get_marketing_data(branch_ids, months).get("campaigns") or []
        return None, rows, "dashboard_marketing"

    if intent in ("marketing_monthly_leads", "monthly_enquiry"):
        rows = analytics_db.get_marketing_data(branch_ids, months).get("monthly_leads") or []
        return None, rows, "dashboard_marketing"

    if intent == "total_enquiries":
        kpis = analytics_db.get_marketing_data(branch_ids, months)["kpis"]
        return None, [{"total_enquiries": kpis["total_leads"]}], "dashboard_marketing"

    if intent == "enquiry_status":
        rows = analytics_db.get_marketing_data(branch_ids, months).get("status_pie") or []
        return None, [
            {"status": r.get("name", r.get("status", "")), "count": r.get("value", r.get("count", 0))}
            for r in rows
        ], "dashboard_marketing"

    if intent == "monthly_enrollment":
        rows = analytics_db.get_student_data(branch_ids, months).get("monthly_comparison") or []
        if rows:
            return None, [
                {"month": r["month"], "students": r.get("current_year", 0)}
                for r in rows
            ], "dashboard_student"
        return None, [], "dashboard_student"

    if intent == "registry_sql":
        from main import _match_query_library, _SQL

        match = _match_query_library(raw_question, dashboard)
        if match:
            db, sql = match
            for key, entry in _SQL.items():
                if entry == (db, sql) or (entry[0] == db and entry[1] == sql):
                    return resolve_intent(key, normalized, raw_question, dashboard, filters)
        return None, [], "registry_rules"

    # ── Filter-aware SQL fallback ───────────────────────────────────────────
    built = build_filtered_sql(intent, branch_ids, months)
    if built:
        return built[0], built[1], "registry_filtered"

    return None, [], "none"
