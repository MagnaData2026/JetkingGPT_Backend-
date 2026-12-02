"""
Intent refinement — correct misrouted questions before data is fetched.
Prevents e.g. dropout pending-payment questions returning enrollment counts.
"""
from __future__ import annotations

import re


def _has_sig(q: str, key: str) -> bool:
    from main import _SIG, _has
    return _has(q, _SIG[key])


_BRANCH_WISE = re.compile(
    r"\b(centre|center|branch)\s*[- ]?wise\b|\b(by|per)\s+(centre|center|branch)\b",
    re.I,
)

_STUDENT_SCALAR_INTENTS = frozenset({
    "student_kpi", "active_students", "total_students", "new_students",
    "prev_students", "batch_capacity",
})


def _mentions_previous(q: str) -> bool:
    from main import _mentions_previous as _mp
    return _mp(q)


def student_scalar_kpi_from_question(q: str) -> str | None:
    """
    Detect which student-dashboard scalar KPI the question asks for.
    Used by refine_intent and rows_match_question so phrasing variants route consistently.
    """
    if question_wants_detail_records(q):
        return None
    if _BRANCH_WISE.search(q) or any(
        p in q for p in ("branch wise", "by branch", "by centre", "by center", "top branch", "top centre")
    ):
        return None
    if _is_dropout_metric(q):
        return None
    if "capacity" in q or re.search(r"\bbatch\b", q):
        if "student" in q or "centre" in q or "center" in q:
            return "batch_capacity"
    if "recover" in q and ("bad debt" in q or "dropout" in q):
        return "bad_debt_recovered"
    if _mentions_previous(q) and ("dropout" in q or "bad debt" in q):
        return "prev_dropout_baddebt"
    if ("new" in q or "newly" in q) and ("dropout" in q or "bad debt" in q):
        return "new_dropout_baddebt"

    asks_students = (
        "student" in q
        or ("admission" in q and any(w in q for w in ("how many", "count", "number of", "total")))
        or ("enroll" in q and any(w in q for w in ("how many", "count", "number of", "new")))
    )
    if not asks_students:
        return None

    if _mentions_previous(q):
        return "prev_students"
    if ("new" in q or "newly" in q) and ("student" in q or "admission" in q or "enroll" in q):
        return "new_students"
    if "active" in q and "student" in q:
        return "active_students"
    if any(m in q for m in (
        "total student", "total students", "student count", "number of students",
        "count of students", "how many students",
    )):
        return "total_students"
    if "total" in q and "student" in q:
        return "total_students"
    return None


def refine_intent(normalized: str, dashboard: str, intent: str) -> str:
    """Return a better intent when the classifier picked the wrong metric."""
    q = normalized
    dash = (dashboard or "all").lower()

    # List/detail questions are answered via LMS/CRM row queries — keep routed intent.
    if question_wants_detail_records(q):
        return intent

    # Pending payment / dues — not total student headcount
    if "pending" in q and "payment" in q:
        if any(w in q for w in ("top", "branch wise", "by branch", "by centre", "by center", "ranking", "dropout")):
            return "branch_wise_dropout"
        return "pending_dues"

    # Scalar total collection — not branch compare or centre-wise breakdown
    if re.match(r"^total collections?$", q.strip()) or q.strip() in ("overall collection", "how much collected"):
        return "collection_kpi"

    # Named branch + specific student KPI — resolve to the concrete metric via
    # the same full classifier used below, so branch_specific doesn't survive
    # as an unresolved placeholder for cases (previous/dropout/bad debt/recover)
    # the narrower literal checks used to miss.
    if intent == "branch_specific":
        resolved = student_scalar_kpi_from_question(q)
        if resolved:
            return resolved
        if "capacity" in q or re.search(r"\bbatch\b", q):
            return "batch_capacity"

    # OKF sometimes maps "total students for <branch>" to batch_capacity
    if intent == "batch_capacity" and "total" in q and "student" in q:
        if "capacity" not in q and not re.search(r"\bbatch\b", q):
            return "total_students"

    # Named branch compare (Andheri vs Borivali) — before quarter/branch-wise rewrites
    if any(w in q for w in ("compare", "comparison", "vs", "versus", "between")):
        import features.analytics.core.db as analytics_db
        centers = analytics_db.find_centers_in_question(q)
        if len(centers) >= 2 and (
            _has_sig(q, "collect") or "collection" in q or "revenue" in q
        ):
            return "branch_collection_compare"

    # This-month / this-quarter collection — beat per-transaction / monthly trend misroutes
    if "this month" in q or "mtd" in q:
        if _has_sig(q, "collect") or "collection" in q:
            return "collection_this_month"
        if _has_sig(q, "enquiry") or "lead" in q:
            if "conversion" not in q and not any(
                w in q for w in ("cancel", "cancelled", "registered", "enrolled", "campaign")
            ):
                return "total_enquiries"
            return "marketing_conversion_this_month"
        if ("enroll" in q or "admission" in q) and "student" in q:
            return "enrollment_this_month"
    if re.search(r"\bthis quarter\b|\bcurrent quarter\b", q):
        if _has_sig(q, "collect") or "collection" in q:
            return "collection_centre_wise"

    # Refunds — never enquiries, writeoffs, or conversion KPIs
    if ("refund" in q or _has_sig(q, "refund")) and not any(
        w in q for w in ("writeoff", "write off", "write-off")
    ):
        return "refunds"

    # Centre/branch-wise breakdown — not named-branch compare
    if _BRANCH_WISE.search(q):
        if _has_sig(q, "collect") or "collection" in q:
            return "collection_centre_wise"

    # Compare collection across two+ named branches (generic branch-wise → centre-wise)
    if any(w in q for w in ("compare", "comparison", "vs", "versus")):
        import features.analytics.core.db as analytics_db
        centers = analytics_db.find_centers_in_question(q)
        if len(centers) >= 2 and (
            _has_sig(q, "collect") or "collection" in q or "revenue" in q
        ):
            return "branch_collection_compare"
        if _BRANCH_WISE.search(q) and (
            _has_sig(q, "collect") or "collection" in q
        ):
            return "collection_centre_wise"

    # Named compare misroute without two centres → centre-wise only when breakdown asked
    if intent == "branch_collection_compare":
        import features.analytics.core.db as analytics_db
        if len(analytics_db.find_centers_in_question(q)) < 2:
            if _BRANCH_WISE.search(q) and (
                _has_sig(q, "collect") or "collection" in q
            ):
                return "collection_centre_wise"

    # Recovered bad debt — branch ranking ("which centre recovered highest")
    # beats the flat scalar, same as branch_wise_dropout beats dropout_baddebt.
    if any(w in q for w in ("recovered", "recovery", "recover")):
        if re.search(r"\bwhich\s+(branch|centre|center)\b", q) and any(
            w in q for w in (
                "highest", "most", "maximum", "top", "best", "greatest",
                "lowest", "least", "worst", "smallest", "bottom", "minimum",
            )
        ):
            return "branch_wise_recovered"
        if "bad debt" in q:
            return "bad_debt_recovered"

    # Dropout / pending payment must not use enrollment
    if intent in ("branch_wise_enrollment", "student_kpi", "new_students", "active_students", "total_students"):
        if _is_dropout_metric(q):
            return "branch_wise_dropout"

    # Average per transaction — not monthly trend
    if intent in ("collection_monthly", "collection_kpi", "monthly_collection", "unknown"):
        if ("per transaction" in q or "per txn" in q) and (
            _has_sig(q, "collect") or "collection" in q or "average" in q or "avg" in q
        ):
            return "avg_collection_per_transaction"

    # Status breakdown vs total count
    if intent == "total_enquiries" and _is_status_breakdown(q):
        return "enquiry_status"

    # Student scalar KPI — disambiguate new / previous / active / total from phrasing
    student_kpi = student_scalar_kpi_from_question(q)
    if student_kpi and intent != student_kpi:
        if intent in _STUDENT_SCALAR_INTENTS or intent in ("student_kpi", "unknown"):
            return student_kpi

    # A resolved single named branch (branch_specific), or a "which branch has
    # the top/highest/most X" ranking question (branch_wise_*), is ground-truth
    # from an explicit structural signal — don't let generic catalog lexical
    # scoring second-guess it into a different, branch-unaware metric (this is
    # what turned "collection for Wakad" into the global total, and "which
    # centre has the highest dropout count" into an ambiguous scalar KPI).
    from features.analytics.core.branch_wise import REGISTRY as _branch_wise_registry

    if intent == "branch_specific" or intent in _branch_wise_registry:
        return intent

    # Catalog phrase/keyword match — all dashboards and metrics (not question-specific hacks)
    from features.analytics.catalog.router import catalog_coherence_intent

    catalog_pick = catalog_coherence_intent(q, dash, intent)
    if catalog_pick:
        return catalog_pick

    return intent


def _expected_kpi_keys(intent: str) -> tuple[str, ...]:
    from features.analytics.core.validate import _KEY_MAP
    return _KEY_MAP.get(intent, ())


def rows_match_question(
    question: str,
    intent: str,
    rows: list[dict],
    dashboard: str = "all",
) -> bool:
    """False when fetched columns clearly don't answer the question."""
    if not rows:
        return True
    q = question.lower()
    keys = set(rows[0].keys())

    # Signal resolver — student KPI family + catalog (any metric / phrasing)
    signal_intent = student_scalar_kpi_from_question(q)
    if not signal_intent:
        from features.analytics.catalog.router import catalog_coherence_intent
        signal_intent = catalog_coherence_intent(q, dashboard, intent)
    if signal_intent and signal_intent != intent:
        return False
    target_intent = signal_intent or intent
    expected = _expected_kpi_keys(target_intent)
    if expected and not any(k in keys for k in expected):
        return False

    if ("pending" in q and "payment" in q) or ("dropout" in q and "bad debt" in q):
        return intent == "branch_wise_dropout" and "bad_debt_lakhs" in keys

    if _is_avg_revenue_branch(q):
        return intent == "branch_wise_avg_revenue" and "avg_revenue_per_student_k" in {
            k.lower() for k in keys
        }

    if _is_branch_capacity(q):
        return intent == "branch_wise_capacity" and "batch_capacity" in keys

    from features.analytics.api.chat import _is_centre_capacity_kpi
    if _is_centre_capacity_kpi(q):
        return intent == "batch_capacity" and "centre_capacity" in keys

    if _is_payment_types(q):
        return intent == "collection_payment_types" and (
            "payment_type" in keys or "type" in keys
        )

    if _is_status_breakdown(q):
        return intent == "enquiry_status" and "status" in keys and "count" in keys

    if ("enrolled" in q or "enrol" in q) and "lead" in q:
        return intent in ("marketing_enrolled_kpi", "marketing_conversion_kpi")

    if "total enquir" in q or (q.strip().startswith("how many lead") and "status" not in q):
        return intent == "total_enquiries"

    if ("enquir" in q or "lead" in q) and ("this month" in q or "mtd" in q):
        return intent in ("total_enquiries", "marketing_conversion_this_month") and (
            "total_enquiries" in keys or "total_leads" in keys
        )

    if "course" in q and "revenue" in q and any(w in q for w in ("top", "best", "highest", "which")):
        return intent in ("course_top_revenue", "course_revenue") and "course_name" in keys

    if "per transaction" in q or "per txn" in q:
        return intent == "avg_collection_per_transaction" and "avg_per_transaction_rupees" in keys

    if "refund" in q:
        return intent == "refunds" and "refund_count" in keys

    if question_wants_detail_records(q) and rows_are_dashboard_summary(rows):
        return False

    return True


def _is_dropout_metric(q: str) -> bool:
    if any(w in q for w in ("recovered", "recovery", "recover")):
        return False
    # "cancelled" is a dropout synonym (cancelled admission) but also means
    # cancelled *lead* on the marketing/CRM side.
    if "cancelled" in q and any(w in q for w in ("lead", "enquir", "campaign", "marketing")):
        return "bad debt" in q or "dropout" in q
    if _has_sig(q, "dropout") or "bad debt" in q:
        return True
    return "pending" in q and "payment" in q and (
        "dropout" in q or "bad debt" in q or _has_sig(q, "dropout")
    )


def _is_avg_revenue_branch(q: str) -> bool:
    return (
        _has_sig(q, "avg_student")
        or "per student" in q
        or ("average" in q and "revenue" in q)
        or "avg revenue" in q
    ) and any(w in q for w in ("branch", "centre", "center", "top", "which", "highest"))


def _is_branch_capacity(q: str) -> bool:
    from features.analytics.api.chat import _is_branch_capacity_question
    return _is_branch_capacity_question(q)


def _is_payment_types(q: str) -> bool:
    return "payment type" in q or "distinct payment" in q or (
        "payment" in q and ("type" in q or "types" in q) and "how many" in q
    )


def _is_status_breakdown(q: str) -> bool:
    from main import _SIG, _has
    if _has(q, _SIG["enq_status"]):
        return True
    return any(
        p in q
        for p in (
            "by status", "status wise", "status name", "status breakdown",
            "grouped by status", "group by status", "per status",
        )
    )


def question_wants_detail_records(q: str) -> bool:
    """True when the user wants individual rows, not a single KPI number."""
    q = q.lower()
    if any(w in q for w in ("how many", "count", "total number", "number of", "what is the total")):
        if not any(p in q for p in ("list all", "list the", "show all")):
            if not re.search(r"\blist\b", q):
                return False
    detail_phrases = (
        "list all", "list the", "list every", "list each", "show all", "show me all",
        "give me all", "all records", "all details", "full list", "name all",
        "who are", "which students", "which leads", "details of", "detail for",
        "enumerate", "every student", "every lead", "every admission", "every enquiry",
    )
    if any(p in q for p in detail_phrases):
        return True
    if re.search(r"\blist\b", q) and not re.search(
        r"\blist of (top|best|highest|worst)\b", q
    ):
        return True
    return False


_DETAIL_ROW_KEYS = frozenset({
    "admission_id", "student_name", "enrollment_number", "enquiry_id", "lead_id",
    "first_name", "last_name", "email", "mobile", "course_name", "status_name",
    "admitted_on", "created_on", "reference_no", "payment_type", "transaction_id",
    "payment_date", "branch_name", "interested_in",
})

_SUMMARY_ONLY_KEYS = frozenset({
    "new_students", "active_students", "prev_students", "total_leads", "enrolled",
    "conversion_pct", "collection_lakhs", "total_collection_lakhs", "dropout_count",
    "bad_debt_lakhs", "total_enquiries", "registered", "students",
})


def rows_are_dashboard_summary(rows: list[dict]) -> bool:
    """True when rows are a KPI / aggregate, not individual records."""
    if not rows:
        return False
    keys = set(rows[0].keys())
    if keys & _DETAIL_ROW_KEYS:
        return False
    if len(rows) == 1:
        k = keys - {"branch", "centre", "month", "month_key", "month_label"}
        if k <= _SUMMARY_ONLY_KEYS:
            return True
    if len(rows) > 1 and len(keys) <= 4:
        if "branch" in keys or "centre" in keys:
            if keys & _SUMMARY_ONLY_KEYS:
                return True
    return False


def needs_detail_answer(question: str, intent: str, rows: list[dict]) -> bool:
    """True when we should re-query LMS/CRM for row-level data."""
    if not question_wants_detail_records(question):
        return False
    if not rows:
        return True
    if rows_are_dashboard_summary(rows):
        return True
    return not rows_match_question(question, intent, rows)
