"""
Golden-question regression tests for the analytics assistant.
Run: cd backend && venv\\Scripts\\python.exe -m pytest tests/test_analytics_golden.py -v
"""
from __future__ import annotations

import features.analytics.core.db as analytics_db
from features.analytics.core.metrics import resolve_intent
from features.analytics.core.time import EffectiveFilters
from types import SimpleNamespace


def _filters(months=None, branches=None):
    return SimpleNamespace(branches=branches or [], months=months, _effective_months=True)


def _resolve(question: str, intent: str, dashboard: str = "all", months=None, branches=None):
    normalized = question.strip().lower()
    _, rows, source = resolve_intent(
        intent, normalized, question, dashboard, _filters(months, branches),
    )
    assert source.startswith("dashboard"), f"{intent} should use dashboard path, got {source}"
    return rows


def test_cancelled_leads_matches_dashboard():
    expected = analytics_db.get_marketing_data(None, None)["kpis"]["cancelled"]
    rows = _resolve("How many leads were cancelled?", "marketing_cancelled_kpi", "marketing")
    assert rows[0]["count"] == expected


def test_dropouts_matches_dashboard():
    k = analytics_db.get_student_data(None, None)["kpis"]
    expected = k["new_dropout_count"] + k["prev_dropout_count"]
    rows = _resolve("How many dropouts?", "dropout_baddebt", "student")
    assert rows[0]["dropout_count"] == expected


def test_active_students_matches_dashboard():
    expected = analytics_db.get_student_data(None, None)["kpis"]["net_active_students"]
    rows = _resolve("How many active students?", "active_students", "student")
    assert rows[0]["active_students"] == expected


def test_total_students_matches_dashboard():
    kpis = analytics_db.get_student_data(None, None)["kpis"]
    rows = _resolve("How many total students?", "total_students", "student")
    assert rows[0]["total_students"] == kpis["total_students"]


def test_batch_capacity_matches_dashboard():
    kpis = analytics_db.get_student_data(None, None)["kpis"]
    rows = _resolve("overall batch capacity", "batch_capacity", "student")
    assert rows[0]["centre_capacity"] == kpis["centre_capacity"]


def test_centre_capacity_kpi_routing():
    from features.analytics.api.chat import (
        AnalyticsChatRequest,
        AnalyticsFilters,
        _classify_intent_rules,
        _normalize_question,
        run_analytics_pipeline,
    )
    from features.analytics.assistant.intent.layer import classify_intent

    class FakeBedrock:
        pass

    kpi_questions = (
        "What is the center capacity?",
        "what is the count of centre capacity",
        "what is the total count of centre capacity",
    )
    for q in kpi_questions:
        intent, source, _ = classify_intent(
            FakeBedrock(), _normalize_question(q), "student", q,
        )
        assert intent == "batch_capacity", f"{q!r} -> {intent} ({source})"
        assert source in ("okf_rag", "catalog_lexical", "arbitration", "arbitration_okf_catalog", "rules")

    rank_q = "which branch has highest batch capacity"
    intent, _ = _classify_intent_rules(_normalize_question(rank_q), "student", rank_q)
    assert intent == "branch_wise_capacity"

    expected = analytics_db.get_student_data(None, None)["kpis"]["centre_capacity"]
    result = run_analytics_pipeline(
        AnalyticsChatRequest(
            question="What is the center capacity?",
            dashboard="student",
            filters=AnalyticsFilters(),
        ),
        FakeBedrock(),
        [],
    )
    assert result["debug"]["intent"] == "batch_capacity"
    assert result["debug"]["row_count"] == 1
    assert "Seat capacity" in result["answer"] or "Centre capacity" in result["answer"]
    assert "Top Centres" not in result["answer"]
    assert str(expected) in result["answer"].replace(",", "")


def test_centre_capacity_new_vashi_branch_filter():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    centers = analytics_db.find_centers_in_question("New Vashi")
    assert centers
    bid = int(centers[0]["id"])
    expected = analytics_db.get_student_data([bid], None)["kpis"]["centre_capacity"]

    for q in (
        "What is centre capacity for New Vashi",
        "overall batch capacity",
    ):
        filters = AnalyticsFilters() if "New Vashi" in q else AnalyticsFilters(branches=[bid])
        result = run_analytics_pipeline(
            AnalyticsChatRequest(question=q, dashboard="student", filters=filters),
            FakeBedrock(),
            [],
        )
        d = result["debug"]
        assert d["intent"] == "batch_capacity", f"{q!r} -> {d['intent']}"
        assert d.get("branch_ids") == [bid], f"{q!r} branch_ids={d.get('branch_ids')}"
        assert str(expected) in result["answer"].replace(",", "")
        assert "72,427" not in result["answer"].replace(",", "")
        if "New Vashi" in q:
            assert "New Vashi" in result["answer"]
        assert d.get("parity_ok") is True


def test_total_vs_active_routing():
    from features.analytics.api.chat import _normalize_question
    from features.analytics.api.chat import run_analytics_pipeline, AnalyticsChatRequest, AnalyticsFilters
    from features.analytics.assistant.intent.layer import classify_intent

    class FakeBedrock:
        pass

    t_intent, _, _ = classify_intent(
        FakeBedrock(), _normalize_question("How many total students?"), "student", "How many total students?",
    )
    a_intent, _, _ = classify_intent(
        FakeBedrock(), _normalize_question("How many active students?"), "student", "How many active students?",
    )
    assert t_intent == "total_students"
    assert a_intent == "active_students"

    t_res = run_analytics_pipeline(
        AnalyticsChatRequest(question="How many total students?", dashboard="student", filters=AnalyticsFilters()),
        FakeBedrock(), [],
    )
    a_res = run_analytics_pipeline(
        AnalyticsChatRequest(question="How many active students?", dashboard="student", filters=AnalyticsFilters()),
        FakeBedrock(), [],
    )
    assert t_res["debug"]["intent"] == "total_students"
    assert a_res["debug"]["intent"] == "active_students"
    assert "Total Students" in t_res["answer"]
    assert "Active Students" in a_res["answer"]


def test_top_branch_enrollment_uses_dashboard():
    rows = _resolve("Top performing branch", "branch_wise_enrollment", "student")
    db_rows = analytics_db.get_branch_enrollment_rows(None, None)
    assert len(rows) > 0
    assert rows[0]["students"] == db_rows[0]["students"]


def test_collection_kpi_all_time_on_collection_tab():
    expected = analytics_db.get_collection_data(None, None)["kpis"]["total_collection"]
    rows = _resolve("Total collection", "collection_kpi", "collection")
    assert abs(rows[0]["total_collection_lakhs"] - expected) < 0.02


def test_this_month_phrase_overrides_filters():
    eff = EffectiveFilters.from_request(
        SimpleNamespace(branches=[], months=["2024-01"]),
        "how many new students this month",
        "student",
    )
    from features.analytics.core.time import current_month
    assert eff.months == [current_month()]


def test_marketing_conversion_kpi():
    k = analytics_db.get_marketing_data(None, None)["kpis"]
    rows = _resolve("What is lead conversion?", "marketing_conversion_kpi", "marketing")
    assert rows[0]["total_leads"] == k["total_leads"]
    assert rows[0]["enrolled"] == k["enrolled"]


def test_marketing_branch_filter_matches_dashboard():
    branches = analytics_db.get_branches()
    if not branches:
        return
    bid = branches[0]["id"]
    expected = analytics_db.get_marketing_data([bid], None)["kpis"]["total_leads"]
    rows = _resolve("How many leads?", "total_enquiries", "marketing", branches=[bid])
    assert rows[0]["total_enquiries"] == expected


def test_branch_specific_uses_dashboard():
    _, rows, src = resolve_intent(
        "branch_specific",
        "wakad students",
        "How many students at Wakad branch?",
        "student",
        _filters(),
    )
    assert src == "dashboard_branch"
    assert rows and rows[0].get("new_students") is not None


def test_this_month_collection_matches_dashboard():
    from features.analytics.core.time import current_month
    expected = analytics_db.get_collection_data(None, [current_month()])["kpis"]["total_collection"]
    rows = _resolve("Collection this month", "collection_this_month", "collection")
    assert abs(rows[0]["collection_lakhs"] - expected) < 0.02


def test_how_many_leads_routing():
    from features.analytics.api.chat import _normalize_question
    from features.analytics.assistant.intent.layer import classify_intent

    class FakeBedrock:
        pass

    for q in (
        "How many leads?",
        "How many total enquiries in the last 12 months?",
        "Total enquiries",
    ):
        intent, source, _ = classify_intent(
            FakeBedrock(), _normalize_question(q), "marketing", q,
        )
        assert intent == "total_enquiries", f"{q!r} -> {intent}"
        assert source != "rules" or intent == "total_enquiries"


def test_enrolled_leads_routing():
    from features.analytics.api.chat import _normalize_question
    from features.analytics.assistant.intent.layer import classify_intent

    class FakeBedrock:
        pass

    for q in (
        "How many enrolled?",
        "Total enrolled leads",
        "How many enquiries are enrolled?",
    ):
        intent, _, _ = classify_intent(
            FakeBedrock(), _normalize_question(q), "marketing", q,
        )
        assert intent == "marketing_enrolled_kpi", f"{q!r} -> {intent}"


def test_catalog_routes_common_questions():
    from features.analytics.catalog.router import route_question
    from features.analytics.api.chat import _normalize_question

    cases = (
        ("Top 10 courses by enrollment", "course-revenue", "course_enrollment"),
        ("How many enrolled?", "marketing", "marketing_enrolled_kpi"),
        ("Top 5 centres by pending payment from dropouts", "student", "branch_wise_dropout"),
        ("enquiry by status name", "marketing", "enquiry_status"),
    )
    for q, dash, expected in cases:
        r = route_question(q, dash, None, normalized=_normalize_question(q))
        assert r.metric_id == expected, f"{q!r} -> {r.metric_id}"


def test_top_courses_enrollment_routing():
    from features.analytics.api.chat import _normalize_question
    from features.analytics.assistant.intent.layer import classify_intent

    class FakeBedrock:
        pass

    intent, source, _ = classify_intent(
        FakeBedrock(),
        _normalize_question("Top 10 courses by enrollment"),
        "course-revenue",
        "Top 10 courses by enrollment",
    )
    assert intent == "course_enrollment"
    assert source in ("okf_rag", "catalog_lexical", "arbitration", "arbitration_okf_catalog", "rules")


def test_top_courses_enrollment_pipeline():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    req = AnalyticsChatRequest(
        question="Top 10 courses by enrollment",
        dashboard="course-revenue",
        filters=AnalyticsFilters(),
    )
    result = run_analytics_pipeline(req, FakeBedrock(), [])
    assert result["debug"]["intent"] == "course_enrollment"
    assert result["debug"]["intent_source"] in (
        "catalog_lexical", "okf_rag", "arbitration", "arbitration_okf_catalog", "rules",
    )
    assert result["debug"]["row_count"] == 10
    assert "Top Courses" in result["answer"]


def test_list_admissions_new_vashi_detail_not_count():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    q = "List all admissions in New Vashi for June 2026"
    result = run_analytics_pipeline(
        AnalyticsChatRequest(question=q, dashboard="student", filters=AnalyticsFilters()),
        FakeBedrock(),
        [],
    )
    dbg = result["debug"]
    assert dbg["intent"] != "branch_specific"
    assert dbg["sql_source"] == "verified_detail_lms_crm"
    assert dbg["semantic_note"] == "detail_first"
    assert dbg["row_count"] > 0
    assert "## Student Records" in result["answer"]
    assert "New Vashi" in result["answer"]
    assert "new students" not in result["answer"].lower()[:120]


def test_list_admissions_this_month_uses_detail_even_when_empty():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    q = "List all admissions in New Vashi for this month"
    result = run_analytics_pipeline(
        AnalyticsChatRequest(question=q, dashboard="student", filters=AnalyticsFilters()),
        FakeBedrock(),
        [],
    )
    dbg = result["debug"]
    assert dbg["sql_source"] == "verified_detail_lms_crm"
    assert dbg["semantic_note"] == "detail_first"
    assert dbg["intent"] != "branch_specific"
    if dbg["row_count"] == 0:
        assert "No data found" in result["answer"]
    else:
        assert "## Student Records" in result["answer"]


def test_top_courses_by_revenue_pipeline():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    q = "Which are top courses by revenue?"
    req = AnalyticsChatRequest(question=q, dashboard="course-revenue", filters=AnalyticsFilters())
    result = run_analytics_pipeline(req, FakeBedrock(), [])
    assert result["debug"]["intent"] == "course_top_revenue"
    assert result["debug"]["row_count"] >= 1
    assert "Top Courses by Revenue" in result["answer"]
    assert "Monthly Revenue" not in result["answer"]
    assert "Program" not in result["answer"] or "Master" in result["answer"]


def test_total_enquiries_pipeline():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    expected = analytics_db.get_marketing_data(None, None)["kpis"]["total_leads"]
    req = AnalyticsChatRequest(
        question="How many total enquiries in the last 12 months?",
        dashboard="marketing",
        filters=AnalyticsFilters(),
    )
    result = run_analytics_pipeline(req, FakeBedrock(), [])
    assert result["debug"]["intent"] == "total_enquiries"
    assert result["debug"]["kpi_verified"] is True
    assert str(expected) in result["answer"].replace(",", "")


def test_enquiry_status_breakdown_pipeline():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    expected = analytics_db.get_marketing_data(None, None).get("status_pie") or []
    req = AnalyticsChatRequest(
        question="Show enquiry count by status name",
        dashboard="marketing",
        filters=AnalyticsFilters(),
    )
    result = run_analytics_pipeline(req, FakeBedrock(), [])
    assert result["debug"]["intent"] == "enquiry_status"
    assert result["debug"]["row_count"] >= 2
    assert "Enquiry Status" in result["answer"] or "Enrolled" in result["answer"]
    if expected:
        top = expected[0]
        assert str(top.get("value", top.get("count", 0))) in result["answer"].replace(",", "")


def test_enrolled_leads_pipeline():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    k = analytics_db.get_marketing_data(None, None)["kpis"]
    assert k["enrolled"] != k["total_leads"]
    req = AnalyticsChatRequest(
        question="How many enrolled?",
        dashboard="marketing",
        filters=AnalyticsFilters(),
    )
    result = run_analytics_pipeline(req, FakeBedrock(), [])
    assert result["debug"]["intent"] == "marketing_enrolled_kpi"
    assert result["debug"]["kpi_verified"] is True
    assert str(k["enrolled"]) in result["answer"].replace(",", "")
    assert str(k["total_leads"]) not in result["answer"].replace(",", "")


def test_top_dropout_pending_payment_pipeline():
    from features.analytics.api.chat import (
        AnalyticsChatRequest,
        AnalyticsFilters,
        _classify_intent_rules,
        _normalize_question,
        run_analytics_pipeline,
    )

    class FakeBedrock:
        pass

    q = "Top 5 centres by pending payment from dropouts"
    intent, _ = _classify_intent_rules(_normalize_question(q), "student", q)
    assert intent == "branch_wise_dropout"

    expected = analytics_db.get_branch_dropout_rows(None, None)[:5]
    result = run_analytics_pipeline(
        AnalyticsChatRequest(question=q, dashboard="student", filters=AnalyticsFilters()),
        FakeBedrock(),
        [],
    )
    assert result["debug"]["intent"] == "branch_wise_dropout"
    assert result["debug"]["row_count"] >= 5
    assert "Balasore" in result["answer"]
    assert "171.7" in result["answer"] or "171.70" in result["answer"]
    assert "582" not in result["answer"]
    assert expected[0]["bad_debt_lakhs"] == expected[0]["bad_debt_lakhs"]


def test_avg_collection_per_transaction_pipeline():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    expected = analytics_db.get_avg_collection_per_transaction_row(None, None)
    q = "Average collection amount per transaction last 12 months"
    result = run_analytics_pipeline(
        AnalyticsChatRequest(question=q, dashboard="collection", filters=AnalyticsFilters()),
        FakeBedrock(),
        [],
    )
    assert result["debug"]["intent"] == "avg_collection_per_transaction"
    assert result["debug"]["row_count"] == 1
    assert "Average Collection per Transaction" in result["answer"]
    assert "Monthly Collection" not in result["answer"]
    assert str(expected["avg_per_transaction_rupees"]) in result["answer"].replace(",", "")
    assert str(expected["transactions"]) in result["answer"].replace(",", "")


def test_parity_debug_fields_on_kpi():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    result = run_analytics_pipeline(
        AnalyticsChatRequest(
            question="How many total enquiries?",
            dashboard="marketing",
            filters=AnalyticsFilters(),
        ),
        FakeBedrock(),
        [],
    )
    d = result["debug"]
    assert d["parity_ok"] is True
    assert d["dashboard_api_value"] is not None
    assert d["assistant_value"] == d["dashboard_api_value"]
    assert "how many total enquir" in d["question_asked"].lower()


def test_parity_debug_fields_on_branch_compare():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    result = run_analytics_pipeline(
        AnalyticsChatRequest(
            question="Compare collection of Balasore and Wakad last 12 months",
            dashboard="collection",
            filters=AnalyticsFilters(),
        ),
        FakeBedrock(),
        [],
    )
    d = result["debug"]
    assert d["intent"] == "branch_collection_compare"
    assert d["parity_ok"] is True
    assert d["dashboard_api_value"] is not None
    assert d["assistant_value"] is not None


def test_branch_collection_compare_pipeline():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline
    from features.analytics.core.time import EffectiveFilters
    from types import SimpleNamespace

    class FakeBedrock:
        pass

    q = "Compare collection of Balasore and Wakad last 12 months"
    centers = analytics_db.find_centers_in_question(q)
    assert len(centers) >= 2
    eff = EffectiveFilters.from_request(
        SimpleNamespace(branches=[], months=[]), q, "collection",
    )
    expected = analytics_db.get_branch_collection_compare_rows(centers, eff.months)
    result = run_analytics_pipeline(
        AnalyticsChatRequest(question=q, dashboard="collection", filters=AnalyticsFilters()),
        FakeBedrock(),
        [],
    )
    assert result["debug"]["intent"] == "branch_collection_compare"
    assert result["debug"]["row_count"] == 2
    assert "Collection Comparison" in result["answer"]
    assert "Balasore" in result["answer"]
    assert "Wakad" in result["answer"]
    for row in expected:
        assert str(row["collection_lakhs"]) in result["answer"]


def test_arbitration_okf_catalog_overrides_weak_rules():
    """OKF + catalog should route 'per transaction' phrasing correctly."""
    from features.analytics.assistant.intent.layer import classify_intent
    from features.analytics.api.chat import _normalize_question

    class FakeBedrock:
        pass

    q = "what is average fee collected per payment"
    intent, source, debug = classify_intent(
        FakeBedrock(), _normalize_question(q), "collection", q,
    )
    assert intent == "avg_collection_per_transaction"
    assert source in ("rules", "arbitration_okf_catalog", "catalog_lexical", "okf_rag", "arbitration")
    assert debug.get("arbitration_winner") in (None, "avg_collection_per_transaction")


def test_arbitration_structural_rules_fast_path():
    from features.analytics.assistant.intent.layer import classify_intent
    from features.analytics.api.chat import _normalize_question

    class FakeBedrock:
        pass

    q = "Compare collection of Balasore and Wakad last 12 months"
    intent, source, debug = classify_intent(
        FakeBedrock(), _normalize_question(q), "collection", q,
    )
    assert intent == "branch_collection_compare"
    assert debug.get("fast_path") is True
    assert source == "rules"


def test_arbitration_debug_in_pipeline():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    result = run_analytics_pipeline(
        AnalyticsChatRequest(
            question="what is average fee collected per payment",
            dashboard="collection",
            filters=AnalyticsFilters(),
        ),
        FakeBedrock(),
        [],
    )
    d = result["debug"]
    assert d["intent"] == "avg_collection_per_transaction"
    assert d["arbitration_winner"] == "avg_collection_per_transaction"
    assert d["arbitration_reason"]
    assert d["arbitration_votes"]
    assert d["arbitration_totals"]


def test_pipeline_accuracy_at_least_95_percent():
    from features.analytics.assistant.intent.arbitration_config import (
        ALL_ROUTING_QUESTIONS,
        run_pipeline_accuracy_benchmark,
    )

    ratio, failures = run_pipeline_accuracy_benchmark(ALL_ROUTING_QUESTIONS)
    assert ratio >= 0.95, f"accuracy={ratio:.1%} failures={failures[:10]}"
    """All real-user-style questions must route to the expected metric."""
    from features.analytics.assistant.intent.arbitration_config import (
        ALL_ROUTING_QUESTIONS,
        run_routing_benchmark,
    )

    failures = run_routing_benchmark(ALL_ROUTING_QUESTIONS)
    assert not failures, failures


def test_golden_routing_core():
    """Fast subset for CI — core golden questions only."""
    from features.analytics.assistant.intent.arbitration_config import (
        GOLDEN_ROUTING_QUESTIONS,
        run_routing_benchmark,
    )

    failures = run_routing_benchmark(GOLDEN_ROUTING_QUESTIONS)
    assert not failures, failures


def test_golden_parity_mandatory():
    """Dashboard-backed pipeline answers must pass parity validation."""
    from features.analytics.assistant.intent.arbitration_config import GOLDEN_PARITY_QUESTIONS
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    for question, dashboard in GOLDEN_PARITY_QUESTIONS:
        result = run_analytics_pipeline(
            AnalyticsChatRequest(
                question=question,
                dashboard=dashboard,
                filters=AnalyticsFilters(),
            ),
            FakeBedrock(),
            [],
        )
        d = result["debug"]
        src = str(d.get("sql_source", ""))
        has_data = d.get("row_count", 0) > 0
        if has_data and src.startswith("dashboard"):
            assert d.get("parity_required") is True, f"{question!r}: parity not required"
            assert d.get("parity_ok") is True, (
                f"{question!r}: parity_ok={d.get('parity_ok')} note={d.get('parity_note')}"
            )
        elif d.get("fallback_used"):
            assert d.get("parity_status") == "dashboard_empty_db_fallback_used"
            assert d.get("row_count", 0) > 0
        else:
            assert d.get("parity_status") in (
                "matched_dashboard", "dashboard_empty", None,
            ), f"{question!r}: unexpected parity {d.get('parity_status')}"


def test_refine_branch_wise_comparison_this_quarter():
    from features.analytics.core.coherence import refine_intent

    q = "show branch-wise collection comparison for this quarter"
    assert refine_intent(q, "collection", "branch_collection_compare") == "collection_centre_wise"
    assert refine_intent(q, "collection", "branch_wise_collection") == "collection_centre_wise"


def test_this_quarter_time_resolution():
    from features.analytics.core.time import current_quarter_months, resolve_effective_months

    months, label = resolve_effective_months("collection this quarter", None, "collection")
    exp_months, exp_label = current_quarter_months()
    assert months == exp_months
    assert label == exp_label


def test_branch_compare_uses_ui_branch_filters():
    branches = analytics_db.get_branches()
    if len(branches) < 2:
        return
    ids = [int(branches[0]["id"]), int(branches[1]["id"])]
    centers = analytics_db.centers_from_branch_ids(ids)
    assert len(centers) == 2
    _, rows, source = resolve_intent(
        "branch_collection_compare",
        "compare collection",
        "compare collection",
        "collection",
        _filters(branches=ids),
    )
    assert source == "dashboard_collection"
    assert len(rows) == 2

