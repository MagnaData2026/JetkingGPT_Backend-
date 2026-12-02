"""Tests for dashboard-level insight/summary questions (assistant.insights.*)."""
from __future__ import annotations

from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline
from features.analytics.assistant.insights.detect import (
    detect_insight_mode,
    is_dashboard_insight_question,
)
from features.analytics.assistant.insights.summary import (
    _collect_allowed_numbers,
    _unverified_numbers,
)
from features.analytics.assistant.intent.arbitration_config import ALL_ROUTING_QUESTIONS
from features.analytics.assistant.intent.production_misroutes import PRODUCTION_MISROUTES

_EXAMPLE_INSIGHT_QUESTIONS: tuple[str, ...] = (
    "Summarize this dashboard.",
    "Give me an overview of this dashboard.",
    "Explain the key insights from this dashboard.",
    "What are the main KPIs on this dashboard?",
    "What are the most important numbers here?",
    "Highlight the best-performing metric.",
    "Highlight the worst-performing metric.",
    "Are there any concerning trends on this dashboard?",
    "What has improved during the selected period?",
    "What has declined during the selected period?",
    "What should management pay attention to?",
    "Give me three key insights from this dashboard.",
    "Give me an executive summary of this dashboard.",
    "Explain this dashboard in simple language.",
    "What are the major trends visible here?",
    "Are there any unusual values or anomalies?",
    "Which branch is performing best?",
    "Which branch needs improvement?",
    "Compare the major metrics shown here.",
    "Summarize this dashboard branch-wise.",
    "Summarize this dashboard month-wise.",
    "Summarize the dashboard for the selected branches.",
    "Summarize the dashboard for the selected months.",
    "What changed compared with the previous period?",
    "What recommendations can you give based on this dashboard?",
)


class _FakeBedrock:
    """No converse()/get_embedding() — exercises the deterministic fallback path."""


def test_all_example_questions_detected_as_insight():
    for q in _EXAMPLE_INSIGHT_QUESTIONS:
        assert is_dashboard_insight_question(q), f"not detected as insight: {q!r}"


def test_insight_detector_does_not_collide_with_kpi_questions():
    for q, _dash, _expected in ALL_ROUTING_QUESTIONS:
        assert not is_dashboard_insight_question(q), f"KPI question misdetected as insight: {q!r}"
    for m in PRODUCTION_MISROUTES:
        assert not is_dashboard_insight_question(m.question), (
            f"misroute question misdetected as insight: {m.question!r}"
        )


def test_insight_mode_classification():
    assert detect_insight_mode("What changed compared with the previous period?") == "comparison"
    assert detect_insight_mode("What has improved during the selected period?") == "comparison"
    assert detect_insight_mode("Summarize this dashboard branch-wise.") == "branch_wise"
    assert detect_insight_mode("Summarize this dashboard month-wise.") == "month_wise"
    assert detect_insight_mode("Summarize this dashboard.") == "overview"


def test_pipeline_routes_insight_question_before_kpi_arbitration():
    req = AnalyticsChatRequest(
        question="Summarize this dashboard.", dashboard="collection", filters=AnalyticsFilters(),
    )
    result = run_analytics_pipeline(req, _FakeBedrock(), [])
    dbg = result["debug"]
    assert dbg["intent"] == "dashboard_insight"
    assert dbg["routing_mode"] == "dashboard_insight"
    assert result["answer"]


def test_pipeline_unknown_dashboard_asks_to_pick_a_tab():
    req = AnalyticsChatRequest(
        question="Summarize this dashboard.", dashboard="all", filters=AnalyticsFilters(),
    )
    result = run_analytics_pipeline(req, _FakeBedrock(), [])
    assert "specific tab" in result["answer"].lower()


def test_comparison_mode_computes_real_deltas():
    req = AnalyticsChatRequest(
        question="What changed compared with the previous period?",
        dashboard="marketing",
        filters=AnalyticsFilters(),
    )
    result = run_analytics_pipeline(req, _FakeBedrock(), [])
    summary = result["debug"]["insight_summary"]
    assert "deltas" in summary
    assert "prior_period" in summary
    for delta in summary["deltas"].values():
        assert "current" in delta and "prior" in delta


def test_guardrail_passes_real_numbers_from_the_data():
    summary = {
        "dashboard": "collection",
        "period": "last 12 months",
        "kpis": {"total_collection": 29852.67, "new_student_count": 52452},
    }
    allowed = _collect_allowed_numbers(summary)
    answer = "Total collection was Rs 29852.67 lakhs across 52452 new students in the last 12 months."
    assert _unverified_numbers(answer, allowed) == []


def test_guardrail_catches_a_fabricated_number():
    summary = {
        "dashboard": "collection",
        "period": "last 12 months",
        "kpis": {"total_collection": 29852.67},
    }
    allowed = _collect_allowed_numbers(summary)
    answer = "Total collection was Rs 45000.00 lakhs, a huge jump from last period."
    unverified = _unverified_numbers(answer, allowed)
    assert "45000.00" in unverified


def test_guardrail_ignores_period_phrase_numbers():
    summary = {"dashboard": "student", "period": "last 12 months", "kpis": {"new_students": 6424}}
    allowed = _collect_allowed_numbers(summary)
    answer = "New students totaled 6,424 over the last 12 months."
    assert _unverified_numbers(answer, allowed) == []
