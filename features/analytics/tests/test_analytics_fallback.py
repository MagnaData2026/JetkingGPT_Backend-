"""Tests for dashboard-first + verified DB fallback."""
from __future__ import annotations

from unittest.mock import patch

import features.analytics.core.db as analytics_db
from features.analytics.api.chat import _intent_unresolved
from features.analytics.core.db_fallback import run_verified_db_fallback
from features.analytics.core.validate import build_parity_debug


def test_intent_unresolved_dashboard_empty_is_resolved_path():
    """Empty dashboard list is not 'unresolved' — execute_metric handles fallback."""
    assert _intent_unresolved("collection_centre_wise", [], None, "dashboard_collection") is False


def test_intent_unresolved_no_source():
    assert _intent_unresolved("unknown", None, None, "none") is True
    assert _intent_unresolved("foo", None, None, "") is True


def test_parity_empty_dashboard_not_matched():
    parity = build_parity_debug(
        "branch_collection_compare",
        [],
        "compare collection",
        None,
        None,
        "collection",
        "dashboard_collection",
        dashboard_rows_count=0,
    )
    assert parity["parity_ok"] is None
    assert parity["parity_status"] == "dashboard_empty"
    assert parity["fallback_required"] is True


def test_parity_fallback_used_status():
    parity = build_parity_debug(
        "total_enquiries",
        [{"total_enquiries": 10}],
        "how many enquiries",
        None,
        None,
        "marketing",
        "verified_db_fallback",
        fallback_used=True,
    )
    assert parity["parity_ok"] is True
    assert parity["parity_status"] == "dashboard_empty_db_fallback_used"
    assert parity["parity_required"] is False


def test_registry_fallback_collection_centre_wise():
    rows = run_verified_db_fallback(
        "collection_centre_wise",
        branch_ids=None,
        months=None,
    )
    if rows is None:
        return
    db, sql, data, source = rows
    assert db == "lms"
    assert source == "verified_db_fallback"
    assert len(data) > 0
    assert "branch" in data[0]


def test_execute_metric_dashboard_empty_triggers_fallback():
    from features.analytics.assistant.semantic.sql_builder import execute_metric
    from types import SimpleNamespace

    fake_rows = [{"branch": "Test", "collection_lakhs": 1.0}]
    filters = SimpleNamespace(branches=[], months=None, _effective_months=True)

    with patch(
        "features.analytics.core.metrics.resolve_intent",
        return_value=(None, [], "dashboard_collection"),
    ), patch(
        "features.analytics.core.verified_fallback.run_verified_fallback",
        return_value=("lms", "verified:collection_centre_wise_sql", fake_rows, "verified_db_fallback"),
    ):
        result = execute_metric(
            intent="collection_centre_wise",
            normalized="collection centre wise",
            raw_question="collection centre wise",
            dashboard="collection",
            eff_filters=filters,
            bedrock=None,
            branch_ids=None,
            months=None,
            period_label="",
        )

    assert result.fallback_attempted is True
    assert result.fallback_used is True
    assert result.dashboard_rows_count == 0
    assert len(result.rows) == 1
    assert result.sql_source == "verified_db_fallback"


def test_execute_metric_both_empty_no_data():
    from features.analytics.assistant.semantic.sql_builder import execute_metric
    from types import SimpleNamespace

    filters = SimpleNamespace(branches=[], months=None, _effective_months=True)

    with patch(
        "features.analytics.core.metrics.resolve_intent",
        return_value=(None, [], "dashboard_collection"),
    ), patch(
        "features.analytics.core.verified_fallback.run_verified_fallback",
        return_value=None,
    ):
        result = execute_metric(
            intent="collection_centre_wise",
            normalized="collection centre wise",
            raw_question="collection centre wise",
            dashboard="collection",
            eff_filters=filters,
            bedrock=None,
            branch_ids=None,
            months=None,
            period_label="",
        )

    assert result.fallback_attempted is True
    assert result.fallback_used is False
    assert result.rows == []
    assert result.semantic_note == "no_data"


def test_branch_quarter_routes_centre_wise():
    from features.analytics.api.chat import _classify_intent_rules, _normalize_question
    from features.analytics.core.coherence import refine_intent

    q = "Show branch-wise collection comparison for this quarter"
    n = _normalize_question(q)
    intent, _ = _classify_intent_rules(n, "collection", q)
    final = refine_intent(n, "collection", intent)
    assert final in ("collection_centre_wise", "branch_wise_collection")
    assert final != "branch_collection_compare"


def test_named_branch_compare_routes_compare():
    from features.analytics.assistant.intent.layer import classify_intent
    from features.analytics.api.chat import _normalize_question

    class FakeBedrock:
        pass

    branches = analytics_db.get_branches()
    if len(branches) < 2:
        return
    n1 = analytics_db.short_branch_name(branches[0]["name"])
    n2 = analytics_db.short_branch_name(branches[1]["name"])
    q = f"Compare {n1} vs {n2} collection this quarter"
    intent, _, _ = classify_intent(FakeBedrock(), _normalize_question(q), "collection", q)
    assert intent == "branch_collection_compare"


def test_execute_metric_unknown_tries_db_explore():
    from features.analytics.assistant.semantic.sql_builder import execute_metric
    from types import SimpleNamespace

    filters = SimpleNamespace(branches=[], months=None, _effective_months=True)
    fake_rows = [{"course_name": "JK CCNA", "student_count": 42}]

    class FakeBedrock:
        def converse(self, *args, **kwargs):
            return {"output": {"message": {"content": [{"text": '{"db":"lms","sql":"SELECT 1 AS student_count LIMIT 10"}'}]}}}

    with patch(
        "features.analytics.core.metrics.resolve_intent",
        return_value=(None, None, "none"),
    ), patch(
        "features.analytics.core.verified_fallback.run_verified_fallback",
        return_value=None,
    ), patch(
        "features.analytics.api.chat._attempt_db_explore",
        return_value=("lms", "SELECT 1 AS student_count LIMIT 10", fake_rows),
    ):
        result = execute_metric(
            intent="unknown",
            normalized="courses with most students in wakad",
            raw_question="courses with most students in wakad",
            dashboard="student",
            eff_filters=filters,
            bedrock=FakeBedrock(),
            branch_ids=None,
            months=None,
            period_label="last 12 months",
        )

    assert result.intent == "db_explore"
    assert result.used_db_explore is True
    assert result.rows == fake_rows
    assert result.sql_source == "db_explore"


def test_pipeline_no_data_message():
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline
    from types import SimpleNamespace

    class FakeBedrock:
        pass

    with patch(
        "features.analytics.assistant.pipeline.run_semantic_layer",
    ) as mock_sem:
        from features.analytics.assistant.semantic.sql_builder import ExecutionResult

        mock_sem.return_value = ExecutionResult(
            intent="collection_centre_wise",
            intent_source="rules",
            db="lms",
            sql="dashboard:dashboard_collection",
            rows=[],
            sql_source="dashboard_collection",
            used_db_explore=False,
            semantic_note="no_data",
            dashboard_source="dashboard_collection",
            dashboard_rows_count=0,
            fallback_attempted=True,
            fallback_used=False,
        )
        result = run_analytics_pipeline(
            AnalyticsChatRequest(
                question="collection centre wise empty test xyz",
                dashboard="collection",
            ),
            FakeBedrock(),
            [],
        )
    assert "No data found" in result["answer"]
    assert result["debug"].get("valid_empty_result") is True
    assert result["debug"].get("fallback_attempted") is True
