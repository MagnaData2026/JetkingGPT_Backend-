"""Tests for analytics conversation follow-up and case-insensitive routing."""
from __future__ import annotations

from features.analytics.api.chat import _classify_intent_rules, _normalize_question
from features.analytics.assistant.intent.layer import classify_intent
from features.analytics.core.conversation import (
    is_followup_question,
    resolve_question_with_history,
)


class _FakeBedrock:
    pass


def test_case_insensitive_routing():
    q_lower, _, _ = classify_intent(
        _FakeBedrock(),
        _normalize_question("HOW MANY TOTAL STUDENTS"),
        "student",
        "HOW MANY TOTAL STUDENTS",
    )
    q_mixed, _, _ = classify_intent(
        _FakeBedrock(),
        _normalize_question("How Many Total Students"),
        "student",
        "How Many Total Students",
    )
    assert q_lower == q_mixed
    assert q_lower == "total_students"


def test_followup_detection():
    assert is_followup_question("what about last month")
    assert is_followup_question("and for andheri?")
    assert not is_followup_question("how many total leads this month")


def test_followup_expands_with_prior_context():
    history = [
        {"role": "user", "content": "How many total students?"},
        {"role": "assistant", "content": "Total students: 12,614"},
    ]
    routing, display, is_fu = resolve_question_with_history(
        "what about last month?",
        history,
        _normalize_question,
    )
    assert is_fu is True
    assert display == "what about last month?"
    assert "previous question" in routing
    assert "total students" in routing


def test_different_topic_not_treated_as_followup():
    history = [
        {"role": "user", "content": "How many total students?"},
        {"role": "assistant", "content": "Total students: 12,614"},
    ]
    routing, display, is_fu = resolve_question_with_history(
        "how many total leads this month",
        history,
        _normalize_question,
    )
    assert is_fu is False
    assert routing == _normalize_question("how many total leads this month")
    assert display == "how many total leads this month"


def test_typo_students_routes_correctly():
    intent, _, _ = classify_intent(
        _FakeBedrock(),
        _normalize_question("how many totl studnets"),
        "student",
        "how many totl studnets",
    )
    assert intent in ("student_kpi", "active_students", "new_students", "total_students", "prev_students")


def test_typo_collection_routes_correctly():
    intent, _ = _classify_intent_rules(
        _normalize_question("what is totl collecton this month"),
        "collection",
        "what is totl collecton this month",
    )
    assert intent == "collection_this_month"


def test_typo_enquiry_routes_correctly():
    intent, _ = _classify_intent_rules(
        _normalize_question("how many enquries this month"),
        "marketing",
        "how many enquries this month",
    )
    assert intent in ("total_enquiries", "marketing_conversion_this_month")


def test_followup_opener_with_different_metric_not_expanded():
    history = [
        {"role": "user", "content": "How many total students?"},
        {"role": "assistant", "content": "Total students: 12,614"},
    ]
    _, _, is_fu = resolve_question_with_history(
        "what about total leads",
        history,
        _normalize_question,
    )
    assert is_fu is False


def test_short_ellipsis_is_followup():
    from features.analytics.core.conversation import is_followup_question

    assert is_followup_question("and last month?")
    assert not is_followup_question("how many total collection this month")


def test_paraphrase_same_intent_students():
    from features.analytics.assistant.intent.layer import classify_intent
    from features.analytics.api.chat import normalize_and_canonicalize

    class _B:
        pass

    b = _B()
    pairs = (
        ("How many total students", "number of students"),
        ("new student count", "how many new students"),
        ("how many enrollments", "how many new students"),
    )
    for a, bq in pairs:
        na = normalize_and_canonicalize(a, "student")
        nb = normalize_and_canonicalize(bq, "student")
        ia, _, _ = classify_intent(b, na, "student", na)
        ib, _, _ = classify_intent(b, nb, "student", nb)
        assert ia == ib, f"{a!r} ({ia}) vs {bq!r} ({ib})"


def test_paraphrase_same_intent_collection():
    from features.analytics.assistant.intent.layer import classify_intent
    from features.analytics.api.chat import normalize_and_canonicalize

    class _B:
        pass

    b = _B()
    pairs = (
        ("total revenue", "total collection"),
        ("collection for last 12 months", "total collection last 12 months"),
        ("branch wise collection", "collection by branch"),
    )
    for a, bq in pairs:
        na = normalize_and_canonicalize(a, "collection")
        nb = normalize_and_canonicalize(bq, "collection")
        ia, _, _ = classify_intent(b, na, "collection", na)
        ib, _, _ = classify_intent(b, nb, "collection", nb)
        assert ia == ib, f"{a!r} ({ia}) vs {bq!r} ({ib})"


def test_list_admissions_branch_not_branch_specific_intent():
    from features.analytics.core.coherence import question_wants_detail_records
    from features.analytics.api.chat import normalize_and_canonicalize

    q = "List all admissions in New Vashi for this month"
    nq = normalize_and_canonicalize(q, "student")
    assert question_wants_detail_records(nq) is True
    intent, _src = _classify_intent_rules(nq, "student", q)
    assert intent != "branch_specific", "list/detail questions must not use branch KPI intent"
    assert intent in ("enrollment_this_month", "student_kpi", "new_students")
