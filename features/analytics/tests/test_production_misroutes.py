"""
Tests for every documented production misroute — add to production_misroutes.py when users report bugs.
"""
from __future__ import annotations


def test_all_production_misroutes_route_correctly():
    from features.analytics.assistant.intent.arbitration_config import run_misroute_benchmark

    failures = run_misroute_benchmark()
    assert not failures, failures


def test_each_production_misroute_not_wrong_metric():
    from features.analytics.assistant.intent.layer import classify_intent
    from features.analytics.assistant.intent.production_misroutes import PRODUCTION_MISROUTES
    from features.analytics.api.chat import _normalize_question

    class FakeBedrock:
        pass

    for m in PRODUCTION_MISROUTES:
        intent, _, debug = classify_intent(
            FakeBedrock(), _normalize_question(m.question), m.dashboard, m.question,
        )
        assert intent == m.correct_metric, (
            f"{m.note}: {m.question!r} -> {intent}, want {m.correct_metric}"
        )
        assert intent != m.wrong_metric, (
            f"Still routing to known-bad {m.wrong_metric} for {m.question!r}"
        )
