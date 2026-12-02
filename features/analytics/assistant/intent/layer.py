"""
Intent layer — collect signals from structural rules, OKF RAG, catalog; arbitrate final metric.

KPI routing is OKF + catalog + arbitration. Rules only fast-path structural shapes
(branch compare, time scope, breakdowns) that semantic SQL/loaders depend on.
"""
from __future__ import annotations

from typing import Any

from features.analytics.assistant.intent.arbitration import _rules_confidence, arbitrate_metric
from features.analytics.assistant.okf.rag import get_okf_rag

# Skip OKF only for unambiguous structural intents (not KPI totals/counts)
_STRUCTURAL_FAST_PATH_INTENTS = frozenset({
    "branch_collection_compare", "branch_specific",
    "collection_this_month", "enrollment_this_month", "marketing_conversion_this_month",
    "yoy_collection", "avg_collection_per_transaction", "collection_payment_types",
    "enquiry_status",
    "branch_wise_collection", "branch_wise_enrollment", "branch_wise_dropout",
    "branch_wise_enquiry", "marketing_branch_leads", "branch_wise_avg_revenue",
    "branch_wise_capacity", "branch_transaction_count", "collection_centre_wise",
    "collection_monthly", "collection_monthly_new_prev", "monthly_enrollment",
    "marketing_monthly_leads", "student_monthly_comparison", "monthly_revenue_students",
    "quarterly_revenue_students",
})


def classify_intent(
    bedrock: Any,
    normalized: str,
    dashboard: str,
    raw_question: str,
) -> tuple[str, str, dict[str, Any]]:
    """
    Returns (intent, source, debug_extra).
    """
    from features.analytics.api.chat import _classify_intent_rules
    from features.analytics.core.coherence import refine_intent, question_wants_detail_records

    rules_intent, rules_source = _classify_intent_rules(normalized, dashboard, raw_question)
    rules_conf = _rules_confidence(rules_intent, raw_question, dashboard)

    # List/detail questions — verified SQL handles row shape
    if question_wants_detail_records(raw_question) and rules_intent != "unknown":
        intent = refine_intent(normalized, dashboard, rules_intent)
        return intent, "rules", {
            "fast_path": True,
            "detail_shape": True,
            "rules_confidence": round(rules_conf, 3),
            "arbitration_winner": intent,
            "routing_mode": "structural_detail",
        }

    # Structural fast-path only — KPI questions always go through OKF + catalog
    if rules_intent in _STRUCTURAL_FAST_PATH_INTENTS and rules_conf >= 0.92:
        intent = refine_intent(normalized, dashboard, rules_intent)
        return intent, "rules", {
            "fast_path": True,
            "rules_confidence": round(rules_conf, 3),
            "arbitration_winner": intent,
            "routing_mode": "structural_fast_path",
        }

    rag = get_okf_rag(bedrock)
    okf_hits = rag.search(raw_question, lexical_only=False)
    okf_metric, okf_debug = rag.suggest_metric_from_hits(okf_hits, query=raw_question)
    okf_score = okf_hits[0].score if okf_hits else 0.0
    okf_context = rag.context_from_hits(okf_hits)

    intent, source, debug = arbitrate_metric(
        rules_intent=rules_intent,
        rules_source=rules_source,
        question=raw_question,
        dashboard=dashboard,
        bedrock=bedrock,
        okf_metric=okf_metric,
        okf_score=okf_score,
        okf_hits=okf_debug,
        okf_context=okf_context,
        normalized=normalized,
        rules_confidence=rules_conf,
    )

    intent = refine_intent(normalized, dashboard, intent)
    debug["routing_mode"] = "okf_catalog_arbitration"
    if intent != debug.get("arbitration_winner"):
        debug["coherence_corrected_from"] = debug.get("arbitration_winner")
        debug["intent_after_coherence"] = intent

    return intent, source, debug
