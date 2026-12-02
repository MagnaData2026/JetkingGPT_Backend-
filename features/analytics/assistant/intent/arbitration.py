"""
Metric arbitration — merge rules, OKF RAG, catalog, and LLM votes into one final metric.

Flow:
  rules vote + OKF RAG vote + catalog vote (+ catalog LLM vote) → weighted winner
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from features.analytics.catalog.catalog import get_metric
from features.analytics.catalog.router import _anti_penalty, gather_catalog_votes
from features.analytics.assistant.intent.arbitration_config import (
    AGREEMENT_BOOST,
    RULES_OVERRIDE_MAX_CONFIDENCE,
    SOURCE_WEIGHTS,
)


@dataclass(frozen=True)
class MetricVote:
    metric_id: str
    score: float
    source: str
    weight: float


# Source weights — from arbitration_config (tuned on golden questions)
_SOURCE_WEIGHTS = SOURCE_WEIGHTS


def _rules_confidence(intent: str, question: str, dashboard: str) -> float:
    """Heuristic confidence for a rules match (some rule paths are overly broad)."""
    q = question.lower()
    if intent == "unknown":
        return 0.0

    # High-confidence structural paths only (KPI metrics route via OKF + catalog)
    high = {
        "branch_specific", "branch_collection_compare",
        "avg_collection_per_transaction", "collection_payment_types",
        "enquiry_status",
        "collection_this_month", "enrollment_this_month",
        "collection_centre_wise",
        "yoy_collection", "student_monthly_comparison",
        "collection_monthly", "marketing_monthly_leads",
    }
    if intent == "enrollment_this_month":
        if "enquir" in q or "lead" in q:
            return 0.22
        return 0.88

    # Every branch-wise ranking metric (branch_wise_dropout, _collection,
    # _recovered, marketing_branch_leads, ...) is registered once in
    # branch_wise.REGISTRY — a new entry there is automatically high-
    # confidence here too, instead of needing a second manual listing that
    # can silently drift out of sync (a new metric would otherwise lose
    # arbitration to a catalog/OKF lexical match every time).
    from features.analytics.core.branch_wise import REGISTRY as _branch_wise_registry

    if intent in ("branch_wise_enrollment", "branch_wise_collection") and (
        "dropout" in q or ("pending" in q and "payment" in q)
    ):
        return 0.30

    if intent in high or intent in _branch_wise_registry:
        return 0.92

    # Broad KPI fallbacks — easy to misroute
    if intent == "collection_kpi":
        if any(w in q for w in ("compare", "vs", "branch", "centre", "center", "per transaction")):
            return 0.35
        return 0.72
    if intent == "student_kpi":
        if any(w in q for w in ("branch", "top", "compare", "collection", "revenue")):
            return 0.40
        if "active" in q and "student" in q:
            return 0.32
        if "new" in q and "student" in q:
            return 0.35
        return 0.70
    if intent == "avg_revenue_student":
        if "per transaction" in q or "per txn" in q or "per payment" in q:
            return 0.28
        if "this month" in q:
            return 0.25
        if "per student" in q or "average revenue" in q:
            return 0.88
        return 0.55

    return 0.78


def _penalize_anti_patterns(metric_id: str, question: str) -> float:
    """Return multiplier 0..1 — lower when question hits metric not_for patterns."""
    spec = get_metric(metric_id)
    if not spec:
        return 1.0
    pen = _anti_penalty(question, spec)
    if pen >= 0.30:
        return 0.35
    if pen >= 0.15:
        return 0.60
    return 1.0


def _aggregate_votes(votes: list[MetricVote], question: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    for v in votes:
        if not v.metric_id or v.metric_id == "unknown":
            continue
        contrib = v.weight * v.score * _penalize_anti_patterns(v.metric_id, question)
        totals[v.metric_id] = totals.get(v.metric_id, 0.0) + contrib
    return totals


def _agreement_boost(
    totals: dict[str, float],
    okf_metric: str | None,
    catalog_top: str | None,
    catalog_llm: str | None,
) -> dict[str, float]:
    """Boost metrics when multiple independent sources agree."""
    out = dict(totals)
    agree_sets = []
    if okf_metric and catalog_top and okf_metric == catalog_top:
        agree_sets.append(okf_metric)
    if catalog_llm and catalog_llm == okf_metric:
        agree_sets.append(catalog_llm)
    if catalog_llm and catalog_llm == catalog_top:
        agree_sets.append(catalog_llm)
    for mid in set(agree_sets):
        if mid in out:
            out[mid] += AGREEMENT_BOOST
    return out


def arbitrate_metric(
    *,
    rules_intent: str,
    rules_source: str,
    question: str,
    dashboard: str,
    bedrock: Any,
    okf_metric: str | None,
    okf_score: float,
    okf_hits: list[dict],
    okf_context: str,
    normalized: str,
    rules_confidence: float | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """
    Select final metric_id from all signals.
    Returns (intent, source, debug).
    """
    votes: list[MetricVote] = []
    debug: dict[str, Any] = {
        "okf_hits": okf_hits,
        "okf_suggested_metric": okf_metric,
        "okf_context": okf_context,
    }

    if rules_intent != "unknown":
        rc = rules_confidence if rules_confidence is not None else _rules_confidence(
            rules_intent, question, dashboard,
        )
        votes.append(MetricVote(rules_intent, rc, "rules", _SOURCE_WEIGHTS["rules"]))
        debug["rules_confidence"] = round(rc, 3)
    else:
        rc = 0.0

    if okf_metric:
        votes.append(
            MetricVote(okf_metric, max(okf_score, 0.01), "okf_rag", _SOURCE_WEIGHTS["okf_rag"])
        )
        debug["okf_score"] = round(okf_score, 3)

    skip_llm = rules_intent != "unknown" and rc >= 0.88
    lexical_only = rc >= 0.85
    catalog = gather_catalog_votes(
        question, dashboard, bedrock, normalized=normalized, okf_context=okf_context,
        skip_llm=skip_llm, lexical_only=lexical_only,
        rules_intent=rules_intent, rules_confidence=rc,
    )
    debug["catalog_candidates"] = catalog["candidates"]
    if catalog["top_metric"] != "unknown":
        votes.append(
            MetricVote(
                catalog["top_metric"],
                catalog["top_score"],
                "catalog_lexical",
                _SOURCE_WEIGHTS["catalog_lexical"],
            )
        )
    if catalog.get("llm_pick") and catalog["llm_pick"] != "unknown":
        votes.append(
            MetricVote(
                catalog["llm_pick"],
                0.90,
                "catalog_llm",
                _SOURCE_WEIGHTS["catalog_llm"],
            )
        )
        debug["catalog_llm_pick"] = catalog["llm_pick"]

    debug["arbitration_votes"] = [
        {"metric_id": v.metric_id, "score": round(v.score, 3), "source": v.source, "weight": v.weight}
        for v in votes
    ]

    totals = _aggregate_votes(votes, question)
    totals = _agreement_boost(
        totals,
        okf_metric,
        catalog.get("top_metric"),
        catalog.get("llm_pick"),
    )
    debug["arbitration_totals"] = {k: round(v, 3) for k, v in sorted(totals.items(), key=lambda x: -x[1])}

    if not totals:
        from features.analytics.api.chat import _classify_intent_llm

        llm_intent, _ = _classify_intent_llm(bedrock, normalized, dashboard)
        if llm_intent != "unknown":
            debug["arbitration_winner"] = llm_intent
            debug["arbitration_reason"] = "llm_fallback_no_votes"
            return llm_intent, "llm", debug
        debug["arbitration_winner"] = "unknown"
        return "unknown", "arbitration", debug

    winner = max(totals, key=totals.get)
    win_score = totals[winner]

    # Rules unknown → prefer catalog only when it beats the current weighted winner
    if rules_intent == "unknown":
        cat_id = catalog.get("top_metric")
        cat_sc = float(catalog.get("top_score") or 0)
        if (
            cat_id and cat_id != "unknown" and cat_sc >= 0.70
            and cat_id in totals
            and totals[cat_id] > win_score
        ):
            winner = cat_id
            win_score = totals[winner]
        elif (
            okf_metric
            and okf_metric in totals
            and cat_id
            and cat_id in totals
            and cat_sc >= 0.72
            and totals.get(cat_id, 0) > totals.get(okf_metric, 0) * 1.08
            and totals[cat_id] > win_score
        ):
            winner = cat_id
            win_score = totals[winner]

    # Resolve winning source (highest weighted contribution for winner)
    win_sources = [v.source for v in votes if v.metric_id == winner]
    if "catalog_llm" in win_sources:
        source = "catalog_llm"
    elif "okf_rag" in win_sources and winner == okf_metric and (
        rules_intent == "unknown" or totals.get(winner, 0) > totals.get(rules_intent, 0) * 1.05
    ):
        source = "okf_rag"
    elif "catalog_lexical" in win_sources:
        source = "catalog_lexical"
    elif "rules" in win_sources and winner == rules_intent:
        source = "rules"
    else:
        source = "arbitration"

    # OKF + catalog override weak rules when they strongly agree on a different metric
    if (
        rules_intent not in ("unknown", winner)
        and okf_metric == winner
        and catalog.get("top_metric") == winner
        and _rules_confidence(rules_intent, question, dashboard) < RULES_OVERRIDE_MAX_CONFIDENCE
    ):
        source = "arbitration_okf_catalog"

    debug["arbitration_winner"] = winner
    debug["arbitration_score"] = round(win_score, 3)
    debug["arbitration_reason"] = (
        f"{source} selected {winner} (score={win_score:.3f})"
    )

    return winner, source, debug
