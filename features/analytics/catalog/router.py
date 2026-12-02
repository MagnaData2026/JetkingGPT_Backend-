"""
Semantic metric router — retrieve candidates from catalog, LLM picks metric_id only.

Flow:
  question → lexical (+ optional embedding) retrieval → top-K catalog entries
  → LLM selects metric_id (intent only, no SQL) → backend runs verified loader/SQL
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from features.analytics.catalog.catalog import MetricSpec, metric_search_text, metrics_for_dashboard

_CACHE_FILE = Path(__file__).resolve().parent / "metric_embeddings_cache.json"
_TOP_K = 8
_LEXICAL_MIN = 0.32
_LEXICAL_GAP = 0.14
_EMBED_WEIGHT = 0.45

_CATALOG_PICK_SYSTEM = """\
You route Jetking analytics questions to exactly ONE metric from the candidate list.
Return JSON only: {"metric_id": "<id>"}

Rules:
- Pick the metric that best answers the question — not the closest keyword match.
- pending payment + dropouts + top branch → branch_wise_dropout (NOT enrollment).
- enrolled leads count → marketing_enrolled_kpi (NOT total_enquiries or new_students).
- enquiry/leads by status name → enquiry_status (NOT total_enquiries).
- top courses by enrollment → course_enrollment (NOT course_top_revenue).
- payment types list → collection_payment_types.
- avg revenue per student by branch → branch_wise_avg_revenue.
- If no candidate fits, return {"metric_id": "unknown"}.
"""


@dataclass
class RouteResult:
    metric_id: str
    source: str
    confidence: float
    candidates: list[tuple[str, float]]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _phrase_bonus(question: str, spec: MetricSpec) -> float:
    q = question.lower()
    bonus = 0.0
    for phrase in spec.phrases:
        p = phrase.lower().strip()
        if not p:
            continue
        if p in q:
            bonus += 0.35
        elif all(w in q for w in p.split() if len(w) > 2):
            bonus += 0.12
    return min(bonus, 0.5)


def _keyword_bonus(question: str, spec: MetricSpec) -> float:
    if not spec.keywords:
        return 0.0
    q = question.lower()
    hits = sum(1 for kw in spec.keywords if kw.lower() in q)
    return min(0.25, hits * 0.08)


def _anti_penalty(question: str, spec: MetricSpec) -> float:
    if not spec.not_for:
        return 0.0
    q = question.lower()
    pen = 0.0
    for bad in spec.not_for:
        if bad.lower() in q:
            pen += 0.30
    return min(pen, 0.70)


def _dashboard_bonus(dashboard: str, spec: MetricSpec) -> float:
    """
    Tie-breaker only — must never be large enough alone to outrank a metric with
    real textual/keyword relevance from a different dashboard (e.g. an explicit
    "collection" question asked while the Student tab happens to be active).
    """
    dash = (dashboard or "all").lower().replace("_", "-")
    if dash in ("", "all") or not spec.dashboards:
        return 0.0
    # Tab-exclusive metrics get a nudge on their dashboard (e.g. BEP tab → bep_kpi)
    if dash in spec.dashboards:
        bonus = 0.16
        if len(spec.dashboards) == 1:
            bonus += 0.03
        return bonus
    if "all" in spec.dashboards:
        return 0.02
    return -0.06


def _sort_rank_key(question: str, dashboard: str, spec: MetricSpec, score: float) -> tuple:
    """Tie-break equal lexical scores: phrase match, tab-exclusive metric, priority."""
    q = question.lower().strip()
    phrase_rank = 0.0
    for phrase in spec.phrases:
        p = phrase.lower().strip()
        if p == q:
            phrase_rank = max(phrase_rank, 1.0)
        elif p in q:
            phrase_rank = max(phrase_rank, 0.75)
    dash = (dashboard or "all").lower().replace("_", "-")
    exclusive = 1 if spec.dashboards and dash in spec.dashboards and len(spec.dashboards) == 1 else 0
    return (round(score, 4), phrase_rank, exclusive, spec.priority)


def _lexical_score(question: str, spec: MetricSpec, dashboard: str) -> float:
    q_tokens = _tokenize(question)
    if not q_tokens:
        return 0.0
    doc = metric_search_text(spec)
    d_tokens = _tokenize(doc)
    if not d_tokens:
        return 0.0
    overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
    score = overlap * 0.55
    score += _phrase_bonus(question, spec)
    score += _keyword_bonus(question, spec)
    score += _dashboard_bonus(dashboard, spec)
    score += spec.priority * 0.002
    score -= _anti_penalty(question, spec)
    return max(0.0, min(score, 1.0))


class _MetricEmbedIndex:
    def __init__(self):
        self._vectors: dict[str, list[float]] = {}
        self._load_cache()

    def _load_cache(self):
        if not _CACHE_FILE.exists():
            return
        try:
            with open(_CACHE_FILE, encoding="utf-8") as f:
                data = json.load(f)
            self._vectors = {k: v for k, v in (data.get("vectors") or {}).items()}
        except Exception as exc:
            logging.warning("Metric embed cache load failed: %s", exc)

    def _save_cache(self):
        try:
            with open(_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump({"vectors": self._vectors}, f)
        except Exception as exc:
            logging.warning("Metric embed cache save failed: %s", exc)

    def _embed(self, bedrock, text: str) -> list[float] | None:
        if not bedrock or not hasattr(bedrock, "get_embedding"):
            return None
        try:
            return bedrock.get_embedding(text[:8000], input_type="passage")
        except Exception as exc:
            logging.debug("Metric embedding failed: %s", exc)
            return None

    def score_with_qvec(self, q_vec: list[float] | None, spec: MetricSpec) -> float:
        if not q_vec:
            return 0.0
        vec = self._vectors.get(spec.id)
        if not vec:
            return 0.0
        return _cosine(q_vec, vec)

    def score(self, bedrock, question: str, spec: MetricSpec) -> float:
        q_vec = self._embed(bedrock, question)
        return self.score_with_qvec(q_vec, spec)


_embed_index = _MetricEmbedIndex()


def _rank_candidates(
    question: str,
    dashboard: str,
    bedrock: Any,
    *,
    lexical_only: bool = False,
) -> list[tuple[MetricSpec, float]]:
    pool = metrics_for_dashboard(dashboard)
    ranked: list[tuple[MetricSpec, float]] = []
    q_vec = None
    if bedrock and not lexical_only and hasattr(bedrock, "get_embedding"):
        q_vec = _embed_index._embed(bedrock, question)

    for spec in pool:
        lex = _lexical_score(question, spec, dashboard)
        emb = _embed_index.score_with_qvec(q_vec, spec) if q_vec else 0.0
        combined = lex * (1.0 - _EMBED_WEIGHT) + emb * _EMBED_WEIGHT if emb else lex
        ranked.append((spec, combined))
    ranked.sort(
        key=lambda x: _sort_rank_key(question, dashboard, x[0], x[1]),
        reverse=True,
    )
    return ranked


def _format_candidates_for_llm(ranked: list[tuple[MetricSpec, float]]) -> str:
    lines = []
    for spec, score in ranked[:_TOP_K]:
        lines.append(
            f"- {spec.id}: {spec.title}. {spec.description} (score={score:.2f})"
        )
    return "\n".join(lines)


def _llm_pick_metric(
    bedrock,
    question: str,
    dashboard: str,
    ranked: list[tuple[MetricSpec, float]],
    okf_context: str | None = None,
) -> str | None:
    if not bedrock or not hasattr(bedrock, "converse"):
        return None
    candidates = _format_candidates_for_llm(ranked)
    okf_block = f"\n\n{okf_context}\n" if okf_context else ""
    user_text = (
        f"Active dashboard tab: {dashboard}\n"
        f"Question: {question}\n\n"
        f"Candidates:\n{candidates}"
        f"{okf_block}\n\n"
        "Return JSON only."
    )
    try:
        from main import _extract_text, _parse_json_response

        result = bedrock.converse(
            [{"role": "user", "content": [{"text": user_text}]}],
            system=_CATALOG_PICK_SYSTEM,
        )
        raw = _extract_text(result).strip()
        parsed = _parse_json_response(raw)
        mid = (parsed.get("metric_id") or "unknown").strip().lower()
        return mid
    except Exception as exc:
        logging.warning("Catalog LLM pick failed: %s", exc)
        return None


def gather_catalog_votes(
    question: str,
    dashboard: str,
    bedrock: Any = None,
    *,
    normalized: str | None = None,
    okf_context: str | None = None,
    force_llm: bool = False,
    skip_llm: bool = False,
    lexical_only: bool = False,
    rules_intent: str | None = None,
    rules_confidence: float = 0.0,
) -> dict[str, Any]:
    """
    Return catalog lexical ranking and optional LLM pick — no final routing decision.
    Used by the arbitration layer.
    """
    q = normalized or question
    ranked = _rank_candidates(q, dashboard, bedrock, lexical_only=lexical_only)
    if not ranked:
        return {
            "top_metric": "unknown",
            "top_score": 0.0,
            "candidates": [],
            "llm_pick": None,
        }

    top_spec, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    candidates = [(s.id, round(sc, 3)) for s, sc in ranked[:_TOP_K]]

    llm_pick = None
    rules_agrees = (
        rules_intent
        and rules_intent != "unknown"
        and rules_intent == top_spec.id
        and rules_confidence >= 0.75
    )
    call_llm = (
        not skip_llm
        and not rules_agrees
        and (force_llm or top_score < _LEXICAL_MIN or (top_score - second_score) < _LEXICAL_GAP)
    )
    if call_llm and bedrock:
        llm_pick = _llm_pick_metric(bedrock, question, dashboard, ranked, okf_context=okf_context)
        if llm_pick == "unknown":
            llm_pick = None

    return {
        "top_metric": top_spec.id,
        "top_score": top_score,
        "candidates": candidates,
        "llm_pick": llm_pick,
    }


def route_question(
    question: str,
    dashboard: str,
    bedrock: Any = None,
    *,
    normalized: str | None = None,
    okf_context: str | None = None,
) -> RouteResult:
    """
    Select metric_id from catalog. LLM chooses among top candidates; never generates SQL.
    """
    q = normalized or question
    gathered = gather_catalog_votes(
        question, dashboard, bedrock, normalized=q, okf_context=okf_context,
    )
    if gathered["top_metric"] == "unknown":
        return RouteResult("unknown", "catalog", 0.0, [])

    if gathered["llm_pick"]:
        pick_scores = dict(gathered["candidates"])
        conf = pick_scores.get(gathered["llm_pick"], gathered["top_score"])
        return RouteResult(
            gathered["llm_pick"], "catalog_llm", conf, gathered["candidates"],
        )

    if gathered["top_score"] >= _LEXICAL_MIN:
        return RouteResult(
            gathered["top_metric"], "catalog_lexical", gathered["top_score"], gathered["candidates"],
        )

    return RouteResult("unknown", "catalog", gathered["top_score"], gathered["candidates"])


def catalog_coherence_intent(
    question: str,
    dashboard: str,
    current_intent: str,
) -> str | None:
    """
    Strong catalog lexical match for coherence — any dashboard metric, any phrasing
  that matches catalog phrases/keywords/not_for rules.
    """
    from features.analytics.catalog.catalog import get_metric

    ranked = _rank_candidates(question, dashboard, None, lexical_only=True)
    if not ranked:
        return None

    top_spec, top_score = ranked[0]
    if top_spec.id == current_intent:
        return None

    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    gap = top_score - second_score
    q = question.lower().strip()

    phrase_match = any(
        p.lower().strip() in q and len(p.strip()) >= 6
        for p in top_spec.phrases
    )
    exact_phrase = any(p.lower().strip() == q for p in top_spec.phrases)

    current_spec = get_metric(current_intent)
    current_score = _lexical_score(question, current_spec, dashboard) if current_spec else 0.0

    if exact_phrase:
        return top_spec.id
    if phrase_match and top_score >= 0.36:
        return top_spec.id
    if top_score >= 0.52 and gap >= 0.07:
        return top_spec.id
    if top_score >= current_score + 0.11 and top_score >= 0.40:
        return top_spec.id
    return None
