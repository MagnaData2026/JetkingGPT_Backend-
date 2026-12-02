"""
Two-metric comparison / conceptual-difference answers — e.g. "difference
between total students and net active students", "compare student count with
centre capacity", "new versus previous students branch-wise".

Same trust model as assistant.insights.summary: never let the LLM invent
numbers. Both metrics are resolved and executed through the existing verified
path (execute_metric — the same one single-KPI questions already use), the
LLM is handed only the resulting real values, and a number-matching guardrail
checks its answer before it's returned (falling back to a deterministic,
100%-accurate plain-text summary if the LLM states an unverifiable number).
"""
from __future__ import annotations

import json
import logging
import re
from decimal import Decimal
from typing import Any

from features.analytics.catalog.catalog import get_metric
from features.analytics.catalog.router import _rank_candidates

_MIN_MATCH_SCORE = 0.30

_BRANCH_ROW_FETCHERS = {
    "new_students": "get_branch_enrollment_rows",
    "branch_wise_enrollment": "get_branch_enrollment_rows",
    "dropout_baddebt": "get_branch_dropout_rows",
    "branch_wise_dropout": "get_branch_dropout_rows",
    "avg_revenue_student": "get_branch_avg_revenue_rows",
    "branch_wise_avg_revenue": "get_branch_avg_revenue_rows",
    "batch_capacity": "get_branch_batch_capacity_rows",
    "branch_wise_capacity": "get_branch_batch_capacity_rows",
}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, Decimal)) and not isinstance(v, bool)


def _resolve_metric(segment: str, dashboard: str) -> tuple[str, str] | None:
    """Best-matching (metric_id, title) for a free-text segment, or None below threshold."""
    ranked = _rank_candidates(segment, dashboard, None, lexical_only=True)
    if not ranked:
        return None
    spec, score = ranked[0]
    if score < _MIN_MATCH_SCORE:
        return None
    return spec.id, spec.title


def _first_row_values(rows: list[dict]) -> dict:
    if not rows:
        return {}
    return {k: v for k, v in rows[0].items() if _is_number(v)}


def _branch_rows_for(metric_id: str, branch_ids: list[int] | None, months: list[str] | None) -> list[dict] | None:
    fn_name = _BRANCH_ROW_FETCHERS.get(metric_id)
    if not fn_name:
        return None
    from features.analytics.core import assistant_queries

    fn = getattr(assistant_queries, fn_name, None)
    if not fn:
        return None
    try:
        if metric_id in ("batch_capacity", "branch_wise_capacity"):
            return fn(branch_ids)
        return fn(branch_ids, months)
    except Exception as exc:
        logging.warning("Branch-wise fetch failed for %s: %s", metric_id, exc)
        return None


_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
_PERIOD_CONTEXT_RE = re.compile(
    r"(?:last|past|previous|prior)\s+\d[\d,]*\s*(?:day|week|month|quarter|year)s?\b"
    r"|\d[\d,]*\s*(?:day|week|month|quarter|year)s?\s+(?:ago|period)\b",
    re.I,
)


def _collect_allowed_numbers(node: Any, out: set[str] | None = None) -> set[str]:
    if out is None:
        out = set()
    if _is_number(node):
        out.add(str(round(float(node), 2)))
        out.add(str(int(round(float(node)))))
    elif isinstance(node, dict):
        for v in node.values():
            _collect_allowed_numbers(v, out)
    elif isinstance(node, list):
        for v in node:
            _collect_allowed_numbers(v, out)
    elif isinstance(node, str):
        out.update(_NUM_RE.findall(node))
    return out


def _unverified_numbers(answer: str, allowed: set[str]) -> list[str]:
    allowed_abs: set[float] = set()
    for a in allowed:
        try:
            allowed_abs.add(abs(float(a)))
        except ValueError:
            continue

    period_spans = [m.span() for m in _PERIOD_CONTEXT_RE.finditer(answer)]

    def _in_period_phrase(start: int, end: int) -> bool:
        return any(ps <= start and end <= pe for ps, pe in period_spans)

    suspects: list[str] = []
    for m in _NUM_RE.finditer(answer):
        raw = m.group()
        if _in_period_phrase(*m.span()):
            continue
        cleaned = raw.replace(",", "")
        try:
            val = abs(float(cleaned))
        except ValueError:
            continue
        if val < 10:
            continue
        if round(val, 2) in allowed_abs or round(val) in allowed_abs:
            continue
        if any(a and abs(a - val) / a < 0.01 for a in allowed_abs):
            continue
        suspects.append(raw)
    return suspects


_COMPARE_SYSTEM_PROMPT = """\
You are a data analyst assistant for a Jetking analytics dashboard.
The user asked a question comparing two specific metrics. You are given a JSON \
object with real, verified values for BOTH metrics — nothing else. Answer using \
ONLY the numbers in this JSON. Do not invent, estimate, or infer any number not \
present. Briefly state what each metric means (using its "definition" field) \
and give their real values side by side.

SCOPE RULE — stick to the factual comparison the question asked for. Do not add \
speculative commentary, business advice, or interpretation of what the numbers \
"suggest" or "imply" unless the question explicitly asks for that (e.g. "what \
does this mean" or "should we be concerned"). State the facts and the \
difference/relationship between them; stop there.

Never rescale any number for any reason, regardless of what the field name does \
or doesn't say — copy each one exactly as given. Fields relating to money \
(collection, revenue, amount, fee, dues, or anything ending in _lakhs) are \
Rupees in lakhs (display as "Rs X L"); counts and percentages are plain numbers.

If a metric's JSON includes "branch_breakdown", use it for any branch-wise part \
of the question. If "branch_breakdown" is missing for a metric the user asked to \
break down by branch, say plainly that a branch-wise breakdown isn't available \
for that particular metric — do not invent one.

If the question asks for a "difference" or otherwise implies subtracting the two \
values, use the pre-computed value(s) in the "derived" field rather than doing \
your own arithmetic — this keeps your answer's numbers verifiable.

Data:
{data_json}
"""


def _fallback_text(summary: dict[str, Any]) -> str:
    a, b = summary["metric_a"], summary["metric_b"]
    lines = [f"## {a['title']} vs {b['title']}", ""]
    for m in (a, b):
        lines.append(f"**{m['title']}**")
        for k, v in m["value"].items():
            lines.append(f"- {k.replace('_', ' ').title()}: {v}")
        if m.get("branch_breakdown"):
            lines.append(f"- (branch-wise data available for {len(m['branch_breakdown'])} branches)")
        lines.append("")
    return "\n".join(lines)


def run_metric_compare(
    question: str,
    dashboard: str,
    eff_filters: Any,
    bedrock: Any,
    debug: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Returns an answer dict, or None if this isn't a resolvable two-metric
    comparison — the caller should fall through to normal single-metric
    routing unchanged.
    """
    from features.analytics.assistant.compare.detect import (
        detect_metric_compare_segments,
        wants_branch_wise,
    )
    import features.analytics.core.db as analytics_db
    from features.analytics.assistant.semantic.sql_builder import execute_metric

    segments = detect_metric_compare_segments(question)
    if not segments:
        return None
    seg_a, seg_b = segments

    # "Compare collection of Balasore and Wakad" names two real BRANCHES, not
    # two metrics — that's the existing branch_collection_compare feature.
    if len(analytics_db.find_centers_in_question(question)) >= 2:
        return None

    resolved_a = _resolve_metric(seg_a, dashboard)
    resolved_b = _resolve_metric(seg_b, dashboard)
    if not resolved_a or not resolved_b or resolved_a[0] == resolved_b[0]:
        return None

    metric_a_id, metric_a_title = resolved_a
    metric_b_id, metric_b_title = resolved_b

    branch_ids = eff_filters.branches or None
    months = eff_filters.months
    branch_wise = wants_branch_wise(question)

    def _build_metric_payload(metric_id: str, title: str) -> dict:
        spec = get_metric(metric_id)
        result = execute_metric(
            intent=metric_id,
            normalized=question.lower(),
            raw_question=question,
            dashboard=dashboard,
            eff_filters=eff_filters,
            bedrock=bedrock,
            branch_ids=branch_ids,
            months=months,
            period_label=eff_filters.period_label,
        )
        payload = {
            "metric_id": metric_id,
            "title": title,
            "definition": spec.description if spec else title,
            "value": _first_row_values(result.rows),
        }
        if branch_wise:
            rows = _branch_rows_for(metric_id, branch_ids, months)
            if rows:
                payload["branch_breakdown"] = rows[:15]
        return payload

    try:
        payload_a = _build_metric_payload(metric_a_id, metric_a_title)
        payload_b = _build_metric_payload(metric_b_id, metric_b_title)
    except Exception as exc:
        logging.warning("metric_compare execution failed: %s", exc)
        return None

    if not payload_a["value"] and not payload_b["value"]:
        return None

    debug["intent"] = "metric_compare"
    debug["intent_source"] = "rules"
    debug["routing_mode"] = "metric_compare"
    debug["compare_metrics"] = [metric_a_id, metric_b_id]

    summary = {
        "dashboard": dashboard,
        "period": eff_filters.period_label,
        "metric_a": payload_a,
        "metric_b": payload_b,
    }
    # A "difference between X and Y" question naturally invites the LLM to
    # subtract the two real values — that's correct arithmetic, not a made-up
    # number, so pre-compute it and include it as legitimate derived data
    # (rather than have the guardrail wrongly flag valid subtraction/sum).
    derived: dict[str, float] = {}
    for ka, va in payload_a["value"].items():
        for kb, vb in payload_b["value"].items():
            if _is_number(va) and _is_number(vb):
                fa, fb = float(va), float(vb)
                derived[f"{ka}_minus_{kb}"] = round(fa - fb, 2)
                derived[f"{ka}_plus_{kb}"] = round(fa + fb, 2)
    if derived:
        summary["derived"] = derived
    debug["compare_summary"] = summary

    if not bedrock or not hasattr(bedrock, "converse"):
        return {"answer": _fallback_text(summary), "debug": debug}

    prompt = _COMPARE_SYSTEM_PROMPT.format(data_json=json.dumps(summary, default=str, indent=2))
    try:
        from main import _extract_text

        result = bedrock.converse(
            [{"role": "user", "content": [{"text": question}]}],
            system=prompt,
        )
        answer = _extract_text(result).strip()
    except Exception as exc:
        logging.warning("metric_compare LLM call failed: %s", exc)
        answer = ""

    if not answer:
        answer = _fallback_text(summary)
        debug["compare_llm_fallback"] = True
    else:
        allowed = _collect_allowed_numbers(summary)
        unverified = _unverified_numbers(answer, allowed)
        debug["compare_unverified_numbers"] = unverified
        debug["compare_verified"] = not unverified
        if unverified:
            answer = _fallback_text(summary)
            debug["compare_guardrail_fallback"] = True

    return {"answer": answer, "debug": debug}
