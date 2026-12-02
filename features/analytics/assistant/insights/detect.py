"""
Detect dashboard-level meta questions — "summarize this dashboard", "key insights",
"best/worst performing", "what changed vs previous period", etc.

These don't map to a single catalog metric_id, so they're routed to a separate
handler (assistant.insights.summary) before catalog/OKF metric arbitration ever
runs — the same way detail-record questions bypass KPI routing today.

Patterns are phrase-anchored (not bare words like "trend"/"improved") so this
never collides with a specific-metric question like "monthly collection trend".
"""
from __future__ import annotations

import re

_INSIGHT_PATTERNS: tuple[str, ...] = (
    r"\bsummar(?:ize|ise)\b",
    r"\boverview\s+of\b",
    r"\bkey insights?\b",
    r"\bexecutive summary\b",
    r"\bmain kpis?\b",
    r"\b(?:most\s+)?important numbers\b",
    r"\bbest[- ]performing\b",
    r"\bworst[- ]performing\b",
    r"\bneeds? improvement\b",
    r"\bconcerning trends?\b",
    r"\bwhat has improved\b",
    r"\bwhat has declined\b",
    r"\bwhat should management\b",
    r"\bmajor trends? visible\b",
    r"\bunusual values?\b",
    r"\banomal(?:y|ies)\b",
    r"\bwhich branch is performing\b",
    r"\bwhich branch needs\b",
    r"\bcompare the (?:major|main) metrics\b",
    r"\bwhat changed\b",
    r"\bwhat recommendations\b",
    r"\brecommendations? can you give\b",
    r"\bin simple language\b",
    r"\bexplain (?:this|the) dashboard\b",
)
_INSIGHT_RE = re.compile("|".join(_INSIGHT_PATTERNS), re.I)


def is_dashboard_insight_question(question: str) -> bool:
    q = (question or "").strip()
    if not q:
        return False
    return bool(_INSIGHT_RE.search(q))


_COMPARISON_RE = re.compile(
    r"\bwhat changed\b|\bcompared (?:with|to) the previous\b|\bvs\.?\s*previous period\b|"
    r"\bwhat has improved\b|\bwhat has declined\b|\bprevious period\b",
    re.I,
)
_BRANCH_WISE_RE = re.compile(r"\bbranch[- ]wise\b|\bfor the selected branch", re.I)
_MONTH_WISE_RE = re.compile(r"\bmonth[- ]wise\b|\bfor the selected months?\b", re.I)


def detect_insight_mode(question: str) -> str:
    """One of: 'comparison', 'branch_wise', 'month_wise', 'overview'."""
    q = question or ""
    if _COMPARISON_RE.search(q):
        return "comparison"
    if _BRANCH_WISE_RE.search(q):
        return "branch_wise"
    if _MONTH_WISE_RE.search(q):
        return "month_wise"
    return "overview"
