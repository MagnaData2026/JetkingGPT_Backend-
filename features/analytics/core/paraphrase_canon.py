"""
Light question normalization for routing — typos and structural time/branch phrasing only.

Metric KPI paraphrases are handled by OKF + catalog (not rewritten here).
"""
from __future__ import annotations

import re

# Structural phrasing only — does not remap KPI metrics
_GLOBAL_RULES: tuple[tuple[str, str], ...] = (
    (r"\bcollection\s+by\s+(?:branch|center|centre)\b", "collection centre wise"),
    (r"\b(?:branch|center|centre)\s+wise\s+collection\b", "collection centre wise"),
    (r"\bleads?\s+by\s+(?:branch|center|centre)\b", "leads by branch"),
    (r"\bthis\s+month(?:'s)?\s+collections?\b", "collection this month"),
    (r"\bcollections?\s+this\s+month\b", "collection this month"),
    (r"\blumpsum\s+vs\s+emi\b", "fee structure lumpsum vs emi"),
    (r"\bemi\s+vs\s+lumpsum\b", "fee structure lumpsum vs emi"),
)

_DASHBOARD_RULES: dict[str, tuple[tuple[str, str], ...]] = {
    "collection": (
        (r"\bmonthly\s+collection\s+trend\b", "monthly collection trend"),
        (r"\btotal\s+revenue\b", "total collection"),
        (r"\bcollection\s+for\s+last\s+12\s+months?\b", "total collection last 12 months"),
    ),
    "marketing": (
        (r"\bmonthly\s+leads?\s+trend\b", "monthly leads trend"),
        (r"\benquir(?:y|ies)\s+by\s+status\b", "show enquiry count by status name"),
    ),
    "student": (
        (r"\btop\s+performing\s+(?:branch|center|centre)\b", "top performing branch"),
        (r"\bhow many enrollments?\b", "how many new students"),
    ),
}


def _apply_rules(text: str, rules: tuple[tuple[str, str], ...]) -> str:
    for pat, repl in rules:
        text = re.sub(pat, repl, text, flags=re.I)
    return text


def canonicalize_question(question: str, dashboard: str = "all") -> str:
    """Light structural canonicalization (input should already be normalized)."""
    if not question:
        return question
    text = question.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = _apply_rules(text, _GLOBAL_RULES)

    dash = (dashboard or "all").lower().replace("_", "-")
    dash_rules = _DASHBOARD_RULES.get(dash, ())
    if dash_rules:
        text = _apply_rules(text, dash_rules)

    return re.sub(r"\s+", " ", text).strip()
