"""
Detect "compare/explain two named metrics" questions — e.g. "difference between
total students and net active students", "compare student count with centre
capacity", "new versus previous students branch-wise".

These don't map to a single catalog metric_id either (same class of gap as
dashboard-insight questions), so they're routed to their own handler before
single-metric KPI arbitration runs. Detection here only extracts the two raw
text segments being compared — resolving them to real, distinct metrics (and
bailing out if they're not) is assistant.compare.compare's job.
"""
from __future__ import annotations

import re

_DIFF_RE = re.compile(r"\b(?:difference|different)\s+between\s+(.+?)\s+and\s+(.+?)[\?\.]?\s*$", re.I)
_COMPARE_RE = re.compile(r"\bcompare\s+(.+?)\s+(?:with|to|and)\s+(.+?)[\?\.]?\s*$", re.I)
_HOW_DIFF_RE = re.compile(r"\bhow\s+is\s+(.+?)\s+different\s+from\s+(.+?)[\?\.]?\s*$", re.I)
# "new versus previous students" — a shared trailing noun applies to both sides.
_VS_NOUN_RE = re.compile(
    r"\b(\w+)\s+(?:versus|vs\.?)\s+(\w+)\s+(students?|leads?|collections?|revenue|enquiries|enrollments?)\b",
    re.I,
)
_VS_RE = re.compile(r"\b(.+?)\s+(?:versus|vs\.?)\s+(.+?)[\?\.]?\s*$", re.I)

_BRANCH_WISE_RE = re.compile(r"\bbranch[- ]wise\b|\bby branch\b|\bper branch\b", re.I)


def detect_metric_compare_segments(question: str) -> tuple[str, str] | None:
    """Two free-text segments naming the things being compared, or None."""
    q = (question or "").strip()
    if not q:
        return None
    for pat in (_DIFF_RE, _COMPARE_RE, _HOW_DIFF_RE):
        m = pat.search(q)
        if m:
            return m.group(1).strip(), m.group(2).strip()
    m = _VS_NOUN_RE.search(q)
    if m:
        noun = m.group(3)
        return f"{m.group(1)} {noun}", f"{m.group(2)} {noun}"
    m = _VS_RE.search(q)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None


def wants_branch_wise(question: str) -> bool:
    return bool(_BRANCH_WISE_RE.search(question or ""))
