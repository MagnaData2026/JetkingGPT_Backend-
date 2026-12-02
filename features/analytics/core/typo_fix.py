"""
Lightweight typo correction for analytics questions (stdlib only).
"""
from __future__ import annotations

import difflib
import re

# High-frequency Jetking analytics terms — fuzzy-match targets
_CANONICAL_WORDS: tuple[str, ...] = (
    "student", "students", "collection", "collected", "collect", "revenue",
    "enquiry", "enquiries", "enroll", "enrollment", "enrolment", "admission",
    "admissions", "dropout", "dropouts", "marketing", "conversion", "converted",
    "campaign", "campaigns", "branch", "branches", "centre", "center", "centers",
    "monthly", "month", "quarter", "refund", "refunds", "pending", "capacity",
    "batch", "batches", "course", "courses", "registered", "enrolled", "cancelled",
    "cancelled", "lead", "leads", "inquiry", "inquiries", "total", "average",
    "transaction", "transactions", "lumpsum", "writeoff", "recovered", "recovery",
    "occupancy", "breakeven", "compare", "comparison", "previous", "active",
    # Dashboard-insight / metric-compare trigger words — same fuzzy tolerance
    # as the rest of the vocabulary above, so "summerize this dashboard" is
    # understood the same way "summarize" would be.
    "summarize", "summarise", "overview", "insight", "insights", "anomaly",
    "anomalies", "recommend", "recommendations", "executive", "concerning",
    "dashboard", "trend", "trends", "difference", "performing", "highlight",
)

# Explicit common misspellings → canonical form
_EXPLICIT_TYPOS: dict[str, str] = {
    "summerize": "summarize",
    "summerise": "summarise",
    "sumarize": "summarize",
    "anomoly": "anomaly",
    "anomolies": "anomalies",
    "concering": "concerning",
    "consering": "concerning",
    "recomend": "recommend",
    "recomendation": "recommendation",
    "recomendations": "recommendations",
    "exective": "executive",
    "dashbord": "dashboard",
    "dashboad": "dashboard",
    "insigt": "insight",
    "insigts": "insights",
    "studnet": "student",
    "studnets": "students",
    "studet": "student",
    "stdent": "student",
    "stdents": "students",
    "collecton": "collection",
    "colletion": "collection",
    "colection": "collection",
    "colelction": "collection",
    "collction": "collection",
    "enqury": "enquiry",
    "enquries": "enquiries",
    "enquiy": "enquiry",
    "enqiries": "enquiries",
    "enquir": "enquiry",
    "enquiris": "enquiries",
    "enquirues": "enquiries",
    "inquir": "inquiry",
    "inquiris": "inquiries",
    "dropuot": "dropout",
    "dropots": "dropouts",
    "droput": "dropout",
    "reveue": "revenue",
    "revnue": "revenue",
    "revenu": "revenue",
    "reveneu": "revenue",
    "brnach": "branch",
    "brnch": "branch",
    "centere": "center",
    "centre": "center",
    "convesion": "conversion",
    "convertion": "conversion",
    "admisson": "admission",
    "admissins": "admissions",
    "enrolmnt": "enrollment",
    "enrollemnt": "enrollment",
    "enrolment": "enrollment",
    "totl": "total",
    "totla": "total",
    "montly": "monthly",
    "mnthly": "monthly",
    "capcity": "capacity",
    "capcaity": "capacity",
    "transction": "transaction",
    "transations": "transactions",
    "refnd": "refund",
    "campain": "campaign",
    "campign": "campaign",
    "markting": "marketing",
    "mrketing": "marketing",
    "enroled": "enrolled",
    "enrolld": "enrolled",
    "registred": "registered",
    "cancled": "cancelled",
    "canceld": "cancelled",
    "pendng": "pending",
    "outstading": "outstanding",
    "averge": "average",
    "avergae": "average",
    "comparision": "comparison",
    "comparson": "comparison",
    "previus": "previous",
    "prevoius": "previous",
    "activ": "active",
    "actve": "active",
    "wrteoff": "writeoff",
    "writeof": "writeoff",
    "recoverd": "recovered",
    "lumpsm": "lumpsum",
    "lumpsom": "lumpsum",
}

# Multi-word typo phrases (applied before single-token pass)
_PHRASE_TYPOS: tuple[tuple[str, str], ...] = (
    (r"\bhowmany\b", "how many"),
    (r"\bbad det\b", "bad debt"),
    (r"\bbad dept\b", "bad debt"),
    (r"\bfee structre\b", "fee structure"),
    (r"\bfee strucutre\b", "fee structure"),
    (r"\bthis mnth\b", "this month"),
    (r"\blast mnth\b", "last month"),
    (r"\bbrnch wise\b", "branch wise"),
    (r"\bcentre wise\b", "center wise"),
    (r"\bcenter wise\b", "center wise"),
)


def _fuzzy_word(word: str) -> str:
    low = word.lower()
    if low in _EXPLICIT_TYPOS:
        return _EXPLICIT_TYPOS[low]
    if len(low) < 5 or not low.isalpha():
        return word
    if low in _CANONICAL_WORDS:
        return low
    hits = difflib.get_close_matches(low, _CANONICAL_WORDS, n=1, cutoff=0.86)
    return hits[0] if hits else low


def fix_question_typos(q: str) -> str:
    """Correct likely spelling mistakes in an already-lowercased question."""
    if not q:
        return q
    text = q
    for pat, repl in _PHRASE_TYPOS:
        text = re.sub(pat, repl, text)

    def _repl(m: re.Match) -> str:
        return _fuzzy_word(m.group(0))

    return re.sub(r"[a-z']+", _repl, text)
