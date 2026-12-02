"""
Analytics assistant conversation — follow-up detection and question expansion.
"""
from __future__ import annotations

import re
from typing import Any

_METRIC_BUCKETS: dict[str, tuple[str, ...]] = {
    "collection": ("collection", "collect", "revenue", "receipt", "fee structure", "emi", "lumpsum"),
    "students": ("student", "enroll", "enrol", "admission", "active student", "net active"),
    "leads": ("lead", "enquiry", "inquiry", "marketing", "conversion", "campaign"),
    "dropout": ("dropout", "bad debt", "writeoff", "write-off", "write off"),
    "bep": ("bep", "break even", "break-even", "breakeven"),
    "course": ("course", "program", "module"),
    "refund": ("refund",),
}

_FOLLOWUP_OPENERS = (
    "what about", "how about", "and what", "and how", "same for", "same in",
    "also ", "then ", "for that", "about that", "tell me more", "more about",
    "and for", "what of", "how is", "how was",
)

_PRONOUN_RE = re.compile(
    r"\b(it|its|they|them|their|those|these|that|this|there)\b",
    re.I,
)

# Temporal phrases — "this month" is not an anaphoric follow-up
_TEMPORAL_THIS = re.compile(
    r"\bthis\s+(month|quarter|year|week|period)\b",
    re.I,
)

# A question that is *only* a time scope ("in this month", "for last quarter",
# "last 12 months") with no metric word — can't stand alone, must be a follow-up
# continuing the prior turn's metric. _ellipsis_followup doesn't catch these
# because they contain no WH-word/"and".
_BARE_TIME_FOLLOWUP = re.compile(
    r"^(in|for|during|over)?\s*(this|last|previous|current)\s+(month|quarter|year|week)\s*$"
    r"|^(in|for|during|over)?\s*last\s+\d+\s+months?\s*$",
    re.I,
)


def _bare_time_followup(q: str) -> bool:
    if _metric_bucket(q) is not None:
        return False
    return bool(_BARE_TIME_FOLLOWUP.match(q.strip()))


def _strip_temporal_pronouns(q: str) -> str:
    """Remove 'this month' etc. so pronoun detection does not misfire."""
    q = _TEMPORAL_THIS.sub("", q)
    return re.sub(r"\s+", " ", q).strip()


_STANDALONE_PATTERNS = (
    re.compile(r"\bhow many\b"),
    re.compile(r"\bwhat is the (total )?"),
    re.compile(r"\bwhat was the (total )?"),
    re.compile(r"\bwhat are the (total )?"),
    re.compile(r"\bshow (me )?(the )?(total )?"),
    re.compile(r"\bgive (me )?(the )?(total )?"),
    re.compile(r"\blist (all |the )?"),
    re.compile(r"\btotal (number of|count of)\b"),
    re.compile(r"\bnumber of\b"),
)


def is_standalone_analytics_question(question: str) -> bool:
    """
    True when the question is a complete new analytics query (not a follow-up).
    e.g. 'how many total leads this month' after a prior students question.
    """
    q = (question or "").strip().lower()
    if not q:
        return False

    bucket = _metric_bucket(q)
    if not bucket:
        return False

    if any(p.search(q) for p in _STANDALONE_PATTERNS):
        return True

    words = re.findall(r"[a-z0-9']+", q)
    # Substantive question with a clear metric topic → new question
    if len(words) >= 5:
        return True

    return False


def _followup_opener(q: str) -> bool:
    return any(q.startswith(op) for op in _FOLLOWUP_OPENERS)


def _ellipsis_followup(q: str) -> bool:
    """Short vague question with no metric — likely continues prior turn."""
    words = re.findall(r"[a-z0-9']+", q)
    if not (1 <= len(words) <= 6):
        return False
    if _metric_bucket(q) is not None:
        return False
    if not re.search(r"\b(what|who|when|where|which|how|why|and)\b", q):
        return False
    return True


def _last_exchange(history: list) -> tuple[str, str]:
    """Return (last_user_text, last_assistant_text) from session history."""
    last_user = ""
    last_assistant = ""
    for turn in history:
        role = (turn.get("role") or "").lower()
        content = turn.get("content") or ""
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("text"):
                    parts.append(str(block["text"]))
                elif isinstance(block, str):
                    parts.append(block)
            content = " ".join(parts)
        text = str(content).strip()
        if not text:
            continue
        if role == "user":
            last_user = text
        elif role == "assistant":
            last_assistant = text
    return last_user, last_assistant


def _metric_bucket(q: str) -> str | None:
    ql = (q or "").lower()
    for bucket, keywords in _METRIC_BUCKETS.items():
        if any(k in ql for k in keywords):
            return bucket
    return None


def _mentions_different_metric(current: str, previous: str) -> bool:
    """True when the follow-up names a different analytics topic than the prior turn."""
    cur = _metric_bucket(current)
    prev = _metric_bucket(previous)
    if cur and prev and cur != prev:
        return True
    if cur and not prev:
        words = re.findall(r"[a-z0-9']+", current.lower())
        if len(words) >= 4:
            return True
    return False


def is_followup_question(question: str) -> bool:
    """True when the question likely depends on the previous turn."""
    q = (question or "").strip().lower()
    if not q:
        return False

    # Complete analytics questions are never follow-ups
    if is_standalone_analytics_question(q):
        return False

    if _followup_opener(q):
        return True

    if re.search(r"\b(same|previous|earlier|above|that one|this one)\b", q):
        return True

    stripped = _strip_temporal_pronouns(q)
    if _PRONOUN_RE.search(stripped):
        words = q.split()
        # Pronoun reference only in short questions without a new metric
        if len(words) <= 8 and _metric_bucket(q) is None:
            return True

    if _ellipsis_followup(q):
        return True

    if _bare_time_followup(q):
        return True

    return False


def resolve_question_with_history(
    question: str,
    history: list,
    normalize,
) -> tuple[str, str, bool]:
    """
    Returns (routing_question, display_question, is_followup).

    routing_question is normalized and expanded for intent/SQL when this is a follow-up.
    display_question is the user's original text (for answers / debug).
    """
    display = (question or "").strip()
    normalized = normalize(display)

    if not history or not is_followup_question(normalized):
        return normalized, display, False

    prev_user, _prev_answer = _last_exchange(history)
    if not prev_user:
        return normalized, display, False

    if _mentions_different_metric(normalized, prev_user):
        return normalized, display, False

    expanded = (
        f"Previous question: {prev_user}\n"
        f"Follow-up: {display}\n"
        f"(Answer the follow-up using the same metric and scope as the previous question, "
        f"unless the follow-up clearly changes the topic.)"
    )
    return normalize(expanded), display, True


def followup_inherit_context(
    display_question: str,
    session_context: dict | None,
) -> dict[str, Any]:
    """Merge prior turn filters when follow-up only changes time or branch."""
    import features.analytics.core.db as analytics_db

    out: dict[str, Any] = {}
    if not session_context:
        return out

    ql = (display_question or "").lower()
    has_time = any(
        t in ql
        for t in (
            "month", "quarter", "year", "last 12", "this month", "mtd",
            "last month", "previous month", "yoy",
        )
    )
    has_branch = bool(analytics_db.find_centers_in_question(display_question))

    if session_context.get("branch_ids") and not has_branch:
        out["branch_ids"] = list(session_context["branch_ids"])
    if session_context.get("effective_months") and not has_time:
        out["months"] = list(session_context["effective_months"])
    if session_context.get("intent"):
        out["prior_intent"] = session_context["intent"]
    return out


def followup_should_keep_prior_intent(
    display_question: str,
    prior_intent: str,
    current_intent: str,
) -> bool:
    """Keep prior metric on short follow-ups that only shift time/branch."""
    if not prior_intent or prior_intent == "unknown":
        return False
    if current_intent == prior_intent:
        return False
    if current_intent in ("unknown", "student_kpi", "collection_kpi"):
        return True
    ql = (display_question or "").lower()
    words = re.findall(r"[a-z0-9']+", ql)
    if len(words) <= 10 and _metric_bucket(ql) is None:
        return True
    return False
