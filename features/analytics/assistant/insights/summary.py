"""
Dashboard-level insight/summary answers.

Unlike the rest of the assistant (one intent -> one verified metric), these
questions ask about the whole dashboard at once. There's no single metric_id
to route to, so this module:

  1. Reuses the existing dashboard loaders to fetch the SAME payload the
     dashboard UI itself renders from (never invents or re-derives numbers).
  2. Computes deltas / branch ranking / anomaly flags in plain Python
     (arithmetic, not LLM judgment).
  3. Hands the LLM a small structured JSON object and asks it to write prose
     using ONLY those numbers.
  4. Runs a number-matching guardrail over the LLM's answer: any number in the
     answer that doesn't trace back to the structured data is flagged in debug
     rather than silently trusted (same spirit as the dashboard-parity check
     used for single-KPI answers, applied to a full paragraph instead).
"""
from __future__ import annotations

import json
import logging
import re
from decimal import Decimal
from typing import Any

from features.analytics.core import dashboard_loaders
from features.analytics.core.assistant_queries import get_branch_enrollment_rows
from features.analytics.core.time import last_n_months

_LOADERS = {
    "collection": dashboard_loaders.get_collection_data,
    "student": dashboard_loaders.get_student_data,
    "course-revenue": dashboard_loaders.get_course_revenue_data,
    "marketing": dashboard_loaders.get_marketing_data,
    "bep": dashboard_loaders.get_bep_data,
    "comparison": dashboard_loaders.get_comparison_data,
}

# Per-dashboard list key that holds a per-branch/centre breakdown, if any.
# "data" covers the Comparison dashboard's per-centre rows (get_comparison_data).
_BRANCH_LIST_KEYS = ("centre_data", "branch_leads", "centre_revenue", "data")

# Dashboards whose primary loader payload has no branch breakdown at all
# (e.g. get_student_data only returns dashboard KPI tiles/charts) — fetch one
# from an existing, unmodified per-branch query as a supplement, keyed by the
# same dashboard name used in _LOADERS.
_SUPPLEMENTAL_BRANCH_FETCHERS = {
    "student": get_branch_enrollment_rows,
}


def _is_number(v: Any) -> bool:
    # MySQL rows come back with Decimal for SUM()/ROUND() columns via pymysql —
    # these are just as numeric as int/float and must count for ranking + the
    # guardrail's allowed-numbers set, or real DB values get flagged as fabricated.
    return isinstance(v, (int, float, Decimal)) and not isinstance(v, bool)


def _as_float(v: Any) -> float:
    return float(v) if isinstance(v, Decimal) else v


def _prior_period_months(months: list[str] | None) -> list[str]:
    """The N months immediately preceding the current window (same length)."""
    base = sorted(months) if months else last_n_months(12)
    n = len(base)
    first_y, first_m = (int(x) for x in base[0].split("-"))
    out: list[str] = []
    y, mo = first_y, first_m
    for _ in range(n):
        mo -= 1
        if mo == 0:
            mo, y = 12, y - 1
        out.append(f"{y}-{mo:02d}")
    return sorted(out)


def _kpi_deltas(current: dict, prior: dict) -> dict[str, dict]:
    deltas: dict[str, dict] = {}
    for k, cur_v in current.items():
        if not _is_number(cur_v):
            continue
        prior_v = prior.get(k)
        if not _is_number(prior_v):
            continue
        cur_f, prior_f = _as_float(cur_v), _as_float(prior_v)
        change_pct = round((cur_f - prior_f) / abs(prior_f) * 100, 1) if prior_f else None
        deltas[k] = {"current": cur_v, "prior": prior_v, "change_pct": change_pct}
    return deltas


def _branch_ranking(payload: dict) -> dict | None:
    for key in _BRANCH_LIST_KEYS:
        rows = payload.get(key)
        if not isinstance(rows, list) or len(rows) < 2:
            continue
        first = rows[0]
        name_field = next(
            (f for f in ("branch", "centre", "center", "name", "branch_name") if f in first),
            None,
        )
        if not name_field:
            continue
        numeric_field = next(
            (
                f for f, v in first.items()
                if f != name_field and _is_number(v)
                and f.lower() != "id" and not f.lower().endswith("_id")
            ),
            None,
        )
        if not numeric_field:
            continue
        ranked = sorted(
            (r for r in rows if _is_number(r.get(numeric_field))),
            key=lambda r: _as_float(r[numeric_field]),
            reverse=True,
        )
        if len(ranked) < 2:
            continue
        return {
            "branch_field": name_field,
            "metric_field": numeric_field,
            "top": ranked[:3],
            "bottom": list(reversed(ranked[-3:])),
        }
    return None


def _time_series_anomalies(payload: dict) -> list[str]:
    """
    Flag chart-list data points that deviate sharply from their series average
    — the only anomaly source available outside 'comparison' mode (deltas are
    prior-period-only), so this is what catches e.g. "any unusual values?" on
    an overview question where nothing crossed the branch-ranking or
    prior-period-delta thresholds.

    Covers both month/quarter series (e.g. collection "monthly") AND per-branch
    breakdowns that _branch_ranking never sees because they're not under one of
    _BRANCH_LIST_KEYS (e.g. Student dashboard's "bad_debt_chart", which is
    per-centre dropout data, not a chart tied to _BRANCH_LIST_KEYS). Those
    _BRANCH_LIST_KEYS lists are skipped here since _anomaly_flags already
    covers them via the primary branch_ranking — scanning them again would
    just duplicate the same flags.
    """
    flags: list[str] = []
    label_fields = (
        "month_label", "lbl", "month", "quarter", "month_key", "mk", "label",
        "branch", "centre", "center", "name", "branch_name",
    )
    for key, rows in payload.items():
        if key in _BRANCH_LIST_KEYS:
            continue
        if not isinstance(rows, list) or len(rows) < 3:
            continue
        first = rows[0]
        if not isinstance(first, dict):
            continue
        label_field = next((f for f in label_fields if f in first), None)
        if not label_field:
            continue  # not a month/quarter time series — leave to branch ranking instead
        numeric_field = next(
            (
                f for f, v in first.items()
                if f != label_field and _is_number(v)
                and f.lower() != "id" and not f.lower().endswith("_id")
            ),
            None,
        )
        if not numeric_field:
            continue
        values = [_as_float(r[numeric_field]) for r in rows if _is_number(r.get(numeric_field))]
        if len(values) < 3:
            continue
        avg = sum(values) / len(values)
        if avg <= 0:
            continue
        variance = sum((v - avg) ** 2 for v in values) / len(values)
        stdev = variance ** 0.5
        threshold = max(stdev * 1.5, avg * 0.4)
        for r in rows:
            v = r.get(numeric_field)
            if not _is_number(v):
                continue
            vf = _as_float(v)
            if abs(vf - avg) < threshold:
                continue
            label = r.get(label_field, "a period")
            direction = "above" if vf > avg else "below"
            flags.append(f"{key}: {label} is notably {direction} average on {numeric_field} ({v} vs avg {round(avg, 1)})")
    return flags[:5]


def _anomaly_flags(branch_rank: dict | None, deltas: dict) -> list[str]:
    flags: list[str] = []
    if branch_rank:
        field = branch_rank["metric_field"]
        bfield = branch_rank["branch_field"]
        values = [
            _as_float(r[field]) for r in branch_rank["top"] + branch_rank["bottom"]
            if _is_number(r.get(field))
        ]
        if values:
            avg = sum(values) / len(values)
            for r in branch_rank["bottom"]:
                v = r.get(field)
                if avg > 0 and _is_number(v) and _as_float(v) < avg * 0.3:
                    label = r.get(bfield, "a branch")
                    flags.append(f"{label} is well below average on {field} ({v} vs avg {round(avg, 1)})")
    for k, d in deltas.items():
        pct = d.get("change_pct")
        if pct is not None and abs(pct) >= 25:
            direction = "up" if pct > 0 else "down"
            flags.append(f"{k} is {direction} {abs(pct)}% vs the prior period")
    return flags


def _collect_allowed_numbers(summary: dict) -> set[str]:
    """Every numeric value in the structured summary, normalized, for the guardrail."""
    out: set[str] = set()

    def _walk(node: Any) -> None:
        if _is_number(node):
            out.add(str(round(float(node), 2)))
            out.add(str(int(round(float(node)))))
        elif isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)
        elif isinstance(node, str):
            # Period labels ("last 12 months") carry numbers too — not data figures.
            out.update(_NUM_RE.findall(node))

    _walk(summary)
    return out


_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
# Period phrasing ("last 12 months", "past 3 years") — not a data figure.
_PERIOD_CONTEXT_RE = re.compile(
    r"(?:last|past|previous|prior)\s+\d[\d,]*\s*(?:day|week|month|quarter|year)s?\b"
    r"|\d[\d,]*\s*(?:day|week|month|quarter|year)s?\s+(?:ago|period)\b",
    re.I,
)


def _unverified_numbers(answer: str, allowed: set[str]) -> list[str]:
    """
    Numbers in the LLM answer that don't trace back to the structured summary.

    Compares on absolute value: signed deltas like change_pct=-19.7 are stored
    signed, but "decreased by 19.7%" is correct, human-friendly prose for that
    same figure — sign is a phrasing choice, not a factual claim to verify.
    """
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
            continue  # bullet/list numbering, small counts — not worth flagging
        if round(val, 2) in allowed_abs or round(val) in allowed_abs:
            continue
        if any(a and abs(a - val) / a < 0.01 for a in allowed_abs):
            continue
        suspects.append(raw)
    return suspects


_INSIGHT_SYSTEM_PROMPT = """\
You are a data analyst assistant for a Jetking analytics dashboard.
You are given a JSON object with real, verified numbers from the "{dashboard}" \
dashboard for the period "{period}". Answer the user's question using ONLY the \
numbers in this JSON. Do not invent, estimate, or infer any number that is not \
present in the JSON. If something the user asks about isn't in the data, say so \
rather than guessing.

SCOPE RULE — match the answer's breadth to the question's breadth:
- A broad question ("summarize this dashboard", "give me an overview", "key \
insights") should cover the KPIs, branch ranking, and anomalies together.
- A narrow question ("which branch is performing best?", "what are the main \
KPIs?") should answer ONLY that — do not append unrelated sections (e.g. don't \
add an anomalies discussion to a best-branch question, or a branch ranking to \
a pure KPI-list question) unless the question itself asks for it.

Write in clear, concise business language — short paragraphs or bullet points, \
never raw JSON or SQL. Every number in this JSON is already in its final, \
correct, displayable form — copy each one exactly as given (you may add comma \
thousands separators) into your answer. NEVER multiply, divide, round to a \
different scale, or otherwise rescale any number for any reason, regardless of \
what the field name does or doesn't say. Fields relating to money (collection, \
revenue, amount, fee, dues, refund, discount, debt, or anything ending in \
_lakhs) are Rupees in lakhs — display as "Rs X L". Fields that are plainly \
counts (students, leads, branches, transactions) or percentages are not \
currency — display them as plain numbers. If the JSON includes "branch_ranking", \
use it directly for best/worst questions instead of re-deriving your own ranking.

Only discuss the "anomalies" field when the question asks about anomalies, \
trends, concerns, or an overview/summary — for other narrow questions, ignore \
it entirely per the SCOPE RULE above. When you do discuss it: it has ALREADY \
been computed by analysis, it is not empty because data is missing. If \
non-empty, report those exact items. If empty, that means the analysis \
specifically checked for outliers and found none — state plainly that no \
significant anomalies were found. Do NOT respond with generic advice like \
"regularly reviewing data helps identify issues" — that is not an answer to \
what the data shows.

Data:
{data_json}
"""


def _fallback_text_summary(summary: dict[str, Any]) -> str:
    lines = [f"## {summary['dashboard'].replace('-', ' ').title()} Dashboard — {summary['period']}", ""]
    for k, v in (summary.get("kpis") or {}).items():
        lines.append(f"- **{k.replace('_', ' ').title()}:** {v}")
    br = summary.get("branch_ranking")
    if br:
        lines.append("")
        top_str = ", ".join(f"{r.get(br['branch_field'])} ({r[br['metric_field']]})" for r in br["top"])
        lines.append(f"**Top by {br['metric_field']}:** {top_str}")
    lines.append("")
    if summary.get("anomalies"):
        lines.append("**Notable:**")
        for a in summary["anomalies"]:
            lines.append(f"- {a}")
    else:
        lines.append("**Notable:** No significant anomalies found in the current data.")
    return "\n".join(lines)


def run_dashboard_insight(
    question: str,
    dashboard: str,
    eff_filters: Any,
    bedrock: Any,
    debug: dict[str, Any],
) -> dict[str, Any]:
    from features.analytics.assistant.insights.detect import detect_insight_mode

    dash = (dashboard or "").lower().replace("_", "-")
    loader = _LOADERS.get(dash)
    debug["intent"] = "dashboard_insight"
    debug["intent_source"] = "rules"
    debug["routing_mode"] = "dashboard_insight"

    if not loader:
        return {
            "answer": (
                "I can summarize a dashboard once you're on a specific tab "
                "(Collection, Student, Course Revenue, Marketing, BEP, or Comparison) "
                "— please open one and ask again."
            ),
            "debug": debug,
        }

    mode = detect_insight_mode(question)
    debug["insight_mode"] = mode

    branch_ids = eff_filters.branches or None
    months = eff_filters.months
    period_label = eff_filters.period_label
    if mode == "comparison" and not months:
        # A period-over-period comparison needs two equal-length windows. Some
        # dashboards (e.g. Collection) default an unset month filter to an
        # ALL-TIME total rather than a fixed window — diffing "all time" against
        # a 12-month prior window isn't a valid comparison (it always looks like
        # a huge jump), so pin both sides to the same last-12-months window.
        months = last_n_months(12)
        period_label = "last 12 months"
    current = loader(branch_ids, months)

    summary: dict[str, Any] = {
        "dashboard": dash,
        "period": period_label,
        "kpis": current.get("kpis") or {},
    }

    branch_rank = _branch_ranking(current)
    if not branch_rank and dash in _SUPPLEMENTAL_BRANCH_FETCHERS:
        # This dashboard's own loader payload has no branch breakdown (e.g.
        # get_student_data only returns KPI tiles/charts) — pull one from an
        # existing per-branch query instead of leaving branch-wise questions
        # unanswerable.
        try:
            supplemental_rows = _SUPPLEMENTAL_BRANCH_FETCHERS[dash](branch_ids, months)
            branch_rank = _branch_ranking({"centre_data": supplemental_rows})
        except Exception as exc:
            logging.warning("Supplemental branch fetch failed for %s: %s", dash, exc)
    if branch_rank:
        summary["branch_ranking"] = branch_rank

    deltas: dict[str, dict] = {}
    if mode == "comparison":
        prior_months = _prior_period_months(months)
        prior = loader(branch_ids, prior_months)
        deltas = _kpi_deltas(summary["kpis"], prior.get("kpis") or {})
        summary["prior_period"] = {"months": prior_months, "kpis": prior.get("kpis") or {}}
        summary["deltas"] = deltas

    anomalies = _anomaly_flags(branch_rank, deltas) + _time_series_anomalies(current)
    # Always present (even empty) so the LLM sees a definite "checked, none found"
    # signal instead of an absent key it might otherwise hedge about.
    summary["anomalies"] = anomalies

    debug["insight_summary"] = summary

    if not bedrock or not hasattr(bedrock, "converse"):
        return {"answer": _fallback_text_summary(summary), "debug": debug}

    prompt = _INSIGHT_SYSTEM_PROMPT.format(
        dashboard=dash,
        period=summary["period"],
        data_json=json.dumps(summary, default=str, indent=2),
    )
    try:
        from main import _extract_text

        result = bedrock.converse(
            [{"role": "user", "content": [{"text": question}]}],
            system=prompt,
        )
        answer = _extract_text(result).strip()
    except Exception as exc:
        logging.warning("Dashboard insight LLM call failed: %s", exc)
        answer = ""

    if not answer:
        answer = _fallback_text_summary(summary)
        debug["insight_llm_fallback"] = True
    else:
        allowed = _collect_allowed_numbers(summary)
        unverified = _unverified_numbers(answer, allowed)
        debug["insight_unverified_numbers"] = unverified
        debug["insight_verified"] = not unverified
        if unverified:
            # The LLM stated at least one number that doesn't trace back to the
            # verified data (e.g. a unit-rescaling slip) — don't ship a wrong
            # number to the user. Fall back to the deterministic formatter,
            # which is built directly from the same data with no LLM involved,
            # so it's guaranteed accurate even though it's less prose-like.
            answer = _fallback_text_summary(summary)
            debug["insight_guardrail_fallback"] = True

    return {"answer": answer, "debug": debug}
