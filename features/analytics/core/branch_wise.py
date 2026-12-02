"""
Branch-wise ranking metrics — declarative registry.

"Which branch has the highest/lowest X" and "top N branches by X" are the
same capability (fetch per-branch data, pick a sort field from the
question's wording, rank, limit, format) applied to different underlying
data. Before this module, each metric re-implemented that by hand across
four separate places: routing confidence (arbitration.py), a redirect rule
(coherence.py), the fetch+rank code (metrics.py), and the answer formatter
(main.py). Any one of those four being forgotten did not raise an error —
it silently misrouted or mis-formatted a *correct* answer. This registry is
the single place that describes a branch-wise metric; the ranking,
confidence, and formatting logic that reads it is generic and only needs
to be correct once, for every metric at once.

Adding a new branch-wise metric requires exactly one new entry here (plus
a catalog.py phrase entry and OKF doc so the assistant recognizes new
question wordings — those two remain separate because they're about
*language*, not about *ranking mechanics*).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    fmt: str  # "num" | "lakhs" | "pct" | "k"
    keywords: tuple[str, ...] = ()       # non-empty -> only the ranking field when matched
    exclude_keywords: tuple[str, ...] = ()  # keywords that veto this field even if `keywords` matched


@dataclass(frozen=True)
class BranchWiseMetric:
    intent: str
    fetcher: Callable[[list[int] | None, list[str] | None, str], list[dict]]
    rankable: tuple[Field, ...]   # candidate sort fields; the one with no `keywords` is the default
    extra: tuple[Field, ...] = () # additional fields shown but never used for ranking
    dashboard_source: str = "dashboard_student"
    heading: str = "Branch-wise Results"


def _num(v) -> str:
    if v is None:
        return "0"
    try:
        n = float(v)
        if n == int(n):
            return f"{int(n):,}"
        return f"{n:,.2f}"
    except (TypeError, ValueError):
        return str(v)


def _fmt_value(f: Field, value) -> str:
    if f.fmt == "lakhs":
        return f"Rs {_num(value)} L"
    if f.fmt == "pct":
        return f"{_num(value)}%"
    if f.fmt == "k":
        return f"Rs {_num(value)} K"
    return _num(value)


def sort_field_for(metric: BranchWiseMetric, q: str) -> Field:
    for f in metric.rankable:
        if f.keywords and any(w in q for w in f.keywords) and not any(w in q for w in f.exclude_keywords):
            return f
    for f in metric.rankable:
        if not f.keywords:
            return f
    return metric.rankable[0]


def resolve(intent: str, q: str, branch_ids: list[int] | None, months: list[str] | None):
    """Fetch + rank rows for a registered branch-wise intent.
    Returns (rows, sort_field, dashboard_source), or None if unregistered."""
    from features.analytics.core.metrics import _rank_and_limit

    metric = REGISTRY.get(intent)
    if metric is None:
        return None
    rows = metric.fetcher(branch_ids, months, q)
    sf = sort_field_for(metric, q)
    rows = _rank_and_limit(rows, q, sf.name)
    return rows, sf, metric.dashboard_source


def format_answer(intent: str, rows: list[dict], sf: Field, period_label: str = "") -> str | None:
    """Generic branch-wise answer: one row -> named branch with every
    tracked field (ranked field marked bold); many rows -> numbered list
    on the ranked field only."""
    metric = REGISTRY.get(intent)
    if metric is None or not rows:
        return None
    period = f" ({period_label})" if period_label else ""

    if len(rows) == 1:
        r = rows[0]
        lines = [f"## {r.get('branch', 'Unknown')}\n"]
        for f in (*metric.rankable, *metric.extra):
            if f.name not in r:
                continue
            value = _fmt_value(f, r[f.name])
            if f.name == sf.name:
                lines.append(f"- **{f.label}{period}:** **{value}**")
            else:
                lines.append(f"- **{f.label}:** {value}")
        return "\n".join(lines)

    lines = [f"## {metric.heading}{period}\n"]
    for i, r in enumerate(rows, 1):
        lines.append(f"{i}. **{r.get('branch', 'Unknown')}** - {_fmt_value(sf, r.get(sf.name))}")
    return "\n".join(lines)


# ── Fetchers — adapt existing analytics_db calls to a uniform (branch_ids, months, q) signature ──

def _fetch_dropout(branch_ids, months, q):
    import features.analytics.core.db as analytics_db
    return analytics_db.get_branch_dropout_rows(branch_ids, months)


def _fetch_recovered(branch_ids, months, q):
    import features.analytics.core.db as analytics_db
    return analytics_db.get_branch_recovered_rows(branch_ids)


def _fetch_avg_revenue(branch_ids, months, q):
    import features.analytics.core.db as analytics_db
    return analytics_db.get_branch_avg_revenue_rows(branch_ids, months)


def _fetch_capacity(branch_ids, months, q):
    import features.analytics.core.db as analytics_db
    return analytics_db.get_branch_batch_capacity_rows(branch_ids)


def _fetch_collection(branch_ids, months, q):
    import features.analytics.core.db as analytics_db
    centre = analytics_db.get_collection_data(branch_ids, months).get("centre_data") or []
    return [{"branch": r["centre"], "collection_lakhs": r["total_lakhs"]} for r in centre[:15]]


def _fetch_enrollment(branch_ids, months, q):
    import features.analytics.core.db as analytics_db
    from main import _mentions_previous

    # "previous students" branch-wise has no dedicated fetcher — the plain
    # one only counts admissions created in-period (new students). Reuse the
    # comparison-dashboard per-centre breakdown, which already computes
    # prev_students (paid in-period, admitted before it) per branch.
    if _mentions_previous(q):
        centre_data = analytics_db.get_comparison_data(branch_ids, months).get("data") or []
        return [{"branch": r["centre"], "students": r.get("prev_students", 0)} for r in centre_data]
    return analytics_db.get_branch_enrollment_rows(branch_ids, months)


def _fetch_enquiry(branch_ids, months, q):
    import features.analytics.core.db as analytics_db
    rows = analytics_db.get_marketing_data(branch_ids, months).get("branch_leads") or []
    return [
        {"branch": r.get("branch", r.get("name", "")), "enquiries": r.get("leads", r.get("enquiries", 0))}
        for r in rows[:15]
    ]


def _fetch_marketing_leads(branch_ids, months, q):
    import features.analytics.core.db as analytics_db
    rows = analytics_db.get_marketing_data(branch_ids, months).get("branch_leads") or []
    return [
        {**r, "conversion_pct": round(r["enrolled"] / r["leads"] * 100, 1) if r.get("leads") else 0}
        for r in rows
    ]


REGISTRY: dict[str, BranchWiseMetric] = {
    "branch_wise_dropout": BranchWiseMetric(
        intent="branch_wise_dropout",
        fetcher=_fetch_dropout,
        rankable=(
            Field("bad_debt_lakhs", "Bad debt", "lakhs"),
            Field("dropout_count", "Dropout count", "num", keywords=("count",),
                  exclude_keywords=("pending", "payment", "bad debt", "debt", "amount")),
        ),
        heading="Branch-wise Dropout & Bad Debt",
    ),
    "branch_wise_recovered": BranchWiseMetric(
        intent="branch_wise_recovered",
        fetcher=_fetch_recovered,
        rankable=(
            Field("recovered_count", "Recovered count", "num"),
            Field("recovered_lakhs", "Recovered amount", "lakhs", keywords=("amount", "lakhs", "rs", "rupee")),
        ),
        heading="Branch-wise Recovered Bad Debt",
    ),
    "branch_wise_avg_revenue": BranchWiseMetric(
        intent="branch_wise_avg_revenue",
        fetcher=_fetch_avg_revenue,
        rankable=(Field("avg_revenue_per_student_K", "Average revenue per student", "k"),),
        extra=(Field("students", "Students", "num"),),
        heading="Branch-wise Average Revenue per Student",
    ),
    "branch_wise_capacity": BranchWiseMetric(
        intent="branch_wise_capacity",
        fetcher=_fetch_capacity,
        rankable=(Field("batch_capacity", "Batch capacity", "num"),),
        extra=(Field("active_batches", "Active batches", "num"),),
        heading="Branch-wise Batch Capacity",
    ),
    "branch_wise_collection": BranchWiseMetric(
        intent="branch_wise_collection",
        fetcher=_fetch_collection,
        rankable=(Field("collection_lakhs", "Collection", "lakhs"),),
        dashboard_source="dashboard_collection",
        heading="Branch-wise Collection",
    ),
    "branch_wise_enrollment": BranchWiseMetric(
        intent="branch_wise_enrollment",
        fetcher=_fetch_enrollment,
        rankable=(Field("students", "Students", "num"),),
        heading="Branch-wise Students",
    ),
    "branch_wise_enquiry": BranchWiseMetric(
        intent="branch_wise_enquiry",
        fetcher=_fetch_enquiry,
        rankable=(Field("enquiries", "Enquiries", "num"),),
        dashboard_source="dashboard_marketing",
        heading="Branch-wise Enquiries",
    ),
    "marketing_branch_leads": BranchWiseMetric(
        intent="marketing_branch_leads",
        fetcher=_fetch_marketing_leads,
        rankable=(
            Field("leads", "Leads", "num"),
            Field("conversion_pct", "Conversion rate", "pct", keywords=("conversion",)),
            Field("cancelled", "Cancelled", "num", keywords=("cancel",)),
            Field("registered", "Registered", "num", keywords=("regist",)),
            Field("enrolled", "Enrolled", "num", keywords=("enroll",)),
        ),
        dashboard_source="dashboard_marketing",
        heading="Branch-wise Leads",
    ),
}

# Aliases resolved to the same registry entry (legacy intent names).
_ALIASES = {
    "branch_dropout": "branch_wise_dropout",
    "branch_collection": "branch_wise_collection",
    "branch_enrollment": "branch_wise_enrollment",
    "branch_enquiry": "branch_wise_enquiry",
}
for _alias, _canonical in _ALIASES.items():
    REGISTRY[_alias] = REGISTRY[_canonical]
