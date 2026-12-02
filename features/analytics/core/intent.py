"""
Structured intent metadata for the analytics assistant pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StructuredIntent:
    intent: str
    metric: str = ""
    scope: str = "kpi"  # kpi | branch_wise | monthly | chart | branch_specific
    period_label: str = "last 12 months"
    dashboard: str = "all"
    ambiguous_options: list[str] = field(default_factory=list)

    def to_debug(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "metric": self.metric,
            "scope": self.scope,
            "period_label": self.period_label,
            "dashboard": self.dashboard,
            "ambiguous": self.ambiguous_options or None,
        }


_BRANCH_WISE = frozenset({
    "branch_wise_dropout", "branch_wise_collection", "branch_wise_enrollment",
    "branch_wise_enquiry", "branch_dropout", "branch_collection",
    "branch_enrollment", "branch_enquiry", "marketing_branch_leads",
    "collection_centre_wise",
})

_MONTHLY = frozenset({
    "monthly_collection", "collection_monthly", "monthly_enrollment",
    "monthly_enquiry", "marketing_monthly_leads", "student_monthly_comparison",
    "collection_monthly_new_prev", "monthly_revenue_students",
})

_CHART = frozenset({
    "quarterly_revenue_students", "fee_structure", "discount_fees",
    "marketing_campaigns", "course_top_revenue", "course_revenue",
    "course_enrollment", "enquiry_status", "bep_kpi", "bep_summary",
})


def build_structured_intent(
    intent: str,
    normalized: str,
    dashboard: str,
    period_label: str,
) -> StructuredIntent:
    """Attach scope/metric metadata; detect ambiguous dropout phrasing."""
    q = normalized
    scope = "kpi"
    if intent in _BRANCH_WISE or intent == "branch_specific":
        scope = "branch_wise"
    elif intent in _MONTHLY:
        scope = "monthly"
    elif intent in _CHART:
        scope = "chart"

    metric = intent
    ambiguous: list[str] = []

    if intent == "dropout_baddebt" and any(w in q for w in ("branch", "centre", "center", "wise")):
        ambiguous = ["total dropouts (all branches)", "dropouts by branch"]

    if intent == "unknown":
        ambiguous = []

    return StructuredIntent(
        intent=intent,
        metric=metric,
        scope=scope,
        period_label=period_label,
        dashboard=dashboard,
        ambiguous_options=ambiguous,
    )


def disambiguation_answer(structured: StructuredIntent) -> str | None:
    if not structured.ambiguous_options:
        return None
    opts = "\n".join(f"- {o}" for o in structured.ambiguous_options)
    return (
        "Your question could mean more than one metric. Please clarify:\n\n"
        f"{opts}\n\n"
        "Example: \"How many total dropouts?\" or \"Dropouts branch wise\""
    )
