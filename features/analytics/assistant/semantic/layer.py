"""
Semantic layer — CRM/LMS mapping and verified SQL execution.
"""
from __future__ import annotations

from typing import Any

from features.analytics.assistant.semantic.sql_builder import ExecutionResult, execute_metric


def run_semantic_layer(
    intent: str,
    normalized: str,
    raw_question: str,
    dashboard: str,
    eff_filters: Any,
    bedrock: Any,
    branch_ids: list[int] | None,
    months: list[str] | None,
    period_label: str,
    intent_source: str = "rules",
) -> ExecutionResult:
    """Resolve metric to LMS or CRM data via dashboard loaders or SQL builders."""
    return execute_metric(
        intent=intent,
        normalized=normalized,
        raw_question=raw_question,
        dashboard=dashboard,
        eff_filters=eff_filters,
        bedrock=bedrock,
        branch_ids=branch_ids,
        months=months,
        period_label=period_label,
        intent_source=intent_source,
    )
