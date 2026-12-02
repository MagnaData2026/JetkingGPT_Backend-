"""Metric catalog — re-exports existing catalog modules."""

from features.analytics.catalog.catalog import METRICS, MetricSpec, all_metrics, get_metric
from features.analytics.catalog.router import route_question

__all__ = ["METRICS", "MetricSpec", "all_metrics", "get_metric", "route_question"]
