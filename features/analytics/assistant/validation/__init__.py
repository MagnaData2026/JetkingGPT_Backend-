"""Dashboard parity validation — re-exports analytics_validate."""

from features.analytics.core.validate import build_parity_debug, ensure_verified_kpi_rows, enforce_dashboard_parity

__all__ = ["build_parity_debug", "ensure_verified_kpi_rows", "enforce_dashboard_parity"]
