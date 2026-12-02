"""
Jetking Analytics Assistant — OKF + RAG + metric catalog pipeline.

Flow:
  User question → Intent layer → OKF RAG → Metric catalog → Semantic layer (LMS/CRM)
  → Dashboard validation → Final answer
"""

from features.analytics.assistant.pipeline import run_pipeline

__all__ = ["run_pipeline"]
