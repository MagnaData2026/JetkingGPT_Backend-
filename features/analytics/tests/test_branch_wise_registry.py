"""
Safety net for the branch_wise registry (features/analytics/core/branch_wise.py).

Every branch-ranking metric ("which branch has the highest/lowest X") must be
registered in exactly one place — branch_wise.REGISTRY. Routing confidence
(arbitration.py) and coherence protection (coherence.py) already read the
registry directly, so they can't drift out of sync with it. What they *can't*
catch is a metric that looks like a branch-wise ranking (its id starts with
"branch_wise_", or it's the marketing leads ranking) but was never added to
the registry at all — that metric would still route via generic catalog/OKF
matching and silently fall back to an unranked full breakdown. These tests
catch that at CI time instead of in a live user question.
"""
from features.analytics.catalog.catalog import all_metrics
from features.analytics.core.branch_wise import REGISTRY, _ALIASES

_CANONICAL = {intent: metric for intent, metric in REGISTRY.items() if intent not in _ALIASES}


def test_every_branch_wise_shaped_catalog_metric_is_registered():
    """A catalog metric whose id looks like a branch ranking must be in the
    registry, or it will silently fall back to an unranked full breakdown
    the first time someone asks "which branch has the highest ..."."""
    catalog_ids = {m.id for m in all_metrics()}
    branch_wise_shaped = {
        mid for mid in catalog_ids
        if mid.startswith("branch_wise_") or mid == "marketing_branch_leads"
    }
    missing = branch_wise_shaped - set(REGISTRY)
    assert not missing, (
        f"Catalog metrics {missing} look like branch-wise rankings but are "
        "not registered in branch_wise.REGISTRY — add them there so ranking, "
        "arbitration confidence, and formatting all work automatically."
    )


def test_every_registry_entry_has_a_default_sort_field():
    """sort_field_for() falls back to rankable[0] if no field has empty
    keywords — that's a silent wrong-default, not an error, so require an
    explicit default per metric instead."""
    for intent, metric in REGISTRY.items():
        defaults = [f for f in metric.rankable if not f.keywords]
        assert defaults, f"{intent}: no default (keyword-less) rankable field"
        assert len(defaults) == 1, f"{intent}: more than one default rankable field"


def test_every_canonical_registry_entry_has_a_catalog_entry():
    """The registry drives ranking mechanics; the catalog drives recognizing
    the question's wording in the first place. A canonical registry entry
    with no catalog counterpart can never be reached by a real question.
    (Legacy _ALIASES entries are excluded — they're internal fallback-SQL
    intent names, not user-facing catalog concepts.)"""
    catalog_ids = {m.id for m in all_metrics()}
    missing = set(_CANONICAL) - catalog_ids
    assert not missing, (
        f"branch_wise.REGISTRY entries {missing} have no catalog.py metric "
        "entry — real questions can never route to them."
    )
