"""Smoke-test routing, DB, fallback, filters, and formatters."""
from __future__ import annotations

import traceback

from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

SMOKE = [
    ("How many active students?", "student"),
    ("Total collection", "collection"),
    ("How many total enquiries were received this month?", "marketing"),
    ("Top 10 courses by enrollment", "course-revenue"),
    ("Monthly revenue and students trend", "course-revenue"),
    ("What is BEP?", "bep"),
    ("Compare collection of Balasore and Wakad last 12 months", "collection"),
    ("Show branch-wise collection comparison for this quarter", "collection"),
    ("Collection this month", "collection"),
    ("How many enrolled?", "marketing"),
    ("Wakad collection last 12 months", "collection"),
]


class FakeBedrock:
    pass


def main():
    ok, fail = 0, 0
    for q, dash in SMOKE:
        try:
            r = run_analytics_pipeline(
                AnalyticsChatRequest(question=q, dashboard=dash, filters=AnalyticsFilters()),
                FakeBedrock(),
                [],
            )
            d = r["debug"]
            ans = (r.get("answer") or "")[:80].replace("\n", " ")
            ans = ans.encode("ascii", "replace").decode("ascii")
            print(
                f"OK  | {d.get('intent'):28} | rows={d.get('row_count', 0):3} | "
                f"fb={d.get('fallback_used')} | {q[:45]}"
            )
            print(f"     {ans}...")
            ok += 1
        except Exception as exc:
            fail += 1
            print(f"FAIL| {q[:50]}")
            print(f"     {exc}")
            traceback.print_exc(limit=2)
    print(f"\n{ok}/{ok+fail} passed")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
