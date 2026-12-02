#!/usr/bin/env python3
"""
Pre-deploy gate for the analytics assistant.

Runs routing benchmark, misroute registry, parity checks, and optional queue review.
Exit code 1 blocks deploy.

  cd backend && python scripts/check_analytics_deploy.py
  cd backend && python scripts/check_analytics_deploy.py --strict-queue
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def _run_test(name: str, fn) -> bool:
    try:
        fn()
        print(f"  OK  {name}")
        return True
    except Exception as e:
        print(f"  FAIL {name}: {e}", file=sys.stderr)
        traceback.print_exc()
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Analytics assistant pre-deploy checks")
    parser.add_argument(
        "--strict-queue",
        action="store_true",
        help="Fail if any pending failures exist in failed_questions_queue.json",
    )
    args = parser.parse_args()

    print("Analytics pre-deploy checks")
    ok = True

    # ── Benchmarks ──────────────────────────────────────────────────────────
    from features.analytics.assistant.intent.arbitration_config import (
        ALL_ROUTING_QUESTIONS,
        run_misroute_benchmark,
        run_routing_benchmark,
    )

    routing_fails = run_routing_benchmark()
    n = len(ALL_ROUTING_QUESTIONS)
    if routing_fails:
        ok = False
        print(f"  FAIL routing benchmark ({n - len(routing_fails)}/{n})")
        for q, exp, act, src in routing_fails[:10]:
            print(f"    {q!r}: expected {exp}, got {act} ({src})")
    else:
        print(f"  OK  routing benchmark ({n}/{n})")

    misroute_fails = run_misroute_benchmark()
    from features.analytics.assistant.intent.production_misroutes import PRODUCTION_MISROUTES

    m = len(PRODUCTION_MISROUTES)
    if misroute_fails:
        ok = False
        print(f"  FAIL misroute registry ({m - len(misroute_fails)}/{m})")
        for q, exp, act, src in misroute_fails:
            print(f"    {q!r}: expected {exp}, got {act} ({src})")
    else:
        print(f"  OK  misroute registry ({m}/{m})")

    # ── Test modules ─────────────────────────────────────────────────────────
    import tests.test_production_misroutes as t_mis
    import tests.test_analytics_golden as t_gold

    ok &= _run_test("production misroutes", t_mis.test_all_production_misroutes_route_correctly)
    ok &= _run_test("golden routing (core)", t_gold.test_golden_routing_core)
    ok &= _run_test("golden parity mandatory", t_gold.test_golden_parity_mandatory)
    ok &= _run_test("pipeline accuracy >= 95%", t_gold.test_pipeline_accuracy_at_least_95_percent)

    # ── Pending failure queue ─────────────────────────────────────────────────
    from features.analytics.assistant.qa.failed_questions import pending_failures

    pending = pending_failures()
    if pending:
        msg = f"  WARN {len(pending)} pending failure(s) in queue — resolve before next misroute fix"
        for f in pending:
            msg += f"\n    [{f.id}] {f.question[:60]}"
        print(msg)
        if args.strict_queue:
            ok = False
            print("  FAIL strict-queue: pending failures must be fixed or resolved", file=sys.stderr)
    else:
        print("  OK  failure queue empty")

    if ok:
        print("\nAll analytics pre-deploy checks passed.")
        return 0
    print("\nAnalytics pre-deploy checks FAILED.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
