#!/usr/bin/env python3
"""
Record a production failure for the analytics assistant improvement queue.

Examples:
  python scripts/collect_failed_question.py \\
    --question "how many refunds" --dashboard collection \\
    --got total_enquiries --expected refunds --note "user report"

  python scripts/collect_failed_question.py --from-debug response_debug.json

  python scripts/collect_failed_question.py --list

  python scripts/collect_failed_question.py --resolve abc123def456
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from features.analytics.assistant.qa.failed_questions import (  # noqa: E402
    FailedQuestion,
    add_failure,
    load_queue,
    pending_failures,
    resolve_failure,
    from_debug_payload,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Collect analytics assistant production failures")
    p.add_argument("--question", help="User question text")
    p.add_argument("--dashboard", default="all", help="Dashboard tab (student, collection, ...)")
    p.add_argument("--got", dest="wrong_metric", help="Metric the assistant routed to (wrong)")
    p.add_argument("--expected", dest="correct_metric", default="", help="Correct metric id")
    p.add_argument("--note", default="", help="What went wrong")
    p.add_argument("--from-debug", metavar="FILE", help="JSON file with {question, dashboard, debug}")
    p.add_argument("--list", action="store_true", help="List pending failures")
    p.add_argument("--resolve", metavar="ID", help="Mark a queued failure as fixed")
    p.add_argument("--snippet", metavar="ID", help="Print ProductionMisroute snippet for an item")
    args = p.parse_args()

    if args.list:
        pending = pending_failures()
        if not pending:
            print("No pending failures in queue.")
            return 0
        for f in pending:
            print(f"[{f.id}] {f.dashboard!r} | got={f.wrong_metric} expected={f.correct_metric or '?'}")
            print(f"  Q: {f.question}")
            if f.note:
                print(f"  note: {f.note}")
        return 0

    if args.resolve:
        ok = resolve_failure(args.resolve)
        if not ok:
            print(f"Unknown id: {args.resolve}", file=sys.stderr)
            return 1
        print(f"Marked {args.resolve} as fixed.")
        return 0

    if args.snippet:
        for f in load_queue():
            if f.id == args.snippet:
                print(f.to_misroute_snippet())
                return 0
        print(f"Unknown id: {args.snippet}", file=sys.stderr)
        return 1

    if args.from_debug:
        raw = json.loads(Path(args.from_debug).read_text(encoding="utf-8"))
        debug = raw.get("debug", raw)
        fq = from_debug_payload(
            debug,
            raw.get("question", debug.get("question_asked", "")),
            raw.get("dashboard", debug.get("dashboard", "all")),
        )
        if args.wrong_metric:
            fq.wrong_metric = args.wrong_metric
        if args.correct_metric:
            fq.correct_metric = args.correct_metric
        if args.note:
            fq.note = args.note
    elif args.question and args.wrong_metric:
        fq = FailedQuestion(
            question=args.question,
            dashboard=args.dashboard,
            wrong_metric=args.wrong_metric,
            correct_metric=args.correct_metric or "",
            note=args.note,
        )
    else:
        p.error("Provide --question + --got, or --from-debug, or --list/--resolve")

    added = add_failure(fq)
    print(f"Queued failure [{added.id}]")
    print(f"  question: {added.question}")
    print(f"  wrong: {added.wrong_metric}  expected: {added.correct_metric or '(fill in)'}")
    if added.correct_metric:
        print("\nPaste into production_misroutes.py after fix:\n")
        print(added.to_misroute_snippet())
    else:
        print("\nAfter you know the correct metric, add to production_misroutes.py and run:")
        print(f"  python scripts/collect_failed_question.py --snippet {added.id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
