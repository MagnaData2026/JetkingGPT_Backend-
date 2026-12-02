"""
Arbitration tuning — source weights validated against golden routing questions.

Run benchmark:
  cd backend && PYTHONPATH=. python -m features.analytics.assistant.intent.arbitration_config
"""
from __future__ import annotations

from features.analytics.assistant.intent.production_misroutes import PRODUCTION_MISROUTES

# Higher = more trusted when raw scores are comparable
SOURCE_WEIGHTS: dict[str, float] = {
    "rules": 0.70,
    "okf_rag": 0.82,
    "catalog_lexical": 0.86,
    "catalog_llm": 0.94,
    "llm": 0.58,
}

AGREEMENT_BOOST = 0.25
RULES_OVERRIDE_MAX_CONFIDENCE = 0.65

# Core golden set (fast CI)
GOLDEN_ROUTING_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    ("what is average fee collected per payment", "collection", "avg_collection_per_transaction"),
    ("Average collection amount per transaction last 12 months", "collection", "avg_collection_per_transaction"),
    ("average revenue per student", "student", "avg_revenue_student"),
    ("How many refund transactions last 12 months?", "collection", "refunds"),
    ("total write offs", "collection", "writeoffs"),
    ("How many total enquiries?", "marketing", "total_enquiries"),
    ("How many enrolled?", "marketing", "marketing_enrolled_kpi"),
    ("Compare collection of Balasore and Wakad last 12 months", "collection", "branch_collection_compare"),
    ("Top 10 courses by enrollment", "course-revenue", "course_enrollment"),
    ("Which are top courses by revenue?", "course-revenue", "course_top_revenue"),
    ("Top 5 centres by pending payment from dropouts", "student", "branch_wise_dropout"),
    ("total discount amount in lakhs", "collection", "discount_fees"),
    ("fee structure lumpsum vs emi", "collection", "fee_structure"),
    ("monthly collection trend", "collection", "collection_monthly"),
    ("Total collection", "collection", "collection_kpi"),
    ("How many dropouts?", "student", "dropout_baddebt"),
    ("Show enquiry count by status name", "marketing", "enquiry_status"),
    ("leads by branch", "marketing", "marketing_branch_leads"),
    ("How many active students?", "student", "active_students"),
    ("Collection this month", "collection", "collection_this_month"),
    ("What is lead conversion?", "marketing", "marketing_conversion_kpi"),
    ("How many leads were cancelled?", "marketing", "marketing_cancelled_kpi"),
    ("pending dues outstanding", "collection", "pending_dues"),
    ("Top performing branch", "student", "branch_wise_enrollment"),
    ("How many total students?", "student", "total_students"),
    ("What is the center capacity?", "student", "batch_capacity"),
    ("what is the count of centre capacity", "student", "batch_capacity"),
)

# Extended production / transcript questions
EXTENDED_ROUTING_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    ("How many active students are there?", "student", "active_students"),
    ("Total collections this month", "collection", "collection_this_month"),
    ("Marketing leads vs conversions", "marketing", "marketing_conversion_kpi"),
    ("What is the previous bad debt amount in lakhs?", "student", "prev_dropout_baddebt"),
    ("How many leads?", "marketing", "total_enquiries"),
    ("How many new students?", "student", "new_students"),
    ("How many previous students?", "student", "prev_students"),
    ("previous students", "student", "prev_students"),
    ("How many prev students?", "student", "prev_students"),
    ("Top branch by collection", "collection", "branch_wise_collection"),
    ("revenue by course type", "course-revenue", "course_type_revenue"),
    ("how many payment types", "collection", "collection_payment_types"),
    ("new dropouts", "student", "new_dropout_baddebt"),
    ("bad debt recovered", "student", "bad_debt_recovered"),
    ("How many registered leads?", "marketing", "marketing_registered_kpi"),
    ("monthly leads trend", "marketing", "marketing_monthly_leads"),
    ("distinct payment types", "collection", "collection_payment_types"),
    ("Top 5 branches by average revenue per student", "student", "branch_wise_avg_revenue"),
    ("which branch has highest batch capacity", "student", "branch_wise_capacity"),
    ("How many refund transactions?", "collection", "refunds"),
    ("how many total enquiries in the last 12 months", "marketing", "total_enquiries"),
    ("enrolled leads count", "marketing", "marketing_enrolled_kpi"),
    ("overall batch capacity", "student", "batch_capacity"),
    ("what is the total count of centre capacity", "student", "batch_capacity"),
    ("yoy collection", "collection", "yoy_collection"),
    ("collection centre wise", "collection", "collection_centre_wise"),
    ("new students month wise vs last year", "student", "student_monthly_comparison"),
    ("break even point summary", "bep", "bep_kpi"),
    ("how much was refunded last year", "collection", "refunds"),
    ("write off amount", "collection", "writeoffs"),
    ("top courses by revenue not enrollment", "course-revenue", "course_top_revenue"),
    ("average fee per payment", "collection", "avg_collection_per_transaction"),
    ("How many total enquiries were received this month?", "marketing", "total_enquiries"),
    ("What is BEP?", "bep", "bep_kpi"),
    ("What is centre capacity for New Vashi", "student", "batch_capacity"),
    # ── Added for broadened phrase/alias coverage (accuracy hardening pass) ──
    ("how many enquiries got cancelled", "marketing", "marketing_cancelled_kpi"),
    ("how many leads are registered", "marketing", "marketing_registered_kpi"),
    ("how many new dropouts", "student", "new_dropout_baddebt"),
    ("new students this month vs last year", "student", "student_monthly_comparison"),
    ("how much collected this month", "collection", "collection_this_month"),
    ("what payment types are used", "collection", "collection_payment_types"),
    ("collection trend by month", "collection", "collection_monthly"),
    ("collection breakdown by all centres", "collection", "collection_centre_wise"),
    ("collection compared to last year", "collection", "yoy_collection"),
    ("lumpsum or emi split", "collection", "fee_structure"),
    ("revenue split by program type", "course-revenue", "course_type_revenue"),
    ("what is the average revenue per student", "student", "avg_revenue_student"),
    ("how much was written off", "collection", "writeoffs"),
    ("how many enquiries do we have", "marketing", "total_enquiries"),
    ("how many students are currently active", "student", "active_students"),
    ("how much fee has been collected", "collection", "collection_kpi"),
    ("how many leads converted to enrolled", "marketing", "marketing_enrolled_kpi"),
    ("how much was refunded", "collection", "refunds"),
    ("how much concession was given", "collection", "discount_fees"),
    ("which courses have most students", "course-revenue", "course_enrollment"),
    ("which courses earn the most", "course-revenue", "course_top_revenue"),
    ("show me the bep numbers", "bep", "bep_kpi"),
)

ALL_ROUTING_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    GOLDEN_ROUTING_QUESTIONS + EXTENDED_ROUTING_QUESTIONS
)

GOLDEN_PARITY_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("How many total enquiries?", "marketing"),
    ("How many enrolled?", "marketing"),
    ("what is average fee collected per payment", "collection"),
    ("Average collection amount per transaction last 12 months", "collection"),
    ("How many refund transactions last 12 months?", "collection"),
    ("Compare collection of Balasore and Wakad last 12 months", "collection"),
    ("Top 10 courses by enrollment", "course-revenue"),
    ("Which are top courses by revenue?", "course-revenue"),
    ("How many active students?", "student"),
    ("Total collection", "collection"),
    ("How many dropouts?", "student"),
    ("Total collections this month", "collection"),
    ("collection centre wise", "collection"),
    ("How many leads were cancelled?", "marketing"),
    ("Top 5 centres by pending payment from dropouts", "student"),
    ("How many total students?", "student"),
    ("What is the center capacity?", "student"),
    ("What is BEP?", "bep"),
    ("How many new students?", "student"),
    ("what is average fee collected per payment", "collection"),
)


def run_pipeline_accuracy_benchmark(
    questions: tuple[tuple[str, str, str], ...] | None = None,
) -> tuple[float, list[tuple[str, str, str, str]]]:
    """
    End-to-end: routing intent + dashboard parity when data exists.
    Returns (accuracy_ratio, failures).
    """
    from features.analytics.api.chat import AnalyticsChatRequest, AnalyticsFilters, run_analytics_pipeline

    class FakeBedrock:
        pass

    failures: list[tuple[str, str, str, str]] = []
    cases = questions or ALL_ROUTING_QUESTIONS
    total = len(cases)
    ok = 0
    for q, dash, expected in cases:
        result = run_analytics_pipeline(
            AnalyticsChatRequest(question=q, dashboard=dash, filters=AnalyticsFilters()),
            FakeBedrock(),
            [],
        )
        d = result.get("debug") or {}
        intent = d.get("intent")
        route_ok = intent == expected
        parity_ok = d.get("parity_ok")
        has_rows = d.get("row_count", 0) > 0
        src = str(d.get("sql_source", ""))
        if route_ok:
            if has_rows and src.startswith("dashboard") and parity_ok is False:
                failures.append((q, expected, intent, f"parity_fail:{d.get('parity_note')}"))
            else:
                ok += 1
        else:
            failures.append((q, expected, intent or "?", "route_fail"))
    return (ok / total if total else 1.0, failures)


def run_routing_benchmark(
    questions: tuple[tuple[str, str, str], ...] | None = None,
) -> list[tuple[str, str, str, str]]:
    """Returns failures as (question, expected, actual, source)."""
    from features.analytics.assistant.intent.layer import classify_intent
    from features.analytics.api.chat import _normalize_question

    class FakeBedrock:
        pass

    failures: list[tuple[str, str, str, str]] = []
    for q, dash, expected in questions or ALL_ROUTING_QUESTIONS:
        intent, source, _ = classify_intent(FakeBedrock(), _normalize_question(q), dash, q)
        if intent != expected:
            failures.append((q, expected, intent, source))
    return failures


def run_misroute_benchmark() -> list[tuple[str, str, str, str]]:
    """Ensure every documented production misroute now routes to correct_metric."""
    from features.analytics.assistant.intent.layer import classify_intent
    from features.analytics.api.chat import _normalize_question

    class FakeBedrock:
        pass

    failures: list[tuple[str, str, str, str]] = []
    for m in PRODUCTION_MISROUTES:
        intent, source, _ = classify_intent(
            FakeBedrock(), _normalize_question(m.question), m.dashboard, m.question,
        )
        if intent != m.correct_metric:
            failures.append((m.question, m.correct_metric, intent, source))
        elif intent == m.wrong_metric:
            failures.append((m.question, m.correct_metric, m.wrong_metric, "still_wrong"))
    return failures


if __name__ == "__main__":
    routing_fails = run_routing_benchmark()
    misroute_fails = run_misroute_benchmark()
    total = len(ALL_ROUTING_QUESTIONS)
    print(f"Routing benchmark: {total - len(routing_fails)}/{total} passed")
    for q, exp, act, src in routing_fails:
        print(f"  ROUTE FAIL {q!r}: expected {exp}, got {act} ({src})")
    print(f"Misroute registry: {len(PRODUCTION_MISROUTES) - len(misroute_fails)}/{len(PRODUCTION_MISROUTES)} passed")
    for q, exp, act, src in misroute_fails:
        print(f"  MISROUTE FAIL {q!r}: expected {exp}, got {act} ({src})")
    if routing_fails or misroute_fails:
        raise SystemExit(1)
