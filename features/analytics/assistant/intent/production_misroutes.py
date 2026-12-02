"""
Production misroute registry — every known wrong routing fixed in code.

Add a row when users report a misroute in production:
  question, dashboard, wrong_metric, correct_metric, note

Tests in test_production_misroutes.py assert correct_metric wins.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProductionMisroute:
    question: str
    dashboard: str
    correct_metric: str
    wrong_metric: str
    note: str = ""


# Each entry documents a real production bug and its fix
PRODUCTION_MISROUTES: tuple[ProductionMisroute, ...] = (
    ProductionMisroute(
        "what is average fee collected per payment",
        "collection",
        "avg_collection_per_transaction",
        "avg_revenue_student",
        "Rules picked per-student avg; OKF+catalog override",
    ),
    ProductionMisroute(
        "Average collection amount per transaction last 12 months",
        "collection",
        "avg_collection_per_transaction",
        "collection_monthly",
        "Monthly trend confused with per-txn average",
    ),
    ProductionMisroute(
        "How many refund transactions last 12 months?",
        "collection",
        "refunds",
        "total_enquiries",
        "'How many' triggered CRM leads",
    ),
    ProductionMisroute(
        "Compare collection of Balasore and Wakad last 12 months",
        "collection",
        "branch_collection_compare",
        "collection_kpi",
        "Named branch compare vs total collection",
    ),
    ProductionMisroute(
        "Which are top courses by revenue?",
        "course-revenue",
        "course_top_revenue",
        "course_enrollment",
        "Revenue vs enrollment ranking",
    ),
    ProductionMisroute(
        "Top 5 centres by pending payment from dropouts",
        "student",
        "branch_wise_dropout",
        "branch_wise_enrollment",
        "Dropout pending payment vs enrollment",
    ),
    ProductionMisroute(
        "How many enrolled?",
        "marketing",
        "marketing_enrolled_kpi",
        "total_enquiries",
        "Enrolled-only vs all leads",
    ),
    ProductionMisroute(
        "Total collections this month",
        "collection",
        "collection_this_month",
        "avg_collection_per_transaction",
        "'Collections' + OKF per-payment aliases",
    ),
    ProductionMisroute(
        "collection centre wise",
        "collection",
        "collection_centre_wise",
        "branch_collection_compare",
        "'centre' token matched branch names spuriously",
    ),
    ProductionMisroute(
        "Show branch-wise collection comparison for this quarter",
        "collection",
        "collection_centre_wise",
        "branch_collection_compare",
        "Branch-wise all-centre breakdown, not named pair compare",
    ),
    ProductionMisroute(
        "How many active students?",
        "student",
        "active_students",
        "student_kpi",
        "Generic student KPI vs active count",
    ),
    ProductionMisroute(
        "total discount amount in lakhs",
        "collection",
        "discount_fees",
        "fee_structure",
        "Discount total vs lumpsum/EMI split",
    ),
    ProductionMisroute(
        "fee structure lumpsum vs emi",
        "collection",
        "fee_structure",
        "discount_fees",
        "Fee structure vs discount amount",
    ),
    ProductionMisroute(
        "Show enquiry count by status name",
        "marketing",
        "enquiry_status",
        "total_enquiries",
        "Status breakdown vs total count",
    ),
    ProductionMisroute(
        "write off amount",
        "collection",
        "writeoffs",
        "refunds",
        "Write-offs vs refunds",
    ),
    ProductionMisroute(
        "how much was refunded last year",
        "collection",
        "refunds",
        "writeoffs",
        "Refunds vs write-offs",
    ),
    ProductionMisroute(
        "How many total enquiries were received this month?",
        "marketing",
        "total_enquiries",
        "enrollment_this_month",
        '"how many" in student_count sig matched before enquiry',
    ),
    ProductionMisroute(
        "How many total students?",
        "student",
        "total_students",
        "active_students",
        "'total student' was in active_student sig — total vs net active",
    ),
    ProductionMisroute(
        "What is the center capacity?",
        "student",
        "batch_capacity",
        "branch_wise_capacity",
        "'center' in capacity KPI was treated as branch breakdown",
    ),
    ProductionMisroute(
        "what is the total count of centre capacity",
        "student",
        "batch_capacity",
        "total_students",
        "'count' + 'centre' misrouted to total students",
    ),
    ProductionMisroute(
        "What is BEP?",
        "bep",
        "bep_kpi",
        "avg_collection_per_transaction",
        "BEP tab question misrouted to collection avg",
    ),
)
