---
type: Metric
id: avg_collection_per_transaction
metric_id: avg_collection_per_transaction
database: lms
title: Average collection amount per transaction
---

# Average collection amount per transaction

Mean fee amount per **collection transaction** — total collection divided by transaction count.

## Aliases / synonyms

- average fee collected per payment
- average collection per txn
- mean amount per collection transaction
- avg payment size
- average receipt amount
- fee collected per payment

## Example questions

- What is average fee collected per payment?
- Average collection amount per transaction last 12 months
- Mean collection per transaction
- How much is collected on average per payment?

## Not the same as

- **avg_revenue_student** — per enrolled student, not per payment transaction
- **collection_monthly** — trend by month, not a single average
- **collection_kpi** — total collection sum, not average per txn
- **branch_wise_collection** — grouped by branch, not transaction average

## Database

LMS `collections` table. Exclude `refund_payment` payment type for net collection.
