---
type: BigQuery Table
id: lms_collections
database: lms
table: collections
---

# LMS collections

Fee payments recorded against student admissions.

## Key columns

- `amount` — rupees; divide by 100000 for lakhs in answers
- `date_time` — receipt date; filter with `DATE_FORMAT(date_time,'%Y-%m')`
- `center_id` — branch filter
- `payment_type` — exclude `refund_payment` for net collection

## Joins

`collections.admission_id = student_admissions.id`

## Related metrics

- collection_kpi, collection_monthly, branch_wise_collection
- avg_collection_per_transaction, branch_collection_compare
