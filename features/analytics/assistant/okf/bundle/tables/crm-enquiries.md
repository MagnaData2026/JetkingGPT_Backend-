---
type: BigQuery Table
id: crm_enquiries
database: crm
table: enquiries
---

# CRM enquiries (leads)

Marketing leads and enquiry pipeline.

## Key columns

- `branch_id` — links to `branch.id` (not LMS center_id)
- `status` — links to `inquiry_status.id`
- `created_at` — enquiry date

## Status names (inquiry_status.name)

- Enrolled, Registered, Cancelled, etc.

## Related metrics

- total_enquiries, marketing_enrolled_kpi, enquiry_status
- marketing_conversion_kpi, marketing_branch_leads
