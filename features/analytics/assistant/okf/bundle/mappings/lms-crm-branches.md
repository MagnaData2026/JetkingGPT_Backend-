---
type: Mapping
id: lms_crm_branch_mapping
database: both
---

# LMS Centre ↔ CRM Branch Mapping

Jetking uses separate LMS and CRM databases. Branch names align 1:1 but IDs differ.

| System | Table | ID column | Name column |
|--------|-------|-----------|-------------|
| LMS | `centers` | `id` (center_id) | `name` |
| CRM | `branch` | `id` (branch_id) | `name` |

## Resolution

- UI branch filters use LMS `center_id`.
- CRM marketing metrics map via `analytics_db.lms_center_ids_to_crm_branch_ids()`.
- Exclude centres matching TEST or Dummy in rankings.

## When to use which DB

- **LMS**: collections, student admissions, dropouts, courses, batches, refunds, writeoffs
- **CRM**: enquiries, leads, campaigns, inquiry status, conversion KPIs
