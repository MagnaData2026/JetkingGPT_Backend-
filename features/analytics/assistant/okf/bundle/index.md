---
type: Index
title: Jetking Analytics OKF Bundle
---

# Jetking Analytics Knowledge Bundle

Open Knowledge Format (OKF) bundle for the analytics assistant.

## Contents

- `metrics/` — verified KPI and chart metric definitions
- `tables/` — LMS and CRM table semantics
- `mappings/` — cross-database branch and field mappings

## Consumption rules

1. Route questions to exactly one metric id from `metrics/`.
2. Use `database` frontmatter (`lms` or `crm`) to pick the SQL builder.
3. Never invent numbers — use dashboard loaders referenced by each metric.
4. Apply `not_same_as` anti-patterns when disambiguating similar metrics.
