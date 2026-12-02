"""
Analytics DB module — read-only queries against LMS/CRM MySQL databases.

This module is a re-export facade: the real code lives in the sibling modules
below (split out of a single 2100+ line file for maintainability). Existing
call sites (`import ... db as analytics_db; analytics_db.get_collection_data(...)`)
keep working unchanged because every public AND internal name previously
defined here is re-exported with the exact same name.

  db_connection.py     — LMS/CRM MySQL config, connect-with-retry, config detection
  branch_mapping.py    — LMS<->CRM branch/centre name+id mapping, branch/month filters
  dashboard_loaders.py — big per-dashboard-tab aggregate loaders (Collection, Student, ...)
  assistant_queries.py — narrow chat-assistant-specific query helpers
"""
from features.analytics.core.db_connection import (  # noqa: F401
    LMS_CONFIG,
    CRM_CONFIG,
    AnalyticsDbNotConfiguredError,
    _db_config,
    _is_db_configured,
    lms_db_configured,
    crm_db_configured,
    _require_lms_db,
    _require_crm_db,
    _connect_with_retry,
    _conn,
    _crm_conn,
)
from features.analytics.core.branch_mapping import (  # noqa: F401
    _normalize_branch_name,
    _load_crm_branch_maps,
    _crm_branch_id_for_lms_name,
    lms_center_ids_to_crm_branch_ids,
    _crm_branch_clause,
    lookup_center_by_keyword,
    short_branch_name,
    find_centers_in_question,
    get_branches,
    get_available_months,
    get_latest_record_timestamps,
)
from features.analytics.core.dashboard_loaders import (  # noqa: F401
    centers_from_branch_ids,
    get_branch_collection_compare_rows,
    get_branch_metric_compare_rows,
    get_batches_for_centers,
    get_collection_data,
    get_collection_kpi_detail,
    get_student_data,
    get_student_comparison_series,
    get_student_kpi_detail,
    get_course_revenue_data,
    get_course_revenue_kpi_detail,
    get_marketing_data,
    get_marketing_kpi_detail,
    get_bep_data,
    get_bep_kpi_detail,
    get_comparison_data,
)
from features.analytics.core.assistant_queries import (  # noqa: F401
    _assistant_months,
    _branch_clause_lms,
    get_branch_enrollment_rows,
    get_branch_dropout_rows,
    get_branch_recovered_rows,
    get_payment_type_rows,
    get_branch_avg_revenue_rows,
    get_branch_batch_capacity_rows,
    get_course_enrollment_rows,
    get_course_revenue_rows,
    get_pending_dues_row,
    get_refunds_row,
    get_yoy_collection_row,
    get_this_month_collection_row,
    get_avg_collection_per_transaction_row,
    get_this_month_enrollment_row,
    get_this_month_marketing_row,
    fetch_collection_centre_wise_rows,
    _crm_month_clause,
    fetch_total_enquiries_rows,
    fetch_marketing_enrolled_rows,
)
