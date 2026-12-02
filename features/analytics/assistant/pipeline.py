"""
Analytics assistant orchestrator — OKF + RAG + catalog + semantic + validation.

Architecture:
  User Question
    → Intent Layer (rules + OKF RAG + catalog + LLM)
    → Semantic Layer (CRM/LMS mapping + SQL builders / dashboard loaders)
    → Dashboard Validation (parity check)
    → Final Answer (deterministic formatter)
"""
from __future__ import annotations

import logging
from typing import Any

from features.analytics.assistant.intent.layer import classify_intent
from features.analytics.assistant.semantic.layer import run_semantic_layer


def run_pipeline(req, bedrock, history: list, session_context: dict | None = None) -> dict[str, Any]:
    """Full pipeline — called from analytics_chat.run_analytics_pipeline."""
    from main import (
        _format_analytics_answer,
        _format_rows_generic,
        _make_json_safe,
        _run_query,
    )
    from features.analytics.api.chat import (
        AnalyticsChatRequest,
        _classify_intent_rules,
        _normalize_question,
        normalize_and_canonicalize,
        _unknown_response,
    )
    from features.analytics.core.coherence import (
        needs_detail_answer,
        refine_intent,
        rows_match_question,
    )
    from features.analytics.core.intent import build_structured_intent, disambiguation_answer
    from features.analytics.core.metrics import parse_filters, resolve_intent
    from features.analytics.core.time import EffectiveFilters
    from features.analytics.core.validate import build_parity_debug, enforce_dashboard_parity

    debug: dict[str, Any] = {
        "dashboard": req.dashboard,
        "filters": req.filters.model_dump(),
        "pipeline": "okf_rag_catalog_semantic_v1",
    }

    raw_question = req.question.strip()
    from features.analytics.core.conversation import resolve_question_with_history

    routing_question, display_question, is_followup = resolve_question_with_history(
        raw_question, history, _normalize_question,
    )
    from features.analytics.core.conversation import (
        followup_inherit_context,
        followup_should_keep_prior_intent,
    )
    inherited = followup_inherit_context(display_question, session_context) if is_followup else {}
    if inherited:
        debug["followup_inherited"] = {
            k: inherited[k] for k in ("branch_ids", "months", "prior_intent") if k in inherited
        }
    normalized = normalize_and_canonicalize(routing_question, req.dashboard)
    # For follow-ups, `routing_question` is a synthetic "previous question: X
    # follow-up: Y (answer using the same metric...)" wrapper built to give the
    # classifier context — but that scaffolding's own wording (e.g. "previous
    # question") can accidentally collide with real metric keywords (like
    # "previous" -> prev_students) when fed into the coherence-correction step
    # below. refine_intent should sanity-check against what the user actually
    # typed this turn, not synthetic wrapper text, so give it a clean version.
    refine_text = (
        normalize_and_canonicalize(display_question, req.dashboard)
        if is_followup else normalized
    )
    debug["is_followup"] = is_followup
    if is_followup:
        debug["followup_expanded_question"] = routing_question
    debug["canonical_question"] = normalized
    debug["normalized_question"] = normalized

    eff = EffectiveFilters.from_request(req.filters, normalized, req.dashboard)
    if inherited.get("months") and not eff.months:
        eff.months = inherited["months"]
        eff.period_label = eff.period_label or "prior period"
    eff_filters = eff.as_filter_obj()
    locked_branch_id = getattr(req, "locked_branch_id", None)
    if locked_branch_id:
        eff_filters.branches = [int(locked_branch_id)]
    debug["effective_months"] = eff.months
    debug["effective_branches"] = eff.branches
    debug["period_label"] = eff.period_label

    # ── Dashboard-level insight questions (summarize/overview/best-worst/etc.) ─
    # These don't map to a single catalog metric — route before KPI arbitration,
    # the same way detail-record questions bypass it below. Typo-corrected so
    # "summerize this dashboard" is understood the same as "summarize" (the
    # detector's own regex has no typo tolerance; _normalize_question does).
    from features.analytics.assistant.insights.detect import is_dashboard_insight_question

    typo_fixed_display = _normalize_question(display_question)

    if is_dashboard_insight_question(typo_fixed_display):
        from features.analytics.assistant.insights.summary import run_dashboard_insight

        # A branch named directly in the question ("...for Wakad branch") must
        # scope the data even when no UI filter was applied — mirrors the same
        # text-based branch resolution the KPI path below already does.
        if not eff_filters.branches:
            import features.analytics.core.db as analytics_db
            from features.analytics.core.metrics import _extract_branch_keyword

            centers = analytics_db.find_centers_in_question(display_question)
            if len(centers) == 1:
                eff_filters.branches = [int(centers[0]["id"])]
            else:
                kw = _extract_branch_keyword(display_question)
                center = analytics_db.lookup_center_by_keyword(kw) if kw else None
                if center:
                    eff_filters.branches = [int(center["id"])]
            if eff_filters.branches:
                debug["effective_branches"] = eff_filters.branches

        return run_dashboard_insight(display_question, req.dashboard, eff_filters, bedrock, debug)

    # ── Two-metric comparison questions ("difference between X and Y", ────────
    # "compare X with Y", "X versus Y branch-wise") — also don't map to a
    # single catalog metric. Returns None (falls through unchanged to normal
    # single-metric routing below) if it can't confidently resolve two
    # distinct real metrics, e.g. plain single-KPI questions are untouched.
    # Typo-corrected for the same reason as the insight check above.
    from features.analytics.assistant.compare.compare import run_metric_compare

    compare_result = run_metric_compare(typo_fixed_display, req.dashboard, eff_filters, bedrock, debug)
    if compare_result is not None:
        return compare_result

    # ── Branch-specific fast path (named centre keyword) ─────────────────────
    import features.analytics.core.db as analytics_db

    intent = "unknown"
    intent_source = "rules"
    intent_debug: dict[str, Any] = {}

    intent, intent_source, intent_debug = classify_intent(
        bedrock, normalized, req.dashboard, routing_question,
    )
    prior_intent = inherited.get("prior_intent")
    followup_forced_intent = False
    if is_followup and prior_intent and followup_should_keep_prior_intent(
        display_question, prior_intent, intent,
    ):
        intent = prior_intent
        intent_source = f"{intent_source}_followup_context"
        followup_forced_intent = True
    debug.update(intent_debug)

    structured = build_structured_intent(intent, normalized, req.dashboard, eff.period_label)
    disambig = disambiguation_answer(structured)
    if disambig:
        debug["intent"] = intent
        debug["intent_source"] = intent_source
        debug.update(structured.to_debug())
        return {"answer": disambig, "debug": debug}

    debug["intent"] = intent
    debug["intent_source"] = intent_source
    debug.update(structured.to_debug())

    # Coherence: generic branch compare → centre-wise when no named branches.
    # Skipped when the intent was just explicitly restored from a follow-up's
    # prior turn — re-scoring the bare follow-up text alone (e.g. "what about
    # last month?") can otherwise override a correct "keep the same metric"
    # decision into an unrelated metric that happens to score well on that
    # isolated fragment of text (same failure mode as the branch_specific /
    # branch_wise_* guard in refine_intent, but for follow-up-restored intents
    # generally, since prior_intent can be any metric).
    if not followup_forced_intent:
        coerced = refine_intent(refine_text, req.dashboard, intent)
        if coerced != intent:
            intent = coerced
            intent_source = f"{intent_source}_coherence"
            debug["intent"] = intent
            debug["intent_source"] = intent_source

    branch_ids, months = parse_filters(eff_filters)
    if inherited.get("branch_ids") and not branch_ids:
        branch_ids = inherited["branch_ids"]

    # Named branch in question — must filter data even when UI branch filter is empty
    from features.analytics.core.metrics import _extract_branch_keyword

    def _branch_ids_from_question(*texts: str) -> list[int] | None:
        for text in texts:
            if not text:
                continue
            centers = analytics_db.find_centers_in_question(text)
            if len(centers) == 1:
                return [int(centers[0]["id"])]
        for text in texts:
            if not text:
                continue
            kw = _extract_branch_keyword(text)
            if kw:
                center = analytics_db.lookup_center_by_keyword(kw)
                if center:
                    return [int(center["id"])]
        return None

    q_branch_ids = _branch_ids_from_question(
        display_question, routing_question, normalized,
    )
    if locked_branch_id:
        branch_ids = [int(locked_branch_id)]
        resolved_centers = analytics_db.centers_from_branch_ids(branch_ids)
    else:
        if q_branch_ids:
            branch_ids = q_branch_ids
        resolved_centers = analytics_db.find_centers_in_question(display_question)
        if not resolved_centers and is_followup:
            resolved_centers = analytics_db.find_centers_in_question(routing_question)
        if not resolved_centers and q_branch_ids:
            resolved_centers = analytics_db.centers_from_branch_ids(q_branch_ids)

    # List/detail questions — verified LMS/CRM row query (before KPI routing)
    from features.analytics.core.coherence import question_wants_detail_records
    from features.analytics.core.detail_query import fetch_detail_rows

    if question_wants_detail_records(routing_question):
        detail = fetch_detail_rows(routing_question, branch_ids, months)
        if detail is not None:
            db, rows = detail
            debug["intent"] = intent
            debug["intent_source"] = f"{intent_source}_detail_first"
            debug["sql_source"] = "verified_detail_lms_crm"
            debug["database_target"] = db
            debug["semantic_note"] = "detail_first"
            debug["used_db_explore"] = False
            debug["fallback_used"] = True
            debug["fallback_attempted"] = True
            debug["db_fallback_rows_count"] = len(rows)
            debug["branch_ids"] = branch_ids
            if months:
                debug["period_start"] = months[0]
                debug["period_end"] = months[-1]
            safe_rows = _make_json_safe(rows)
            debug["db"] = db
            debug["sql"] = f"detail:{db}"
            debug["row_count"] = len(safe_rows)
            debug["verified"] = True
            debug["question_asked"] = display_question
            if not safe_rows:
                answer = (
                    f"No matching records found for **{display_question}**"
                    f"{f' ({eff.period_label})' if eff.period_label else ''}."
                )
                debug["valid_empty_result"] = True
                debug["formatter"] = "detail_empty"
            else:
                from main import _format_rows_generic
                answer = _format_rows_generic(display_question, safe_rows)
                debug["formatter"] = "detail_records"
            return {"answer": answer, "debug": debug}

    # ── Semantic layer: LMS / CRM execution ─────────────────────────────────
    exec_result = run_semantic_layer(
        intent=intent,
        normalized=normalized,
        raw_question=routing_question,
        dashboard=req.dashboard,
        eff_filters=eff_filters,
        bedrock=bedrock,
        branch_ids=branch_ids,
        months=months,
        period_label=eff.period_label,
        intent_source=intent_source,
    )

    intent = exec_result.intent
    intent_source = exec_result.intent_source or intent_source
    db = exec_result.db
    sql = exec_result.sql
    rows = exec_result.rows
    debug["intent"] = intent
    debug["intent_source"] = intent_source
    debug["sql_source"] = exec_result.sql_source
    debug["semantic_note"] = exec_result.semantic_note
    debug["database_target"] = db
    debug["dashboard_source"] = exec_result.dashboard_source
    debug["dashboard_rows_count"] = exec_result.dashboard_rows_count
    debug["fallback_attempted"] = exec_result.fallback_attempted
    debug["fallback_used"] = exec_result.fallback_used
    debug["db_fallback_rows_count"] = exec_result.db_fallback_rows_count
    debug["used_db_explore"] = exec_result.used_db_explore
    if exec_result.fallback_used:
        debug["fallback_source"] = exec_result.sql_source

    if months:
        debug["period_start"] = months[0]
        debug["period_end"] = months[-1]
    debug["branch_ids"] = branch_ids
    resolved = resolved_centers
    if resolved:
        debug["resolved_centers"] = [
            analytics_db.short_branch_name(c["name"]) for c in resolved
        ]

    if (
        exec_result.semantic_note
        and exec_result.semantic_note.startswith("unhandled_intent")
        and not rows
    ):
        logging.error("Unhandled intent '%s'", intent)
        return _unknown_response(debug)

    if exec_result.semantic_note == "no_resolver" and not rows:
        return _unknown_response(debug)

    # ── Coherence re-fetch if row shape wrong ─────────────────────────────────
    # Also skipped for a follow-up-forced intent: rows_match_question checks
    # the CURRENT question's bare text against the intent, but a follow-up
    # like "what about last month?" has no metric keywords of its own by
    # design — the same reason the earlier refine_intent call is skipped.
    if not followup_forced_intent and rows and not rows_match_question(normalized, intent, rows, req.dashboard):
        corrected = refine_intent(refine_text, req.dashboard, intent)
        if corrected != intent:
            logging.info(
                "Analytics intent corrected %s -> %s for: %s",
                intent, corrected, display_question[:80],
            )
            intent = corrected
            intent_source = f"{intent_source}_coherence"
            debug["intent"] = intent
            debug["intent_source"] = intent_source
            exec_result = run_semantic_layer(
                intent=intent,
                normalized=normalized,
                raw_question=routing_question,
                dashboard=req.dashboard,
                eff_filters=eff_filters,
                bedrock=bedrock,
                branch_ids=branch_ids,
                months=months,
                period_label=eff.period_label,
                intent_source=intent_source,
            )
            db, sql, rows = exec_result.db, exec_result.sql, exec_result.rows
            debug["sql_source"] = exec_result.sql_source
            debug["dashboard_source"] = exec_result.dashboard_source
            debug["dashboard_rows_count"] = exec_result.dashboard_rows_count
            debug["fallback_attempted"] = exec_result.fallback_attempted
            debug["fallback_used"] = exec_result.fallback_used
            debug["db_fallback_rows_count"] = exec_result.db_fallback_rows_count
            if exec_result.fallback_used:
                debug["fallback_source"] = exec_result.sql_source

    # ── Detail / shape mismatch → verified LMS/CRM SQL (no LLM) ─────────────
    if (
        needs_detail_answer(normalized, intent, rows)
        and exec_result.semantic_note != "detail_first"
    ):
        from features.analytics.core.verified_fallback import run_verified_fallback

        fb = run_verified_fallback(
            intent, normalized, normalized, req.dashboard,
            branch_ids, months, eff_filters, prefer_detail=True,
        )
        if fb:
            db, sql, rows, fb_source = fb
            intent_source = f"{intent_source}_detail"
            debug["intent_source"] = intent_source
            debug["sql_source"] = fb_source
            debug["sql"] = sql[:500] if sql else ""
            debug["semantic_note"] = "verified_detail_fallback"
            debug["database_target"] = db

    if not rows and intent not in ("unknown", "db_explore"):
        debug["note"] = "query returned zero rows"

    # Last resort: direct LMS/CRM LLM query — never override verified dashboard/detail SQL
    from features.analytics.core.coherence import question_wants_detail_records

    _verified_src = str(exec_result.sql_source or "")
    _verified_note = str(exec_result.semantic_note or "")
    if (
        not rows
        and not exec_result.used_db_explore
        and bedrock
        and hasattr(bedrock, "converse")
        and intent not in ("unknown", "db_explore")
        and _verified_note != "detail_first"
        and not _verified_src.startswith(("dashboard", "verified"))
        and not question_wants_detail_records(routing_question)
    ):
        from features.analytics.api.chat import _attempt_db_explore

        explored = _attempt_db_explore(
            bedrock, routing_question, req.dashboard, branch_ids or [], months, eff.period_label,
        )
        if explored:
            db, sql, rows = explored
            intent = "db_explore"
            intent_source = f"{intent_source}_db_explore"
            debug["intent"] = intent
            debug["intent_source"] = intent_source
            debug["sql_source"] = "db_explore"
            debug["database_target"] = db
            debug["used_db_explore"] = True
            debug["fallback_used"] = True
            debug["fallback_attempted"] = True
            debug["semantic_note"] = "db_explore"
            debug["sql"] = sql[:500] if sql else ""
            exec_result.used_db_explore = True

    safe_rows = _make_json_safe(rows)
    debug["db"] = db
    debug["sql"] = sql[:500] if sql else ""
    debug["row_count"] = len(safe_rows)
    src = debug.get("sql_source") or ""
    debug["verified"] = (
        src.startswith("dashboard") or src.startswith("verified_")
    ) and intent != "db_explore"
    debug["question_asked"] = display_question

    # ── Dashboard validation (parity vs same loaders/APIs) — mandatory ────────
    parity = build_parity_debug(
        intent, safe_rows, routing_question, branch_ids, months,
        req.dashboard, debug.get("sql_source"),
        fallback_used=bool(debug.get("fallback_used")),
        fallback_attempted=bool(debug.get("fallback_attempted")),
        dashboard_rows_count=debug.get("dashboard_rows_count"),
    )
    safe_rows, parity = enforce_dashboard_parity(
        intent, safe_rows, routing_question, branch_ids, months,
        req.dashboard, debug.get("sql_source"), parity,
        fallback_attempted=bool(debug.get("fallback_attempted")),
    )
    debug.update(parity)
    debug["kpi_verified"] = parity.get("parity_ok") if debug.get("verified") else None
    if parity.get("parity_ok") is False:
        logging.warning(
            "Analytics parity mismatch intent=%s note=%s",
            intent, parity.get("parity_note"),
        )
        debug["failure_collect_cmd"] = (
            "python scripts/collect_failed_question.py "
            f'--question {display_question!r} --dashboard {req.dashboard!r} '
            f"--got {intent!r} --note {parity.get('parity_note') or 'parity_mismatch'!r}"
        )

    # ── Final answer ─────────────────────────────────────────────────────────
    if exec_result.semantic_note == "detail_first" and not safe_rows:
        answer = (
            f"No matching records found for **{display_question}**"
            f"{f' ({eff.period_label})' if eff.period_label else ''}."
        )
        debug["valid_empty_result"] = True
        debug["formatter"] = "detail_empty"
    elif not safe_rows and debug.get("fallback_attempted"):
        answer = "No data found for this question with the selected filters."
        debug["valid_empty_result"] = True
    else:
        answer = _format_analytics_answer(
            display_question, safe_rows, intent=intent, period_label=eff.period_label,
        )
        if not answer:
            debug["formatter"] = "generic"
            answer = _format_rows_generic(display_question, safe_rows)
        else:
            debug["formatter"] = "deterministic"

        if intent == "db_explore" and safe_rows and bedrock and hasattr(bedrock, "converse"):
            from features.analytics.api.chat import _maybe_explain

            explained = _maybe_explain(bedrock, display_question, safe_rows, history)
            if explained:
                answer = explained
                debug["formatter"] = "llm_explain_db_explore"

    if (
        parity.get("parity_required")
        and parity.get("parity_ok") is False
        and safe_rows
    ):
        answer = (
            f"{answer}\n\n"
            "_Note: Dashboard parity check did not match — verify against the dashboard UI._"
        )

    if not answer:
        answer = "Sorry, I could not generate an answer. Please rephrase your question."

    return {"answer": answer, "debug": debug}
