import asyncio
import concurrent.futures
import datetime
import decimal
import json
import logging
import math
import os
import sys
import tempfile
import time
import traceback
import uuid

# On Windows, ProactorEventLoop (IOCP) has known SSL interference issues with
# Python 3.14 when boto3/botocore makes concurrent HTTPS calls.
# SelectorEventLoop avoids this.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import shared.config  # noqa: F401 — load backend/.env before feature imports

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from shared.bedrock_client import BedrockClient, verify_chat_model
from features.knowledge_base.s3_manager import S3Manager
from features.knowledge_base.agent import BankingAgent
import features.analytics.core.db as analytics_db
from features.analytics.api.chat import (
    AnalyticsChatRequest as PipelineChatRequest,
    AnalyticsFilters,
    run_analytics_pipeline,
)
from features.auth.guard import RoleAccessMiddleware
from features.auth.router import router as auth_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _make_json_safe(obj):
    """Recursively convert any value into a JSON-serializable type."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    if isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat()
    if isinstance(obj, decimal.Decimal):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, bytes):
        try:
            return obj.decode("utf-8")
        except UnicodeDecodeError:
            return obj.decode("cp1252", errors="ignore")
    if isinstance(obj, dict):
        return {str(k): _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(v) for v in obj]
    # Fallback: stringify
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)

app = FastAPI(title="Jetking SOP AI Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth_router)
app.add_middleware(RoleAccessMiddleware)

agent = None
s3 = S3Manager()
sessions: dict[str, list] = {}
analytics_sessions: dict[str, list] = {}   # conversation history for analytics chat
analytics_session_context: dict[str, dict] = {}  # last intent/filters per session for follow-ups
analytics_session_last_seen: dict[str, float] = {}  # last-activity timestamp per session_id
_ANALYTICS_SESSION_TTL_SECONDS = 60 * 60  # 1 hour of inactivity


def _evict_stale_analytics_sessions() -> None:
    """
    Drop analytics chat sessions untouched for over an hour.

    analytics_sessions/analytics_session_context are plain in-process dicts with
    no other eviction — without this they grow without bound for the life of the
    process (every session_id a browser tab has ever generated stays forever).
    """
    now = time.time()
    stale = [
        sid for sid, last in analytics_session_last_seen.items()
        if now - last > _ANALYTICS_SESSION_TTL_SECONDS
    ]
    for sid in stale:
        analytics_sessions.pop(sid, None)
        analytics_session_context.pop(sid, None)
        analytics_session_last_seen.pop(sid, None)
_analytics_bedrock: BedrockClient | None = None
_cached_files: list = []          # cache S3 file list — updated at startup & upload

# Single-thread executor: all blocking agent.chat() calls run in the SAME
# background thread, eliminating all thread-switching and SSL-pool conflicts.
_agent_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent")


def _loaded_document_names() -> list[str]:
    """Filenames actually stored in the policy documents table."""
    if not agent or "documents" not in agent.duckdb.tables:
        return []
    result = agent.duckdb.execute_query(
        "SELECT DISTINCT source FROM documents ORDER BY 1"
    )
    if not result.get("success"):
        return []
    return [str(row[0]) for row in result.get("rows") or [] if row and row[0]]


def _do_initialize():
    """Blocking: load all supported files into DuckDB."""
    global _cached_files
    agent.initialize()
    names = _loaded_document_names()
    try:
        listed = s3.list_all_files()
    except Exception:
        listed = []
    # Prefer the files that were actually loaded. A failed S3 list must not
    # wipe the sidebar back to 0 after the documents are already in DuckDB.
    _cached_files = names or listed or list(agent.duckdb.tables.keys())


def _do_index():
    """Backfill policy chunk embeddings for any DuckDB documents not yet in the vector index."""
    try:
        if not agent:
            return
        n = agent.build_policy_vector_index()
        chunks = agent.vector_store.policy_chunk_count()
        logging.info(
            "[VectorStore] Policy index ready — %d chunks total (%d backfilled this run)",
            chunks,
            n,
        )
    except Exception:
        logging.error("[VectorStore] Indexing failed:\n%s", traceback.format_exc())


@app.on_event("startup")
async def startup():
    global agent
    try:
        agent = BankingAgent()
        await asyncio.to_thread(_do_initialize)
        llm_check = await asyncio.to_thread(verify_chat_model)
        if llm_check.get("ok"):
            logging.info(
                "Agent ready — %d tables, LLM=%s",
                len(agent.duckdb.tables),
                llm_check.get("model_id"),
            )
        else:
            logging.error(
                "Agent loaded %d tables but LLM is NOT working: %s. "
                "Restart after setting BEDROCK_CHAT_MODEL_ID=apac.amazon.nova-pro-v1:0 in .env",
                len(agent.duckdb.tables),
                (llm_check.get("error") or "")[:200],
            )
    except Exception:
        logging.error("Startup failed:\n%s", traceback.format_exc())
        return

    # Start vector indexing in background — crashes here are caught inside _do_index
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _do_index)


@app.get("/health")
def health():
    tables = list(agent.duckdb.tables.keys()) if agent else []
    bedrock = agent.bedrock if agent else None
    llm = verify_chat_model() if agent else {"ok": False, "model_id": None, "error": "not initialized"}
    return {
        "status": "ok",
        "tables_loaded": len(_loaded_document_names()) or len(tables),
        "tables": tables,
        "chat_model": bedrock.chat_model_id if bedrock else None,
        "embed_model": bedrock.embed_model_id if bedrock else None,
        "llm_ok": llm.get("ok"),
        "llm_error": llm.get("error"),
        "vector_policy_chunks": (
            agent.vector_store.policy_chunk_count() if agent else 0
        ),
    }


@app.get("/files")
def list_files():
    """Return loaded policy filenames. Fall back to the S3 cache, then table names."""
    tables = list(agent.duckdb.tables.keys()) if agent else []
    names = _loaded_document_names()
    return {"files": names or _cached_files or tables, "tables": tables}


@app.get("/schema")
def get_schema():
    if not agent:
        raise HTTPException(503, "Agent not initialized")
    return {"schema": agent._schema}


@app.post("/reload")
async def reload():
    global agent, _cached_files
    try:
        agent = BankingAgent()
        await asyncio.to_thread(_do_initialize)
        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, _do_index)
        return {
            "message": "Reload complete",
            "tables_loaded": len(agent.duckdb.tables),
            "tables": list(agent.duckdb.tables.keys()),
        }
    except Exception as e:
        logging.error("Reload error:\n%s", traceback.format_exc())
        raise HTTPException(500, f"Reload failed: {e}")


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"


@app.post("/chat")
async def chat(req: ChatRequest):
    if not agent:
        raise HTTPException(503, "Agent not initialized yet — please wait")
    if not agent.duckdb.tables:
        raise HTTPException(503, "Data still loading — please wait a few seconds")
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    try:
        history = sessions.get(req.session_id, [])
        loop = asyncio.get_event_loop()
        result, new_history = await loop.run_in_executor(
            _agent_executor, agent.chat, req.question, history
        )
        sessions[req.session_id] = new_history[-20:]
        # Sanitize every value so FastAPI never chokes on NaN / datetime / Decimal
        safe = _make_json_safe(result)
        if isinstance(safe.get("answer"), str):
            from shared.text_display import ascii_safe_display
            safe["answer"] = ascii_safe_display(safe["answer"])
        return JSONResponse(content=safe)
    except Exception:
        logging.error("Chat error:\n%s", traceback.format_exc())
        raise HTTPException(
            500,
            "Sorry, I could not answer that right now. Please try again.",
        )


# ─── Analytics endpoints ─────────────────────────────────────────────────────

_ANALYTICS_EMPTY_STUDENT = {
    "kpis": {},
    "monthly_comparison": [],
    "bad_debt_chart": [],
    "quarterly_data": [],
    "attendance_by_centre": [],
}


def _analytics_db_unconfigured_response(empty_payload: dict):
    return {
        **empty_payload,
        "configured": False,
        "message": (
            "Analytics database is not configured. Set LMS_DB_* and CRM_DB_* in backend/.env."
        ),
    }


@app.get("/analytics/data-freshness")
def analytics_data_freshness():
    try:
        stamps = analytics_db.get_latest_record_timestamps()
        return {**stamps, "configured": True}
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Analytics data freshness unavailable: %s", e)
        return _analytics_db_unconfigured_response({"lms": None, "crm": None})
    except Exception as e:
        logging.error("Analytics data freshness error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


def _visible_branches(branches: list, authorization: str | None) -> list:
    from features.auth.guard import locked_centre_id
    from features.auth.service import session_from_header

    centre_id = locked_centre_id(session_from_header(authorization))
    if not centre_id:
        return branches
    return [branch for branch in branches if int(branch.get("id") or 0) == centre_id]


@app.get("/analytics/collection/filters")
def collection_filters(authorization: str | None = Header(default=None)):
    try:
        branches = _visible_branches(analytics_db.get_branches(), authorization)
        months   = analytics_db.get_available_months()
        return {"branches": branches, "months": months, "configured": True}
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Analytics filters unavailable: %s", e)
        return _analytics_db_unconfigured_response({"branches": [], "months": []})
    except Exception as e:
        logging.error("Analytics filters error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/batches")
def analytics_batches(centers: str = ""):
    try:
        center_ids = [int(c) for c in centers.split(",") if c.strip()] if centers else []
        return {"batches": analytics_db.get_batches_for_centers(center_ids)}
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Analytics batches unavailable: %s", e)
        return _analytics_db_unconfigured_response({"batches": []})
    except Exception as e:
        logging.error("Analytics batches error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


def _analytics_period(branches: str = "", months: str = "", date_from: str = "", date_to: str = "", batches: str = ""):
    branch_ids = [int(b) for b in branches.split(",") if b.strip()] if branches else None
    month_list = [m.strip() for m in months.split(",") if m.strip()] if months else None
    batch_ids = [int(b) for b in batches.split(",") if b.strip()] if batches else None
    return (
        branch_ids,
        month_list,
        (date_from or "").strip()[:10] or None,
        (date_to or "").strip()[:10] or None,
        batch_ids,
    )


@app.get("/analytics/student/data")
def student_data(branches: str = "", months: str = "", date_from: str = "", date_to: str = "", batches: str = ""):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_student_data(branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids)
        result["monthly_comparison"] = analytics_db.get_student_comparison_series(
            branch_ids, month_list, df, dt, batch_ids
        )
        return _make_json_safe(result)
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Student data unavailable: %s", e)
        return _analytics_db_unconfigured_response(_ANALYTICS_EMPTY_STUDENT)
    except Exception as e:
        logging.error("Student data error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/student/kpi-detail")
def student_kpi_detail(metric: str = "", branches: str = "", months: str = "", date_from: str = "", date_to: str = "", batches: str = ""):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_student_kpi_detail(metric, branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids)
        return _make_json_safe(result)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Student KPI detail unavailable: %s", e)
        return _analytics_db_unconfigured_response({"metric": metric, "title": "", "note": "", "columns": [], "rows": [], "totals": {}})
    except Exception as e:
        logging.error("Student KPI detail error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/course-revenue/data")
def course_revenue_data(branches: str = "", months: str = "", date_from: str = "", date_to: str = "", batches: str = ""):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_course_revenue_data(branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids)
        return _make_json_safe(result)
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Course revenue data unavailable: %s", e)
        return _analytics_db_unconfigured_response({"kpis": {}, "courses": [], "monthly_trend": []})
    except Exception as e:
        logging.error("Course revenue data error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/course-revenue/kpi-detail")
def course_revenue_kpi_detail(
    metric: str = "",
    branches: str = "",
    months: str = "",
    date_from: str = "",
    date_to: str = "",
    batches: str = "",
):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_course_revenue_kpi_detail(
            metric, branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids
        )
        return _make_json_safe(result)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Course revenue KPI detail unavailable: %s", e)
        return _analytics_db_unconfigured_response(
            {"metric": metric, "title": "", "note": "", "columns": [], "rows": [], "totals": {}}
        )
    except Exception as e:
        logging.error("Course revenue KPI detail error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/bep/data")
def bep_data(branches: str = "", months: str = "", date_from: str = "", date_to: str = "", batches: str = ""):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_bep_data(branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids)
        return _make_json_safe(result)
    except Exception as e:
        logging.error("BEP data error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/bep/kpi-detail")
def bep_kpi_detail(
    metric: str = "",
    branches: str = "",
    months: str = "",
    date_from: str = "",
    date_to: str = "",
    batches: str = "",
):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_bep_kpi_detail(
            metric, branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids
        )
        return _make_json_safe(result)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("BEP KPI detail unavailable: %s", e)
        return _analytics_db_unconfigured_response(
            {"metric": metric, "title": "", "note": "", "columns": [], "rows": [], "totals": {}}
        )
    except Exception as e:
        logging.error("BEP KPI detail error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/marketing/data")
def marketing_data(branches: str = "", months: str = "", date_from: str = "", date_to: str = "", batches: str = ""):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_marketing_data(branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids)
        return _make_json_safe(result)
    except Exception as e:
        logging.error("Marketing data error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/marketing/kpi-detail")
def marketing_kpi_detail(
    metric: str = "",
    branches: str = "",
    months: str = "",
    date_from: str = "",
    date_to: str = "",
    batches: str = "",
):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_marketing_kpi_detail(
            metric, branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids
        )
        return _make_json_safe(result)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Marketing KPI detail unavailable: %s", e)
        return _analytics_db_unconfigured_response(
            {"metric": metric, "title": "", "note": "", "columns": [], "rows": [], "totals": {}}
        )
    except Exception as e:
        logging.error("Marketing KPI detail error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/comparison/data")
def comparison_data(branches: str = "", months: str = "", date_from: str = "", date_to: str = "", batches: str = ""):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_comparison_data(branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids)
        return _make_json_safe(result)
    except Exception as e:
        logging.error("Comparison data error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/collection/data")
def collection_data(branches: str = "", months: str = "", date_from: str = "", date_to: str = "", batches: str = ""):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_collection_data(
            branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids, default_last_12=True
        )
        return _make_json_safe(result)
    except Exception as e:
        logging.error("Analytics data error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


@app.get("/analytics/collection/kpi-detail")
def collection_kpi_detail(
    metric: str = "",
    branches: str = "",
    months: str = "",
    date_from: str = "",
    date_to: str = "",
    batches: str = "",
):
    try:
        branch_ids, month_list, df, dt, batch_ids = _analytics_period(branches, months, date_from, date_to, batches)
        result = analytics_db.get_collection_kpi_detail(
            metric, branch_ids, month_list, filter_from=df, filter_to=dt, batch_ids=batch_ids
        )
        return _make_json_safe(result)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except analytics_db.AnalyticsDbNotConfiguredError as e:
        logging.warning("Collection KPI detail unavailable: %s", e)
        return _analytics_db_unconfigured_response(
            {"metric": metric, "title": "", "note": "", "columns": [], "rows": [], "totals": {}}
        )
    except Exception as e:
        logging.error("Collection KPI detail error:\n%s", traceback.format_exc())
        raise HTTPException(500, str(e))


class AnalyticsChatRequest(BaseModel):
    """Legacy shim — prefer analytics_chat.AnalyticsChatRequest."""
    question: str
    dashboard: str = "all"
    session_id: str = "analytics_default"
    filters: dict | None = None


_ANSWER_SYSTEM = """\
You are an expert analytics assistant for Jetking, an IT training institute.
You are given live data fetched directly from Jetking's LMS (api_smartrain) and CRM (crm_smartrain) databases.
Answer the user's question accurately using ONLY the data provided.

SCOPE RULE — answer precisely what was asked, nothing more:
- Address only the specific metric(s)/field(s) the question named. Do not add
  extra rows, related figures, interpretation, caveats, or recommendations
  the user did not ask for, even if they're present in the data.
- Only cover multiple fields when the question itself is broad (e.g. "give me
  a summary", "tell me about X") — a narrow question gets a narrow answer.

FORMATTING RULES:
- Use **bold** for all key numbers and labels (e.g. **₹12.5 L**, **Mumbai branch**)
- Use bullet points (- item) for lists of 2 or more items
- Use numbered list (1. 2. 3.) for rankings
- Add ## Heading when the answer has clearly separate sections
- Always use ₹ symbol for currency values
- Be concise — answer the question directly without padding
- If 0 rows were returned, say "No data found" and suggest the user try a broader date range

UNIT RULES — read the SQL column alias to determine the correct unit:
- Column alias ends in _lakhs → value is already in Lakhs → display as ₹X L (e.g. 4880.93 → **₹4,880.93 L**)
- Column alias ends in _K → value is already in Thousands → display as ₹X K (e.g. 36.85 → **₹36.85 K**)
- Column alias has _count, _students, _cnt, _leads, enrolled, registered → plain number, no ₹ symbol
- conversion_pct is already a percentage — append % (e.g. **93.4%**)
- NEVER re-scale or convert the numbers — SQL already applied the correct divisor
- Per-student averages are always in K (thousands), NOT in Lakhs — avg revenue per student = ₹36.85 K
- NEVER say data is missing when enrolled, conversion_pct, or other columns are present in the rows
"""


# ---------------------------------------------------------------------------
# PRE-VERIFIED QUERY LIBRARY  — intent-based matching, bypasses LLM entirely
# Format: (intent_tag, topic_signals, db, sql)
# Match: question must contain at least 1 topic_signal for the intent to fire.
# Intents are checked in order — first match wins.
# ---------------------------------------------------------------------------

# Signals grouped by topic (any substring match)
_SIG = {
    # collection / revenue / fee collected
    "collect": ["collect", "revenue", "fee paid", "amount paid", "fee collected", "total paid"],
    # student count / enrollment
    "student_count": ["student", "admission", "enroll", "how many", "total count"],
    # new students specifically
    "new_student": ["new student", "newly enrolled", "new admission", "new enroll"],
    # active students (explicit only — not "total students")
    "active_student": ["active student", "current student", "net active", "total active"],
    # dropout / bad debt
    "dropout": ["dropout", "drop out", "bad debt", "dropped", "cancelled"],
    # pending dues
    "pending": ["pending", "due", "outstanding", "overdue"],
    # monthly trend
    "monthly": ["monthly", "month wise", "month-wise", "each month", "per month", "trend", "month by month"],
    # top branches
    "branch": ["branch", "centre", "center", "location"],
    # courses
    "course": ["course", "program", "subject"],
    # average per student
    "avg_student": ["average", "avg", "per student"],
    # enquiry / leads (CRM)
    "enquiry": ["enquir", "lead", "prospect", "inquiry"],
    # enquiry status
    "enq_status": ["status", "breakup", "breakdown", "category", "stage"],
    # campaigns
    "campaign": ["campaign", "marketing spend", "ad spend"],
    # discount / fee structure
    "discount": ["discount", "fee structure", "total fee", "concession"],
    # writeoff
    "writeoff": ["writeoff", "write off", "write-off", "recovered", "recovery"],
    # year on year — only unambiguous YoY phrases, NOT generic "year" or "compare"
    "yoy": ["yoy", "last year vs", "vs last year", "previous year vs", "year on year", "year-on-year", "annual comparison", "yearly comparison", "this year vs last", "last 12 months vs"],
    # batch / capacity
    "batch": ["batch", "capacity", "seats"],
    # refund
    "refund": ["refund", "money back"],
    # course type
    "course_type": ["course type", "program type", "type of course"],
    # BEP / break-even
    "bep": ["bep", "break even", "break-even", "breakeven", "break even point"],
    # lead conversion
    "conversion": ["conversion", "convert", "converted", "converting"],
}

def _has(q: str, signals: list) -> bool:
    ql = (q or "").lower()
    return any(s in ql for s in signals)

# Pre-verified SQL for each intent
_SQL = {
    # _12M_START = first day of the month 11 months ago = matches dashboard's 12 full calendar months
    "total_collection":
        ("lms", "SELECT ROUND(SUM(COALESCE(amount,0))/100000,2) AS total_collection_lakhs, COUNT(*) AS transactions FROM collections WHERE deleted_at IS NULL AND date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND payment_type NOT IN ('refund_payment')"),
    "total_collection_alltime":
        ("lms", "SELECT ROUND(SUM(COALESCE(amount,0))/100000,2) AS total_collection_lakhs, COUNT(*) AS transactions FROM collections WHERE deleted_at IS NULL AND payment_type NOT IN ('refund_payment')"),
    "collection_this_month":
        ("lms", "SELECT DATE_FORMAT(CURDATE(),'%b %Y') AS month, ROUND(SUM(COALESCE(amount,0))/100000,2) AS collection_lakhs, COUNT(*) AS transactions FROM collections WHERE deleted_at IS NULL AND DATE_FORMAT(date_time,'%Y-%m')=DATE_FORMAT(CURDATE(),'%Y-%m') AND payment_type NOT IN ('refund_payment')"),
    "enrollment_this_month":
        ("lms", "SELECT DATE_FORMAT(CURDATE(),'%b %Y') AS month, COUNT(DISTINCT student_id) AS new_students FROM student_admissions WHERE deleted_at IS NULL AND DATE_FORMAT(created_at,'%Y-%m')=DATE_FORMAT(CURDATE(),'%Y-%m')"),
    "monthly_collection":
        ("lms", "SELECT DATE_FORMAT(date_time,'%Y-%m') AS month_key, DATE_FORMAT(date_time,'%b %Y') AS month, ROUND(SUM(COALESCE(amount,0))/100000,2) AS collection_lakhs FROM collections WHERE deleted_at IS NULL AND date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND payment_type NOT IN ('refund_payment') GROUP BY DATE_FORMAT(date_time,'%Y-%m'), DATE_FORMAT(date_time,'%b %Y') ORDER BY month_key"),
    "branch_collection":
        ("lms", "SELECT c.name AS branch, ROUND(SUM(COALESCE(co.amount,0))/100000,2) AS collection_lakhs, COUNT(DISTINCT sa.student_id) AS students FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id JOIN centers c ON sa.center_id=c.id WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND c.deleted_at IS NULL AND co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND co.payment_type NOT IN ('refund_payment') AND c.name NOT LIKE '%TEST%' AND c.name NOT LIKE '%Dummy%' GROUP BY c.id, c.name ORDER BY collection_lakhs DESC LIMIT 10"),
    "new_students":
        ("lms", "SELECT COUNT(DISTINCT student_id) AS new_students FROM student_admissions WHERE deleted_at IS NULL AND created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')"),
    "prev_students":
        ("lms", "SELECT COUNT(DISTINCT co.user_id) AS prev_students FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND sa.created_at < DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND co.payment_type NOT IN ('refund_payment','registration_payment')"),
    "active_students":
        ("lms", "SELECT COUNT(DISTINCT student_id) AS active_students FROM student_admissions WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20')"),
    "dropout_baddebt":
        ("lms", "SELECT COUNT(*) AS dropout_count, ROUND(SUM(COALESCE(pending_payment,0))/100000,2) AS bad_debt_lakhs FROM student_admissions WHERE deleted_at IS NULL AND status='4'"),
    "prev_dropout_baddebt":
        ("lms", "SELECT COUNT(*) AS prev_dropout_count, ROUND(SUM(COALESCE(pending_payment,0))/100000,2) AS prev_bad_debt_lakhs FROM student_admissions WHERE deleted_at IS NULL AND status='4' AND created_at < DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')"),
    "new_dropout_baddebt":
        ("lms", "SELECT COUNT(*) AS new_dropout_count, ROUND(SUM(COALESCE(pending_payment,0))/100000,2) AS new_bad_debt_lakhs FROM student_admissions WHERE deleted_at IS NULL AND status='4' AND created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')"),
    "bad_debt_recovered":
        ("lms", "SELECT COUNT(*) AS recovered_count, ROUND(SUM(COALESCE(amount,0))/100000,2) AS recovered_lakhs FROM writeoffs WHERE deleted_at IS NULL AND status=1"),
    "pending_dues":
        ("lms", "SELECT ROUND(SUM(COALESCE(pending_payment,0))/100000,2) AS pending_lakhs, COUNT(DISTINCT student_id) AS student_count FROM student_admissions WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20') AND pending_payment > 0"),
    "monthly_enrollment":
        ("lms", "SELECT DATE_FORMAT(created_at,'%Y-%m') AS month_key, DATE_FORMAT(created_at,'%b %Y') AS month, COUNT(DISTINCT student_id) AS students FROM student_admissions WHERE deleted_at IS NULL AND created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') GROUP BY DATE_FORMAT(created_at,'%Y-%m'), DATE_FORMAT(created_at,'%b %Y') ORDER BY month_key"),
    "branch_enrollment":
        ("lms", "SELECT c.name AS branch, COUNT(DISTINCT sa.student_id) AS students FROM student_admissions sa JOIN centers c ON sa.center_id=c.id WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL AND sa.created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND c.name NOT LIKE '%TEST%' AND c.name NOT LIKE '%Dummy%' GROUP BY c.id, c.name ORDER BY students DESC LIMIT 10"),
    "avg_revenue_student":
        ("lms", "SELECT ROUND(SUM(COALESCE(co.amount,0)) / COUNT(DISTINCT sa.student_id) / 1000, 2) AS avg_revenue_per_student_K FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND co.payment_type NOT IN ('refund_payment')"),
    "course_revenue":
        ("lms", "SELECT c.course AS course_name, ROUND(SUM(COALESCE(co.amount,0))/100000,2) AS revenue_lakhs, COUNT(DISTINCT sa.student_id) AS students FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id JOIN courses c ON sa.course_id=c.id WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND c.deleted_at IS NULL AND co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND co.payment_type NOT IN ('refund_payment') GROUP BY c.id, c.course ORDER BY revenue_lakhs DESC LIMIT 10"),
    "course_enrollment":
        ("lms", "SELECT c.course AS course_name, COUNT(DISTINCT sa.student_id) AS students FROM student_admissions sa JOIN courses c ON sa.course_id=c.id WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL AND sa.created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') GROUP BY c.id, c.course ORDER BY students DESC LIMIT 10"),
    "course_type_revenue":
        ("lms", "SELECT ct.type AS course_type, ROUND(SUM(COALESCE(co.amount,0))/100000,2) AS revenue_lakhs FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id JOIN courses c ON sa.course_id=c.id JOIN course_types ct ON c.course_type=ct.id WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND co.payment_type NOT IN ('refund_payment') GROUP BY ct.id, ct.type ORDER BY revenue_lakhs DESC"),
    "total_enquiries":
        ("crm", "SELECT COUNT(*) AS total_enquiries FROM enquiries WHERE created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')"),
    "marketing_conversion":
        ("crm", "SELECT COUNT(*) AS total_leads, SUM(CASE WHEN ins.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled, SUM(CASE WHEN ins.name='Registered' THEN 1 ELSE 0 END) AS registered, ROUND(SUM(CASE WHEN ins.name='Enrolled' THEN 1 ELSE 0 END)/COUNT(*)*100,1) AS conversion_pct FROM enquiries e LEFT JOIN inquiry_status ins ON e.status=ins.id WHERE e.created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')"),
    "marketing_conversion_this_month":
        ("crm", "SELECT DATE_FORMAT(CURDATE(),'%b %Y') AS month, COUNT(*) AS total_leads, SUM(CASE WHEN ins.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled, ROUND(SUM(CASE WHEN ins.name='Enrolled' THEN 1 ELSE 0 END)/COUNT(*)*100,1) AS conversion_pct FROM enquiries e LEFT JOIN inquiry_status ins ON e.status=ins.id WHERE DATE_FORMAT(e.created_at,'%Y-%m')=DATE_FORMAT(CURDATE(),'%Y-%m')"),
    "enquiry_status":
        ("crm", "SELECT ins.name AS status, COUNT(*) AS count FROM enquiries e JOIN inquiry_status ins ON e.status=ins.id WHERE e.created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') GROUP BY ins.id, ins.name ORDER BY count DESC"),
    "branch_enquiry":
        ("crm", "SELECT b.name AS branch, COUNT(*) AS enquiries FROM enquiries e JOIN branch b ON e.branch_id=b.id WHERE e.created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') GROUP BY b.id, b.name ORDER BY enquiries DESC LIMIT 10"),
    "monthly_enquiry":
        ("crm", "SELECT DATE_FORMAT(created_at,'%Y-%m') AS month_key, DATE_FORMAT(created_at,'%b %Y') AS month, COUNT(*) AS enquiries FROM enquiries WHERE created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') GROUP BY DATE_FORMAT(created_at,'%Y-%m'), DATE_FORMAT(created_at,'%b %Y') ORDER BY month_key"),
    "campaigns":
        ("crm", "SELECT COUNT(*) AS total_campaigns, ROUND(SUM(COALESCE(budget,0))/100000,2) AS total_budget_lakhs, ROUND(SUM(COALESCE(spent,0))/100000,2) AS total_spent_lakhs FROM campaigns"),
    "discount_fees":
        ("lms", "SELECT ROUND(SUM(COALESCE(total_fees,0))/100000,2) AS total_fee_lakhs, ROUND(SUM(COALESCE(discount_amount,0))/100000,2) AS discount_lakhs, ROUND(SUM(COALESCE(final_amount,0))/100000,2) AS net_fee_lakhs FROM student_admissions WHERE deleted_at IS NULL AND created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')"),
    "branch_dropout":
        ("lms", "SELECT c.name AS branch, COUNT(*) AS dropout_count, ROUND(SUM(COALESCE(sa.pending_payment,0))/100000,2) AS bad_debt_lakhs FROM student_admissions sa JOIN centers c ON sa.center_id=c.id WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL AND sa.status='4' AND c.name NOT LIKE '%TEST%' AND c.name NOT LIKE '%Dummy%' AND c.name NOT LIKE '%App Registration%' GROUP BY c.id,c.name HAVING bad_debt_lakhs>0 ORDER BY bad_debt_lakhs DESC LIMIT 15"),
    "branch_transaction_count":
        ("lms", "SELECT c.name AS branch, COUNT(*) AS transaction_count, ROUND(SUM(COALESCE(co.amount,0))/100000,2) AS collection_lakhs FROM collections co JOIN student_admissions sa ON co.admission_id=sa.id JOIN centers c ON sa.center_id=c.id WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND c.deleted_at IS NULL AND co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND co.payment_type NOT IN ('refund_payment') AND c.name NOT LIKE '%TEST%' AND c.name NOT LIKE '%Dummy%' GROUP BY c.id, c.name ORDER BY transaction_count DESC LIMIT 10"),
    "writeoffs":
        ("lms", "SELECT COUNT(*) AS writeoff_count, ROUND(SUM(COALESCE(amount,0))/100000,2) AS writeoff_lakhs FROM writeoffs WHERE deleted_at IS NULL"),
    "yoy_collection":
        ("lms", "SELECT ROUND(SUM(CASE WHEN date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') THEN COALESCE(amount,0) ELSE 0 END)/100000,2) AS this_year_lakhs, ROUND(SUM(CASE WHEN date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 23 MONTH),'%Y-%m-01') AND date_time < DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') THEN COALESCE(amount,0) ELSE 0 END)/100000,2) AS last_year_lakhs FROM collections WHERE deleted_at IS NULL AND payment_type NOT IN ('refund_payment')"),
    "batch_capacity":
        ("lms", "SELECT COUNT(*) AS active_batches, COALESCE(SUM(student_capacity),0) AS total_capacity FROM batches WHERE deleted_at IS NULL AND status='1'"),
    "refunds":
        ("lms", "SELECT ROUND(SUM(COALESCE(amount,0))/100000,2) AS refund_lakhs, COUNT(*) AS refund_count FROM refunds WHERE deleted_at IS NULL AND created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')"),
    "bep_summary":
        ("lms", "SELECT (SELECT COUNT(DISTINCT student_id) FROM student_admissions WHERE deleted_at IS NULL AND created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')) AS new_students, (SELECT COUNT(DISTINCT co2.user_id) FROM collections co2 JOIN student_admissions sa2 ON co2.admission_id=sa2.id WHERE co2.deleted_at IS NULL AND sa2.deleted_at IS NULL AND co2.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND sa2.created_at < DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND co2.payment_type NOT IN ('refund_payment','registration_payment')) AS prev_students, ROUND(SUM(COALESCE(co.amount,0))/100000,2) AS total_revenue_lakhs, COUNT(DISTINCT co.user_id) AS paying_students, ROUND(SUM(COALESCE(co.amount,0))/NULLIF(COUNT(DISTINCT co.user_id),0)/1000,2) AS rev_per_student_K, (SELECT COALESCE(SUM(student_capacity),0) FROM batches WHERE deleted_at IS NULL AND status='1') AS centre_capacity, (SELECT ROUND(SUM(COALESCE(pending_payment,0))/100000,2) FROM student_admissions WHERE deleted_at IS NULL AND status NOT IN ('4','8','11','20') AND pending_payment>0) AS rollover_lakhs FROM collections co WHERE co.deleted_at IS NULL AND co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01') AND co.payment_type NOT IN ('refund_payment','registration_payment')"),
}


import re as _re

# Month names and date patterns — if present, question needs LLM (specific date range)
_DATE_PATTERN = _re.compile(
    r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|january|february|march|april|june|'
    r'july|august|september|october|november|december|\d{4}|q[1-4]|quarter)\b'
)
# Known branch/city name indicators — if specific name after "for"/"at"/"in", use LLM
_BRANCH_SPECIFIC = _re.compile(
    r'\b(for|at|in|of)\s+\w+\s+(branch|centre|center|learning)\b'
)
# Current calendar month — route to month-scoped SQL, not all-time totals
_THIS_MONTH = _re.compile(
    r'\b(this month|current month|mtd|month-to-date|month to date)\b'
)


def _last_12_months() -> list[str]:
    """Same rolling 12 calendar months as analytics dashboards (IST)."""
    from features.analytics.core.time import last_n_months
    return last_n_months(12)


def _month_in_clause(column: str) -> str:
    quoted = ",".join(f"'{m}'" for m in _last_12_months())
    return f"DATE_FORMAT({column},'%Y-%m') IN ({quoted})"


def _is_branch_wise_question(q: str) -> bool:
    """Branch/centre-wise breakdown — e.g. 'branch wise dropout', 'by centre collection'."""
    q = q.lower()
    if any(
        p in q
        for p in (
            "branch wise", "branch-wise", "branchwise",
            "centre wise", "centre-wise", "center wise", "center-wise",
            "by branch", "by centre", "by center",
        )
    ):
        return True
    if _has(q, _SIG["branch"]) and any(
        w in q for w in ("wise", "top", "rank", "most", "highest", "which", "compare", "list")
    ):
        return True
    return False


def _is_student_monthly_comparison(q: str) -> bool:
    """Monthwise new vs prior-year student comparison (Student dashboard chart)."""
    q = q.lower()
    has_month = (
        _has(q, _SIG["monthly"]) or "monthwise" in q or "month wise" in q
        or "month-wise" in q or "each month" in q
    )
    has_student = _has(q, _SIG["student_count"]) or "enroll" in q
    has_compare = any(
        w in q for w in ("vs", "versus", "compare", "comparison", "previous", "prev ")
    )
    return has_month and has_student and has_compare


def _is_breakdown_question(q: str) -> bool:
    """Question asks for rows over time, branches, courses, etc. — not a single KPI."""
    q = q.lower()
    if any(w in q for w in ("quarterly", "quarter", "q1", "q2", "q3", "q4")):
        return True
    if _has(q, _SIG["monthly"]) or any(
        w in q for w in ("monthwise", "month wise", "month-wise", "each month", "per month")
    ):
        return True
    if any(w in q for w in ("breakdown", "break down", "breakup", "distribution", "trend")):
        return True
    if _has(q, _SIG["branch"]) and any(
        w in q for w in ("wise", "top", "rank", "most", "highest", "which", "by branch", "by centre")
    ):
        return True
    if "top " in q or q.startswith("top"):
        return True
    return False


def _is_multi_metric_question(q: str) -> bool:
    """Question asks for two metrics together (e.g. revenue AND student count)."""
    q = q.lower()
    if _has(q, _SIG["avg_student"]) or "per student" in q or "average" in q:
        return False
    has_money = _has(q, _SIG["collect"]) or any(
        w in q for w in ("revenue", "collection", "amount")
    )
    has_students = _has(q, _SIG["student_count"]) or "student" in q or "enroll" in q
    has_leads = _has(q, _SIG["enquiry"]) or "lead" in q
    has_enrolled = "enrolled" in q or _has(q, _SIG["conversion"])
    if has_money and has_students:
        return True
    # Leads + conversion KPI tile — not a multi-series chart unless monthwise/trend asked
    if has_leads and has_enrolled and _is_breakdown_question(q):
        return True
    return False


def _is_compound_question(q: str) -> bool:
    """Multi-part questions — simple single-KPI library rules often misroute these."""
    q = q.lower()
    if _is_student_monthly_comparison(q):
        return True
    if _is_breakdown_question(q):
        return True
    if _is_branch_wise_question(q):
        return True
    if _is_multi_metric_question(q):
        return True
    if any(w in q for w in ("monthwise", "month wise", "month-wise")) and any(
        w in q for w in ("vs", "versus", "compare", "comparison")
    ):
        return True
    if "new" in q and "previous" in q and any(
        w in q for w in ("month", "wise", "comparison", "vs", "versus", "trend")
    ):
        return True
    return False


def _sql_is_breakdown(sql: str) -> bool:
    """True when SQL returns multiple grouped rows (not a single aggregate)."""
    return "GROUP BY" in sql.upper()


def _library_match_is_safe(question: str, sql: str) -> bool:
    """Reject library SQL that returns one number when the question needs a breakdown."""
    if _is_breakdown_question(question) or _is_multi_metric_question(question):
        return _sql_is_breakdown(sql)
    return True


def _normalize_dashboard_rows(rows: list[dict], mapping: dict) -> list[dict]:
    out = []
    for r in rows:
        row = dict(r)
        for src, dst in mapping.items():
            if src in row and dst not in row:
                row[dst] = row[src]
        out.append(row)
    return out


def _try_verified_breakdown(question: str) -> tuple[list[dict], str, str] | None:
    """Pre-verified GROUP BY SQL for branch-wise breakdowns — dropout, collection, etc."""
    if not _is_branch_wise_question(question):
        return None
    q = question.lower()

    # Recovered bad debt by centre — use dashboard chart (dropout + recovered columns)
    if "recover" in q and ("bad debt" in q or "dropout" in q):
        return None

    if (_has(q, _SIG["dropout"]) or "bad debt" in q) and not _has(q, _SIG["collect"]):
        db, sql = _SQL["branch_dropout"]
        return _run_query(sql, db), sql, db

    if _has(q, _SIG["collect"]) or "revenue" in q or "collection" in q:
        db, sql = _SQL["branch_collection"]
        return _run_query(sql, db), sql, db

    if _has(q, _SIG["student_count"]) or "enroll" in q or "admission" in q:
        db, sql = _SQL["branch_enrollment"]
        return _run_query(sql, db), sql, db

    if _has(q, _SIG["enquiry"]) or "lead" in q:
        db, sql = _SQL["branch_enquiry"]
        return _run_query(sql, db), sql, db

    return None


def _try_dashboard_data(question: str, dashboard: str) -> list[dict] | None:
    """Reuse analytics_db dashboard logic — same numbers as UI charts."""
    q = question.lower()
    cache: dict = {}

    def load(key: str, loader):
        if key not in cache:
            cache[key] = loader()
        return cache[key]

    # ── Student dashboard ───────────────────────────────────────────────────
    if _is_student_monthly_comparison(q):
        rows = load("student", lambda: analytics_db.get_student_data(None, None)).get("monthly_comparison") or []
        return rows or None

    if "quarter" in q or "quarterly" in q:
        if any(w in q for w in ("revenue", "collection", "student", "enroll", "count")):
            rows = load("student", lambda: analytics_db.get_student_data(None, None)).get("quarterly_data") or []
            return rows or None

    if ("bad debt" in q or _has(q, _SIG["dropout"])) and (
        _has(q, _SIG["branch"]) or "centre" in q or "center" in q
    ):
        # Dropout count + bad debt by branch — verified SQL (not chart) unless asking recovered
        if "recover" in q:
            rows = load("student", lambda: analytics_db.get_student_data(None, None)).get("bad_debt_chart") or []
            return rows or None
        return None

    # ── Revenue + students by month (Course Revenue dashboard chart) ─────────
    if _is_multi_metric_question(q) and _is_breakdown_question(q) and "quarter" not in q:
        if _has(q, _SIG["collect"]) or "revenue" in q:
            raw = load("course", lambda: analytics_db.get_course_revenue_data(None, None)).get("monthly_revenue") or []
            if raw:
                return _normalize_dashboard_rows(raw, {"lbl": "month", "mk": "month_key"})

    # ── Collection dashboard ────────────────────────────────────────────────
    if _has(q, _SIG["collect"]) and _is_breakdown_question(q):
        coll = load("collection", lambda: analytics_db.get_collection_data(None, None))
        if "new" in q and "prev" in q:
            rows = coll.get("monthly_details") or []
            return rows or None
        if not _is_multi_metric_question(q):
            monthly = coll.get("monthly") or []
            if monthly:
                return _normalize_dashboard_rows(monthly, {"month_label": "month", "amount_lakhs": "collection_lakhs"})
        if _has(q, _SIG["branch"]):
            centre = coll.get("centre_data") or []
            if centre:
                return [{"branch": r["centre"], "collection_lakhs": r["total_lakhs"]} for r in centre]

    if "fee structure" in q or ("lumpsum" in q and "emi" in q) or _has(q, _SIG["discount"]):
        fs = load("collection", lambda: analytics_db.get_collection_data(None, None)).get("fee_structure") or []
        if fs:
            return [{"type": r["name"], "amount_lakhs": r["value"], "pct": r["pct"]} for r in fs]

    # ── Marketing dashboard ─────────────────────────────────────────────────
    if _has(q, _SIG["campaign"]):
        rows = load("marketing", lambda: analytics_db.get_marketing_data(None, None)).get("campaigns") or []
        return rows or None

    if (_has(q, _SIG["enquiry"]) or "lead" in q) and _has(q, _SIG["branch"]):
        rows = load("marketing", lambda: analytics_db.get_marketing_data(None, None)).get("branch_leads") or []
        return rows or None

    if (_has(q, _SIG["enquiry"]) or "lead" in q) and _is_breakdown_question(q):
        rows = load("marketing", lambda: analytics_db.get_marketing_data(None, None)).get("monthly_leads") or []
        return rows or None

    # ── Course revenue dashboard ────────────────────────────────────────────
    if _has(q, _SIG["course"]) and any(w in q for w in ("top", "revenue", "earning", "best")):
        rows = load("course", lambda: analytics_db.get_course_revenue_data(None, None)).get("course_table") or []
        return rows or None

    return None


def _try_dashboard_kpis(question: str, dashboard: str) -> list[dict] | None:
    """Single KPI tiles from dashboard data — same numbers as UI cards."""
    q = question.lower()
    dash = (dashboard or "all").lower()

    # Marketing conversion tile (leads + enrolled + rate in one row)
    if (_has(q, _SIG["conversion"]) or "conversion" in q) and (
        _has(q, _SIG["enquiry"]) or "lead" in q or "marketing" in q
    ) and not _is_breakdown_question(question):
        kpis = analytics_db.get_marketing_data(None, None)["kpis"]
        return [{
            "total_leads": kpis["total_leads"],
            "enrolled": kpis["enrolled"],
            "registered": kpis["registered"],
            "conversion_pct": kpis["conversion_rate"],
        }]

    if _is_breakdown_question(question) or _is_multi_metric_question(question):
        return None

    if dash in ("student", "all"):
        kpis = analytics_db.get_student_data(None, None)["kpis"]
        if "recover" in q and ("bad debt" in q or "dropout" in q or _has(q, _SIG["writeoff"])):
            return [{"recovered_count": kpis["recovered_count"], "recovered_lakhs": kpis["recovered_lakhs"]}]
        if _mentions_previous(q) and ("dropout" in q or "bad debt" in q):
            return [{"prev_dropout_count": kpis["prev_dropout_count"], "prev_bad_debt_lakhs": kpis["prev_dropout_lakhs"]}]
        if ("new" in q or "newly" in q) and ("dropout" in q or "bad debt" in q):
            return [{"new_dropout_count": kpis["new_dropout_count"], "new_bad_debt_lakhs": kpis["new_dropout_lakhs"]}]
        if _has(q, _SIG["new_student"]) or ("new" in q and "student" in q and "bad" not in q and "dropout" not in q):
            return [{"new_students": kpis["new_students"]}]
        if _mentions_previous(q) and "student" in q and "dropout" not in q and "bad" not in q:
            return [{"prev_students": kpis["prev_students"]}]
        if "active" in q and "student" in q:
            return [{"active_students": kpis["net_active_students"]}]
        if "capacity" in q or "batch" in q:
            return [{"centre_capacity": kpis["centre_capacity"]}]

    if dash == "collection" and _has(q, _SIG["collect"]) and not _THIS_MONTH.search(q):
        kpis = analytics_db.get_collection_data(None, None)["kpis"]
        return [{"total_collection_lakhs": kpis["total_collection"]}]

    if _has(q, _SIG["bep"]):
        kpis = analytics_db.get_bep_data(None, None)["kpis"]
        return [kpis]

    return None


def _marketing_conversion_sql(this_month: bool = False) -> str:
    if this_month:
        date_filter = "DATE_FORMAT(e.created_at,'%Y-%m')=DATE_FORMAT(CURDATE(),'%Y-%m')"
        prefix = "DATE_FORMAT(CURDATE(),'%b %Y') AS month, "
    else:
        date_filter = _month_in_clause("e.created_at")
        prefix = ""
    return (
        f"SELECT {prefix}COUNT(*) AS total_leads, "
        "SUM(CASE WHEN ins.name='Enrolled' THEN 1 ELSE 0 END) AS enrolled, "
        "SUM(CASE WHEN ins.name='Registered' THEN 1 ELSE 0 END) AS registered, "
        "ROUND(SUM(CASE WHEN ins.name='Enrolled' THEN 1 ELSE 0 END)/COUNT(*)*100,1) AS conversion_pct "
        f"FROM enquiries e LEFT JOIN inquiry_status ins ON e.status=ins.id "
        f"WHERE {date_filter}"
    )


def _num(v) -> str:
    if v is None:
        return "0"
    try:
        n = float(v)
        if n == int(n):
            return f"{int(n):,}"
        return f"{n:,.2f}"
    except (TypeError, ValueError):
        return str(v)


def _lakhs(v) -> str:
    return f"**Rs {_num(v)} L**"


def _mentions_previous(q: str) -> bool:
    ql = (q or "").lower()
    return any(w in ql for w in ("previous", "prev ", "prior ", "old "))


def _top_n_from_question(q: str, default: int = 15) -> int:
    """Parse 'top 5', 'first 10' from the question for list limits."""
    m = _re.search(r"\b(?:top|first)\s+(\d+)\b", q.lower())
    if m:
        return min(max(int(m.group(1)), 1), 50)
    return default


def _label_column(col: str) -> str:
    return col.replace("_", " ").strip().title()


def _format_cell(col: str, val) -> str:
    cl = col.lower()
    if val is None:
        return "-"
    if cl.endswith("_lakhs") or cl.endswith("_lakh") or cl in ("bad_debt_lakhs", "prev_bad_debt_lakhs", "new_bad_debt_lakhs"):
        return _lakhs(val)
    if cl.endswith("_k") or "per_student_k" in cl:
        return f"**Rs {_num(val)} K**"
    if cl.endswith("_pct") or cl == "conversion_pct":
        return f"**{_num(val)}%**"
    if any(x in cl for x in ("count", "students", "leads", "enrolled", "registered", "transactions", "capacity", "batches")):
        return f"**{_num(val)}**"
    try:
        float(val)
        return f"**{_num(val)}**"
    except (TypeError, ValueError):
        return f"**{val}**"


def _format_rows_generic(question: str, rows: list) -> str:
    """Fallback formatter — works for any SQL result shape (library or LLM)."""
    if not rows:
        return (
            "## No data found\n\n"
            "No matching records were found. Try a broader date range or a different branch name."
        )

    q = question.lower()
    if len(rows) == 1:
        title = "Answer"
        if "bad debt" in q or "dropout" in q:
            title = "Bad Debt / Dropouts"
        elif "collection" in q or "revenue" in q:
            title = "Collection"
        elif "refund" in q:
            title = "Refunds"
        elif "student" in q or "enroll" in q:
            title = "Students"
        lines = [f"## {title}\n"]
        for col, val in rows[0].items():
            lines.append(f"- **{_label_column(col)}:** {_format_cell(col, val)}")
        return "\n".join(lines)

    keys = list(rows[0].keys())
    label_col = next(
        (
            k for k in (
                "student_name", "branch_name", "branch", "course_name", "status_name",
                "month", "status", "centre_name", "course_type", "reference_no",
            )
            if k in keys
        ),
        keys[0],
    )
    title = "## Results\n"
    if any(w in q for w in ("admission", "enroll", "student")):
        title = "## Student Records\n"
    elif any(w in q for w in ("lead", "enquir", "prospect")):
        title = "## Enquiries / Leads\n"
    elif any(w in q for w in ("collection", "payment", "transaction")):
        title = "## Payment Records\n"
    lines = [title]
    row_limit = 100 if any(w in q for w in ("all", "every", "list all", "full list")) else 20
    for i, row in enumerate(rows[:row_limit], 1):
        label = row.get(label_col, f"Row {i}")
        metrics = [
            f"{_label_column(k)}: {_format_cell(k, v)}"
            for k, v in row.items()
            if k != label_col
        ]
        lines.append(f"{i}. **{label}** - " + ", ".join(metrics))
    if len(rows) > row_limit:
        lines.append(f"\n*Showing {row_limit} of {len(rows)} rows.*")
    return "\n".join(lines)


def _format_analytics_answer(
    question: str,
    rows: list,
    intent: str = "",
    period_label: str = "",
) -> str | None:
    """Format verified results directly — avoids LLM unit/number mistakes."""
    period = f" ({period_label})" if period_label else ""

    if not rows:
        return (
            "## No data found\n\n"
            "No matching records were found. Try a broader date range or a different branch name."
        )

    from features.analytics.core import branch_wise

    if intent in branch_wise.REGISTRY:
        sf = branch_wise.sort_field_for(branch_wise.REGISTRY[intent], (question or "").lower())
        formatted = branch_wise.format_answer(intent, rows, sf, period_label)
        if formatted:
            return formatted

    r0 = rows[0]
    keys = set(r0.keys())

    if intent in ("bep_kpi", "bep_summary") and (
        "net_revenue" in keys or "total_revenue" in keys
    ):
        r = r0
        lines = [f"## BEP Summary{period}\n"]
        if "total_students" in keys:
            lines.append(f"- **Total students:** {_num(r.get('total_students', 0))}")
            lines.append(f"- **New students:** {_num(r.get('new_students', 0))}")
            lines.append(f"- **Previous students:** {_num(r.get('prev_students', 0))}")
        if "total_revenue" in keys:
            lines.append(f"- **Total revenue:** {_lakhs(r.get('total_revenue', 0))}")
        if "net_revenue" in keys:
            lines.append(f"- **Net revenue:** {_lakhs(r.get('net_revenue', 0))}")
        if "rev_per_student" in keys:
            lines.append(f"- **Revenue per student:** **Rs {_num(r.get('rev_per_student', 0))}**")
        if "centre_capacity" in keys:
            lines.append(f"- **Centre capacity:** {_num(r.get('centre_capacity', 0))}")
        if "capacity_util" in keys:
            lines.append(f"- **Capacity utilisation:** {_num(r.get('capacity_util', 0))}%")
        if "rollover_collectable" in keys:
            lines.append(f"- **Rollover collectable:** {_lakhs(r.get('rollover_collectable', 0))}")
        if "bad_debt" in keys:
            lines.append(f"- **Bad debt:** {_lakhs(r.get('bad_debt', 0))}")
        if "collection_efficiency" in keys:
            lines.append(f"- **Collection efficiency:** {_num(r.get('collection_efficiency', 0))}%")
        return "\n".join(lines)

    if len(rows) == 1:
        if keys >= {"total_leads", "enrolled", "conversion_pct"}:
            r = r0
            month_note = f" ({r['month']})" if r.get("month") else period
            lines = [f"## Marketing Leads vs Conversions{month_note}\n"]
            lines.append(f"- **Total leads:** {_num(r['total_leads'])}")
            lines.append(f"- **Enrolled:** {_num(r['enrolled'])}")
            if r.get("registered") is not None:
                lines.append(f"- **Registered:** {_num(r['registered'])}")
            lines.append(f"- **Conversion rate:** **{_num(r['conversion_pct'])}%**")
            return "\n".join(lines)

        if "branch" in keys and "new_students_12m" in keys:
            return (
                f"## {r0['branch']}\n\n"
                f"- **New students{period}:** {_num(r0['new_students_12m'])}\n"
                f"- **Active students:** {_num(r0.get('active_students', 0))}"
            )

        if "branch" in keys and "new_students" in keys and "active_students" in keys:
            return (
                f"## {r0['branch']}\n\n"
                f"- **New students{period}:** {_num(r0['new_students'])}\n"
                f"- **Active students:** {_num(r0['active_students'])}"
            )

        if "branch" in keys and "total_leads" in keys:
            r = r0
            return (
                f"## {r['branch']}\n\n"
                f"- **Total leads{period}:** {_num(r['total_leads'])}\n"
                f"- **Enrolled:** {_num(r.get('enrolled', 0))}\n"
                f"- **Conversion rate:** **{_num(r.get('conversion_pct', 0))}%**"
            )

        if keys == {"active_students"}:
            return f"## Active Students\n\n- **{_num(r0['active_students'])}** active students"

        if keys == {"total_students"}:
            return f"## Total Students\n\n- **{_num(r0['total_students'])}** total students{period}"

        if keys == {"total_enquiries"}:
            return f"## Total Enquiries{period}\n\n- **{_num(r0['total_enquiries'])}** enquiries"

        if keys >= {"status", "count"} and r0.get("status") == "Enrolled":
            return f"## Enrolled Leads{period}\n\n- **{_num(r0['count'])}** enrolled leads"

        if "new_students" in keys and r0.get("month") and len(keys) <= 3:
            return (
                f"## New Students - {r0['month']}\n\n"
                f"- **{_num(r0['new_students'])}** new students{period}"
            )

        if "refund_lakhs" in keys and "refund_count" in keys:
            if any(w in question.lower() for w in ("how many", "count", "number of", "transactions")):
                return (
                    f"## Refunds{period}\n\n"
                    f"- **Refund transactions:** {_num(r0.get('refund_count', 0))}\n"
                    f"- **Total amount:** {_lakhs(r0.get('refund_lakhs') or 0)}"
                )
            return (
                f"## Refunds{period}\n\n"
                f"- **Total:** {_lakhs(r0.get('refund_lakhs') or 0)}\n"
                f"- **Transactions:** {_num(r0.get('refund_count', 0))}"
            )

        if keys >= {"avg_per_transaction_rupees", "transactions", "total_collection_lakhs"}:
            return (
                f"## Average Collection per Transaction{period}\n\n"
                f"- **Average:** **Rs {_num(r0['avg_per_transaction_rupees'])}** per transaction\n"
                f"- **Transactions:** {_num(r0['transactions'])}\n"
                f"- **Total collection:** {_lakhs(r0['total_collection_lakhs'])}"
            )

        if "discount_lakhs" in keys and "total_fee_lakhs" in keys:
            r = r0
            lines = [f"## Fee & Discount Summary{period}\n"]
            lines.append(f"- **Total fees charged:** {_lakhs(r['total_fee_lakhs'])}")
            lines.append(f"- **Total discount given:** {_lakhs(r['discount_lakhs'])}")
            lines.append(f"- **Net fee collected:** {_lakhs(r['net_fee_lakhs'])}")
            if r.get("students") is not None:
                lines.append(f"- **Students:** {_num(r['students'])}")
            return "\n".join(lines)

        if "total_collection_lakhs" in keys:
            lines = ["## Total Collection\n"]
            lines.append(f"- **Total:** {_lakhs(r0['total_collection_lakhs'])}")
            if r0.get("transactions") is not None:
                lines.append(f"- **Transactions:** {_num(r0['transactions'])}")
            return "\n".join(lines)

        if "collection_lakhs" in keys and r0.get("month"):
            lines = [f"## Collections - {r0['month']}\n"]
            lines.append(f"- **Total:** {_lakhs(r0['collection_lakhs'])}")
            if r0.get("transactions") is not None:
                lines.append(f"- **Transactions:** {_num(r0['transactions'])}")
            return "\n".join(lines)

        if keys >= {"dropout_count", "bad_debt_lakhs"} and "branch" not in keys:
            return (
                "## Dropouts\n\n"
                f"- **Dropout count:** {_num(r0['dropout_count'])}\n"
                f"- **Bad debt:** {_lakhs(r0['bad_debt_lakhs'])}"
            )

        if keys >= {"prev_dropout_count", "prev_bad_debt_lakhs"}:
            return (
                "## Previous Bad Debt / Dropouts\n\n"
                f"- **Count:** {_num(r0['prev_dropout_count'])}\n"
                f"- **Bad debt:** {_lakhs(r0['prev_bad_debt_lakhs'])}"
            )

        if keys >= {"new_dropout_count", "new_bad_debt_lakhs"}:
            return (
                f"## New Bad Debt / Dropouts{period}\n\n"
                f"- **Count:** {_num(r0['new_dropout_count'])}\n"
                f"- **Bad debt:** {_lakhs(r0['new_bad_debt_lakhs'])}"
            )

        if keys >= {"recovered_count", "recovered_lakhs"}:
            return (
                "## Bad Debt / Dropouts Recovered\n\n"
                f"- **Count:** {_num(r0['recovered_count'])}\n"
                f"- **Amount:** {_lakhs(r0['recovered_lakhs'])}"
            )

        if keys >= {"this_year_lakhs", "last_year_lakhs"}:
            ty = float(r0["this_year_lakhs"] or 0)
            ly = float(r0["last_year_lakhs"] or 0)
            diff = ty - ly
            direction = "increase" if diff >= 0 else "decrease"
            return (
                "## Collection: This Year vs Last Year\n\n"
                f"- **Last 12 months:** {_lakhs(ty)}\n"
                f"- **Previous 12 months:** {_lakhs(ly)}\n"
                f"- **Change:** {_lakhs(abs(diff))} {direction}"
            )

        if keys >= {"new_students", "total_revenue_lakhs", "rev_per_student_K"}:
            r = r0
            return (
                f"## BEP Summary{period}\n\n"
                f"- **New students:** {_num(r.get('new_students', 0))}\n"
                f"- **Previous students:** {_num(r.get('prev_students', 0))}\n"
                f"- **Total revenue:** {_lakhs(r['total_revenue_lakhs'])}\n"
                f"- **Paying students:** {_num(r.get('paying_students', 0))}\n"
                f"- **Revenue per student:** **Rs {_num(r.get('rev_per_student_K', 0))} K**\n"
                f"- **Centre capacity:** {_num(r.get('centre_capacity', 0))}\n"
                f"- **Rollover pending:** {_lakhs(r.get('rollover_lakhs', 0))}"
            )

        if "new_students" in keys and len(keys) <= 2:
            label = r0.get("month") or period_label or "selected period"
            return f"## New Students\n\n- **{_num(r0['new_students'])}** ({label})"

        if "branch" in keys and "collection_lakhs" in keys:
            return (
                f"## {r0['branch']}\n\n"
                f"- **Collection{period}:** {_lakhs(r0['collection_lakhs'])}\n"
                f"- **Transactions:** {_num(r0.get('transactions', 0))}"
            )

        if "branch" in keys and "dropout_count" in keys:
            return (
                f"## {r0['branch']}\n\n"
                f"- **Dropouts:** {_num(r0['dropout_count'])}\n"
                f"- **Bad debt:** {_lakhs(r0.get('bad_debt_lakhs', 0))}"
            )

        if "pending_lakhs" in keys:
            return (
                "## Pending Dues\n\n"
                f"- **Outstanding:** {_lakhs(r0['pending_lakhs'])}\n"
                f"- **Students with dues:** {_num(r0.get('student_count', 0))}"
            )

        if "avg_revenue_per_student_K" in keys:
            return (
                f"## Average Revenue per Student{period}\n\n"
                f"- **Average:** **Rs {_num(r0['avg_revenue_per_student_K'])} K**"
            )

        if "writeoff_count" in keys and "writeoff_lakhs" in keys:
            return (
                f"## Writeoffs{period}\n\n"
                f"- **Total written off:** {_lakhs(r0['writeoff_lakhs'])}\n"
                f"- **Cases:** {_num(r0['writeoff_count'])}"
            )

        if "prev_students" in keys and len(keys) <= 2:
            return f"## Previous Students{period}\n\n- **{_num(r0['prev_students'])}** previous students"

        if intent == "batch_capacity" and "centre_capacity" in keys:
            branch = r0.get("branch")
            head = f"## Batch / Centre Capacity — {branch}" if branch else "## Batch / Centre Capacity"
            return (
                f"{head}\n\n"
                f"- **Seat capacity:** {_num(r0['centre_capacity'])}"
            )

        if "centre_capacity" in keys and keys == {"centre_capacity"}:
            return (
                f"## Batch / Centre Capacity\n\n"
                f"- **Total seat capacity:** {_num(r0['centre_capacity'])}"
            )

        if "active_batches" in keys and "total_capacity" in keys:
            return (
                f"## Batch Capacity\n\n"
                f"- **Active batches:** {_num(r0['active_batches'])}\n"
                f"- **Total seat capacity:** {_num(r0['total_capacity'])}"
            )

    if intent in ("branch_collection_compare",) and len(rows) >= 2 and ("branch" in keys or "centre" in keys):
        # Branch-vs-branch comparison — works for whatever the active
        # dashboard tab produced: a single metric field (collection_lakhs,
        # total_students, leads, revenue_lakhs, ...) on most tabs, or the
        # Comparison tab's full multi-metric row per branch.
        name_key = "branch" if "branch" in keys else "centre"
        value_fields = [k for k in r0.keys() if k != name_key and not k.endswith("_id")]

        if len(value_fields) == 1:
            value_field = value_fields[0]
            is_currency = value_field.endswith("_lakhs") or value_field.endswith("lakh")
            fmt = _lakhs if is_currency else _num
            label = "Collection" if value_field == "collection_lakhs" else value_field.replace("_", " ").title()
            lines = [f"## {label} Comparison{period}\n"]
            for row in rows:
                lines.append(f"- **{row[name_key]}:** {fmt(row[value_field])}")
            if len(rows) == 2:
                a, b = rows[0], rows[1]
                av = float(a.get(value_field) or 0)
                bv = float(b.get(value_field) or 0)
                diff = abs(av - bv)
                higher = a[name_key] if av >= bv else b[name_key]
                lines.append(f"\n- **Higher:** **{higher}** by {fmt(diff)}")
            return "\n".join(lines)

        # Multiple metric fields (Comparison dashboard) — show each branch's
        # full set of figures side by side rather than picking just one.
        lines = [f"## Branch Comparison{period}\n"]
        for row in rows:
            lines.append(f"**{row[name_key]}**")
            for field in value_fields:
                fmt = _lakhs if (field.endswith("_lakhs") or field.endswith("lakh")) else _num
                lines.append(f"- {field.replace('_', ' ').title()}: {fmt(row[field])}")
            lines.append("")
        return "\n".join(lines).rstrip()

    if len(rows) > 1 and "quarter" in keys and "revenue_lakhs" in keys:
        lines = [f"## Quarterly Revenue & Student Count{period}\n"]
        for row in rows:
            lines.append(
                f"- **{row['quarter']}:** {_lakhs(row['revenue_lakhs'])} revenue, "
                f"**{_num(row.get('student_count', 0))}** paying students"
            )
        return "\n".join(lines)

    if len(rows) > 1 and "course_type" in keys and "revenue_lakhs" in keys:
        lines = [f"## Course Type Breakdown{period}\n"]
        for row in rows:
            lines.append(
                f"- **{row['course_type']}:** {_lakhs(row['revenue_lakhs'])}, "
                f"**{_num(row.get('student_count', 0))}** students, "
                f"**{_num(row.get('course_count', 0))}** courses"
            )
        return "\n".join(lines)

    if intent in ("course_top_revenue", "course_revenue") and len(rows) > 1 and "course_name" in keys:
        lines = [f"## Top Courses by Revenue{period}\n"]
        for i, row in enumerate(rows[:_top_n_from_question(question, default=10)], 1):
            lines.append(
                f"{i}. **{row['course_name']}** - {_lakhs(row['revenue_lakhs'])} "
                f"({_num(row.get('students', 0))} students)"
            )
        return "\n".join(lines)

    if len(rows) > 1 and "revenue_lakhs" in keys and "student_count" in keys and "quarter" not in keys:
        if "month" in keys or "month_key" in keys or "lbl" in keys or "mk" in keys:
            lines = [f"## Monthly Revenue & Student Count{period}\n"]
            for row in rows:
                lbl = row.get("month") or row.get("lbl") or row.get("month_key", "")
                lines.append(
                    f"- **{lbl}:** {_lakhs(row['revenue_lakhs'])}, "
                    f"**{_num(row['student_count'])}** students"
                )
            return "\n".join(lines)

    if len(rows) > 1 and "current_year" in keys and "prev_year" in keys:
        lines = [f"## New vs Previous Year Students (monthwise){period}\n"]
        for row in rows:
            lines.append(
                f"- **{row['month']}:** **{_num(row['current_year'])}** this year "
                f"vs **{_num(row['prev_year'])}** same month last year"
            )
        return "\n".join(lines)

    if len(rows) > 1 and ("month" in keys or "month_key" in keys or "lbl" in keys):
        metric = next(
            (k for k in ("students", "collection_lakhs", "amount_lakhs", "enquiries", "revenue_lakhs") if k in keys),
            None,
        )
        if metric:
            titles = {
                "students": "Student Enrollment Trend",
                "collection_lakhs": "Monthly Collection Trend",
                "amount_lakhs": "Monthly Collection Trend",
                "enquiries": "Monthly Enquiry Trend",
                "revenue_lakhs": "Monthly Revenue Trend",
            }
            lines = [f"## {titles.get(metric, 'Trend')}{period}\n"]
            for row in rows:
                lbl = row.get("month") or row.get("lbl") or row.get("month_label") or row.get("month_key", "")
                val = row[metric]
                if metric.endswith("_lakhs"):
                    lines.append(f"- **{lbl}:** {_lakhs(val)}")
                else:
                    lines.append(f"- **{lbl}:** **{_num(val)}**")
            return "\n".join(lines)

    if len(rows) > 1 and "transaction_count" in keys and ("branch" in keys or "centre" in keys):
        name_key = "branch" if "branch" in keys else "centre"
        row_limit = _top_n_from_question(question, default=10)
        lines = [f"## Top Centres by Transaction Count{period}\n"]
        for i, row in enumerate(rows[:row_limit], 1):
            short = str(row[name_key]).replace("Jetking ", "").replace(" Learning Centre", "").replace(" Learning Center", "")
            extra = f" ({_lakhs(row['collection_lakhs'])})" if row.get("collection_lakhs") else ""
            lines.append(f"{i}. **{short}** - {_num(row['transaction_count'])} transactions{extra}")
        return "\n".join(lines)

    if len(rows) > 1 and ("branch" in keys or "centre" in keys):
        name_key = "branch" if "branch" in keys else "centre"
        row_limit = _top_n_from_question(question)
        q_lower = question.lower()
        pending_focus = "pending" in q_lower and "payment" in q_lower
        if "dropout_count" in keys or "bad_debt_lakhs" in keys:
            title = (
                f"## Top {row_limit} Centres by Pending Payment (Dropouts){period}\n"
                if pending_focus
                else f"## Branch-wise Dropout & Bad Debt{period}\n"
            )
            lines = [title]
            for i, row in enumerate(rows[:row_limit], 1):
                name = row[name_key]
                short = str(name).replace("Jetking ", "").replace(" Learning Centre", "").replace(" Learning Center", "")
                if pending_focus:
                    lines.append(
                        f"{i}. **{short}** - pending payment {_lakhs(row.get('bad_debt_lakhs', 0))} "
                        f"({_num(row.get('dropout_count', 0))} dropouts)"
                    )
                else:
                    lines.append(
                        f"{i}. **{short}** - **{_num(row.get('dropout_count', 0))}** dropouts, "
                        f"bad debt {_lakhs(row.get('bad_debt_lakhs', 0))}"
                    )
            return "\n".join(lines)
        if "avg_revenue_per_student_k" in {k.lower() for k in keys}:
            lines = [f"## Top Centres by Avg Revenue per Student{period}\n"]
            for i, row in enumerate(rows[:row_limit], 1):
                name = row[name_key]
                short = str(name).replace("Jetking ", "").replace(" Learning Centre", "").replace(" Learning Center", "")
                key = next(k for k in keys if k.lower() == "avg_revenue_per_student_k")
                lines.append(
                    f"{i}. **{short}** - **Rs {_num(row[key])} K** per student "
                    f"({_num(row.get('students', 0))} students)"
                )
            return "\n".join(lines)
        if "batch_capacity" in keys:
            lines = [f"## Top Centres by Batch Capacity{period}\n"]
            for i, row in enumerate(rows[:row_limit], 1):
                name = row[name_key]
                short = str(name).replace("Jetking ", "").replace(" Learning Centre", "").replace(" Learning Center", "")
                lines.append(
                    f"{i}. **{short}** - **{_num(row.get('batch_capacity', 0))}** capacity "
                    f"({_num(row.get('active_batches', 0))} batches)"
                )
            return "\n".join(lines)
        if "dropout_lakhs" in keys and "recovered_lakhs" in keys:
            lines = ["## Branch-wise Bad Debt & Recovery\n"]
            for i, row in enumerate(rows[:15], 1):
                lines.append(
                    f"{i}. **{row['centre']}** - dropout bad debt {_lakhs(row['dropout_lakhs'])}, "
                    f"recovered {_lakhs(row.get('recovered_lakhs', 0))}"
                )
            return "\n".join(lines)
        metric = next(
            (k for k in ("collection_lakhs", "students", "enquiries", "leads", "dropout_count") if k in keys),
            None,
        )
        if metric:
            title = "## Branch-wise Results\n" if _is_branch_wise_question(question.lower()) else "## Top Branches\n"
            lines = [title]
            for i, row in enumerate(rows[:_top_n_from_question(question)], 1):
                b = row[name_key]
                short = str(b).replace("Jetking ", "").replace(" Learning Centre", "").replace(" Learning Center", "")
                val = row[metric]
                if metric.endswith("_lakhs"):
                    extra = f" ({_num(row['students'])} students)" if row.get("students") else ""
                    lines.append(f"{i}. **{short}** - {_lakhs(val)}{extra}")
                elif metric == "dropout_count":
                    lines.append(
                        f"{i}. **{short}** - **{_num(val)}** dropouts, {_lakhs(row.get('bad_debt_lakhs', 0))} bad debt"
                    )
                else:
                    lines.append(f"{i}. **{short}** - **{_num(val)}**")
            return "\n".join(lines)

    if len(rows) > 1 and "course_name" in keys and "student_name" not in keys and "admission_id" not in keys:
        metric = "revenue_lakhs" if "revenue_lakhs" in keys else "students"
        lines = ["## Top Courses\n"]
        for i, row in enumerate(rows[:10], 1):
            if metric == "revenue_lakhs":
                lines.append(
                    f"{i}. **{row['course_name']}** - {_lakhs(row['revenue_lakhs'])} "
                    f"({_num(row.get('students', 0))} students)"
                )
            else:
                lines.append(f"{i}. **{row['course_name']}** - **{_num(row['students'])}** students")
        return "\n".join(lines)

    if len(rows) == 1 and "status" in keys and "count" in keys:
        return f"## {rows[0]['status']} Leads{period}\n\n- **Count:** {_num(rows[0]['count'])}"

    if len(rows) > 1 and "status" in keys and "count" in keys:
        lines = [f"## Enquiry Status Breakup{period}\n"]
        for row in rows:
            lines.append(f"- **{row['status']}:** {_num(row['count'])}")
        return "\n".join(lines)

    if len(rows) > 1 and "payment_type" in keys:
        lines = [f"## Collection Payment Types{period}\n"]
        for row in rows[:20]:
            lines.append(
                f"- **{row['payment_type']}:** {_lakhs(row.get('amount_lakhs', 0))} "
                f"({_num(row.get('txn_count', 0))} transactions)"
            )
        lines.append(f"\n- **Distinct types:** **{len(rows)}**")
        return "\n".join(lines)

    if len(rows) > 1 and "type" in keys and "amount_lakhs" in keys:
        lines = [f"## Fee / Payment Breakdown{period}\n"]
        for row in rows[:20]:
            lines.append(f"- **{row['type']}:** {_lakhs(row.get('amount_lakhs', 0))}")
        return "\n".join(lines)

    return _format_rows_generic(question, rows)


def _get_branch_name(keyword: str) -> str | None:
    """Look up the exact center name from a partial keyword."""
    try:
        with analytics_db._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT name FROM centers WHERE deleted_at IS NULL AND name LIKE %s AND name NOT LIKE '%%TEST%%' AND name NOT LIKE '%%Dummy%%' ORDER BY name LIMIT 1",
                    (f"%{keyword}%",)
                )
                row = cur.fetchone()
                return row["name"] if row else None
    except Exception:
        return None


def _match_branch_question(question: str) -> tuple[str, str] | None:
    """Handle branch-specific questions with verified SQL templates."""
    q = question.lower()
    keyword = None

    # Pattern 1: "for/at/in/of <name> branch/centre/center"
    m = _re.search(r'\b(?:for|at|in|of)\s+([\w\s\-]+?)\s*(?:branch|centre|center|learning)\b', q)
    if m:
        keyword = m.group(1).strip()

    # Pattern 2: "<name> branch/centre" — branch name then keyword
    if not keyword:
        m = _re.search(r'\b([\w\-]+(?:\s[\w\-]+)?)\s+(?:branch|centre|center)\b', q)
        if m:
            candidate = m.group(1).strip()
            # Exclude common non-branch words
            if candidate not in {"top", "all", "each", "every", "any", "which", "best", "worst", "show", "what", "how", "give", "tell", "list", "find", "most", "highest"}:
                keyword = candidate

    # Pattern 3: known metric word after a name-like word (branch name first)
    # e.g. "Wakad collection", "Bhawanipore students", "Laxminagar dropout"
    if not keyword:
        m = _re.search(
            r'^(?:show|what|how many|get|tell me)?\s*(?:is|are|was|were)?\s*([\w\-]+(?:\s[\w\-]+)?)\s+'
            r'(?:collections?|students?|enrollment|enroll|admissions?|dropouts?|bad debt|pending|occupancy|revenue)\b',
            q
        )
        if m:
            candidate = m.group(1).strip()
            stop_words = {"total", "show", "what", "how", "get", "the", "all", "top", "monthly",
                          "new", "active", "average", "avg", "which", "best", "worst", "give"}
            if candidate not in stop_words and len(candidate) >= 3:
                keyword = candidate

    if not keyword or len(keyword) < 3:
        return None

    # Look up exact branch name in DB
    branch_name = _get_branch_name(keyword)
    if not branch_name:
        return None

    logging.info("Branch question detected — branch: %s", branch_name)

    # Determine what metric is asked
    if any(w in q for w in ["student", "enroll", "admission", "how many"]):
        sql = f"""SELECT c.name AS branch,
            COUNT(DISTINCT CASE WHEN sa.created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')
                THEN sa.student_id END) AS new_students_12m,
            (SELECT COUNT(DISTINCT sa2.student_id) FROM student_admissions sa2
             WHERE sa2.center_id = c.id AND sa2.deleted_at IS NULL
               AND sa2.status NOT IN ('4','8','11','20')) AS active_students
        FROM student_admissions sa
        JOIN centers c ON sa.center_id = c.id
        WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL AND c.name = '{branch_name}'
        GROUP BY c.id, c.name"""
        return "lms", sql

    if any(w in q for w in ["collect", "revenue", "fee", "amount"]):
        sql = f"""SELECT c.name AS branch,
            ROUND(SUM(COALESCE(co.amount,0))/100000, 2) AS collection_lakhs,
            COUNT(*) AS transactions
        FROM collections co
        JOIN student_admissions sa ON co.admission_id = sa.id
        JOIN centers c ON sa.center_id = c.id
        WHERE co.deleted_at IS NULL AND sa.deleted_at IS NULL AND c.deleted_at IS NULL
          AND c.name = '{branch_name}'
          AND co.date_time >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')
          AND co.payment_type NOT IN ('refund_payment')
        GROUP BY c.id, c.name"""
        return "lms", sql

    if any(w in q for w in ["dropout", "bad debt", "pending"]):
        sql = f"""SELECT c.name AS branch,
            COUNT(*) AS dropout_count,
            ROUND(SUM(COALESCE(sa.pending_payment,0))/100000, 2) AS bad_debt_lakhs
        FROM student_admissions sa
        JOIN centers c ON sa.center_id = c.id
        WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL
          AND c.name = '{branch_name}' AND sa.status = '4'
        GROUP BY c.id, c.name"""
        return "lms", sql

    if "occupancy" in q:
        # Meaningful occupancy: active students vs active batch capacity for this branch
        sql = f"""SELECT c.name AS branch,
            COUNT(DISTINCT sa.student_id) AS active_students,
            COALESCE((SELECT SUM(b.student_capacity) FROM batches b WHERE b.center_id=c.id AND b.deleted_at IS NULL AND b.status='1'), 0) AS batch_capacity
        FROM student_admissions sa
        JOIN centers c ON sa.center_id = c.id
        WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL
          AND c.name = '{branch_name}'
          AND sa.status NOT IN ('4','8','11','20')
        GROUP BY c.id, c.name"""
        return "lms", sql

    # Default: full summary for the branch
    sql = f"""SELECT c.name AS branch,
        COUNT(DISTINCT sa.student_id) AS new_students_12m,
        ROUND((SELECT SUM(COALESCE(co.amount,0))/100000 FROM collections co
               JOIN student_admissions sa2 ON co.admission_id=sa2.id
               WHERE co.deleted_at IS NULL AND sa2.center_id=c.id
               AND co.date_time>=DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')
               AND co.payment_type NOT IN ('refund_payment')), 2) AS collection_lakhs
    FROM student_admissions sa
    JOIN centers c ON sa.center_id = c.id
    WHERE sa.deleted_at IS NULL AND c.deleted_at IS NULL
      AND c.name = '{branch_name}'
      AND sa.created_at >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 11 MONTH),'%Y-%m-01')
    GROUP BY c.id, c.name"""
    return "lms", sql


def _match_query_library(question: str, dashboard: str = "all") -> tuple[str, str] | None:
    """Intent-based matching — returns (db, sql) for known questions, None for novel ones."""
    q = question.lower()
    dash = (dashboard or "all").lower()

    # If question asks about a specific date/month/year → LLM handles it
    if _DATE_PATTERN.search(q):
        return None
    # If question asks about a specific named branch → branch handler runs first
    if _BRANCH_SPECIFIC.search(q):
        return None

    # Compound / multi-metric questions — skip simple KPI rules (use dashboard data or LLM)
    if _is_compound_question(q):
        return None

    # Current-month questions — must beat generic all-time / 12-month routing
    if _THIS_MONTH.search(q):
        if _has(q, _SIG["collect"]):
            return _SQL["collection_this_month"]
        if _has(q, _SIG["enquiry"]) or "lead" in q or "marketing" in q:
            return "crm", _marketing_conversion_sql(this_month=True)
        if _has(q, _SIG["student_count"]) or _has(q, _SIG["new_student"]):
            return _SQL["enrollment_this_month"]

    # BEP dashboard metrics
    if _has(q, _SIG["bep"]):
        return _SQL["bep_summary"]

    # Marketing leads vs conversions — before generic enquiry count
    if _has(q, _SIG["conversion"]) and (
        _has(q, _SIG["enquiry"]) or "lead" in q or "marketing" in q
    ):
        return "crm", _marketing_conversion_sql(this_month=False)

    # Branch / centre by transaction COUNT — before generic collection routing
    if "transaction" in q and _has(q, _SIG["branch"]) and any(
        w in q for w in ("count", "number", "how many", "most", "highest", "top", "maximum")
    ):
        return _SQL["branch_transaction_count"]

    # CRM enquiry topics (check before LMS to avoid wrong DB)
    if _has(q, _SIG["enquiry"]):
        if _has(q, _SIG["enq_status"]):
            return _SQL["enquiry_status"]
        if _has(q, _SIG["branch"]):
            return _SQL["branch_enquiry"]
        if _has(q, _SIG["monthly"]):
            return _SQL["monthly_enquiry"]
        return _SQL["total_enquiries"]

    if _has(q, _SIG["campaign"]):
        return _SQL["campaigns"]

    # YoY comparison — only explicit comparison phrases
    if _has(q, _SIG["yoy"]):
        return _SQL["yoy_collection"]
    # "this year vs / last year vs" + collection — but not if course is mentioned
    if ("this year" in q or "last year" in q or "previous year" in q) and _has(q, _SIG["collect"]) and not _has(q, _SIG["course"]):
        return _SQL["yoy_collection"]

    # Discount / concession amount — must come before generic collection routing
    if "discount" in q and any(w in q for w in ("amount", "total", "lakhs", "how much", "concession", "given")):
        if not ("lumpsum" in q or "emi" in q or "fee structure" in q):
            return _SQL["discount_fees"]

    # Average revenue per student — check before generic collection/course
    if _has(q, _SIG["avg_student"]) and (_has(q, _SIG["collect"]) or _has(q, _SIG["student_count"])):
        return _SQL["avg_revenue_student"]

    # Course-level queries — before generic collection so "course revenue" routes correctly
    if _has(q, _SIG["course_type"]):
        return _SQL["course_type_revenue"]
    if _has(q, _SIG["course"]):
        if _has(q, _SIG["collect"]) or "revenue" in q or "earning" in q:
            return _SQL["course_revenue"]
        if _has(q, _SIG["student_count"]) or "admission" in q or "enroll" in q:
            return _SQL["course_enrollment"]
        # default: course revenue
        return _SQL["course_revenue"]

    # Collection / fee paid
    if _has(q, _SIG["collect"]):
        if _has(q, _SIG["monthly"]):
            return _SQL["monthly_collection"]
        if _has(q, _SIG["branch"]):
            return _SQL["branch_collection"]
        if _has(q, _SIG["yoy"]):
            return _SQL["yoy_collection"]
        # Collection dashboard default KPI is all-time when no month filter
        if dash == "collection" and not _THIS_MONTH.search(q):
            return _SQL["total_collection_alltime"]
        return _SQL["total_collection"]

    # Bad debt / dropout recovered — before generic bad-debt routing
    if ("recovered" in q or "recovery" in q) and (
        "bad debt" in q or "dropout" in q or _has(q, _SIG["writeoff"])
    ):
        return _SQL["bad_debt_recovered"]

    # Dropout / bad debt — previous vs new vs all-time
    if _has(q, _SIG["dropout"]) or "bad debt" in q:
        if _mentions_previous(q):
            return _SQL["prev_dropout_baddebt"]
        if ("new" in q or "newly" in q) and "new student" not in q:
            return _SQL["new_dropout_baddebt"]
        if _has(q, _SIG["branch"]) or any(w in q for w in ["which", "wise", "top", "most", "highest", "worst", "rank"]):
            return _SQL["branch_dropout"]
        return _SQL["dropout_baddebt"]

    # Pending dues / outstanding
    if _has(q, _SIG["pending"]):
        return _SQL["pending_dues"]

    # Discount / fee structure
    if _has(q, _SIG["discount"]):
        return _SQL["discount_fees"]

    # Writeoff / recovery / bad debt recovered
    if _has(q, _SIG["writeoff"]) or ("recovered" in q and ("bad debt" in q or "dropout" in q)):
        return _SQL["bad_debt_recovered"]

    # Refunds
    if _has(q, _SIG["refund"]):
        return _SQL["refunds"]

    # Batch / capacity
    if _has(q, _SIG["batch"]):
        return _SQL["batch_capacity"]

    # Student-related — order matters (specific before general)
    if not _is_compound_question(q) and (
        "previous student" in q or "prev student" in q or "old student" in q
        or ("previous" in q and _has(q, _SIG["student_count"]) and "paid" in q)
    ):
        return _SQL["prev_students"]
    if _has(q, _SIG["new_student"]):
        return _SQL["new_students"]
    if _has(q, _SIG["active_student"]) or ("active" in q and _has(q, _SIG["student_count"])):
        return _SQL["active_students"]
    if _has(q, _SIG["student_count"]):
        # monthly enrollment trend
        if _has(q, _SIG["monthly"]):
            return _SQL["monthly_enrollment"]
        # branch-wise enrollment
        if _has(q, _SIG["branch"]):
            return _SQL["branch_enrollment"]
        # new students — skip when asking about CRM lead "Enrolled" status
        crm_enrolled_lead = "enrolled" in q and (
            _has(q, _SIG["enquiry"]) or "lead" in q or "marketing" in q or dash == "marketing"
        )
        if not crm_enrolled_lead and (
            "new" in q or "this year" in q or "enrolled" in q or "joined" in q or "last 12" in q
        ):
            return _SQL["new_students"]
        # generic student count without "active" → do not default to active SQL
        return None

    # Branch queries not caught above
    if _has(q, _SIG["branch"]):
        if _has(q, _SIG["monthly"]):
            return _SQL["branch_enrollment"]
        return _SQL["branch_collection"]

    # Monthly trend — fallback by context
    if _has(q, _SIG["monthly"]):
        return _SQL["monthly_collection"]

    # No match → LLM handles it
    return None


def _extract_text(result: dict) -> str:
    content = result.get("output", {}).get("message", {}).get("content", [])
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def _parse_json_response(raw: str) -> dict:
    import re as _re
    raw = _re.sub(r'```[a-z]*\n?', '', raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"No JSON in response: {raw[:200]}")


def _run_query(sql: str, db: str) -> list[dict]:
    sql = sql.strip()
    if not sql.upper().startswith("SELECT"):
        raise ValueError("Only SELECT queries are allowed")
    conn_fn = analytics_db._crm_conn if db == "crm" else analytics_db._conn
    with conn_fn() as conn:
        with conn.cursor() as cur:
            # Remove ONLY_FULL_GROUP_BY so month-label queries don't fail
            cur.execute("SET SESSION sql_mode = (SELECT REPLACE(@@sql_mode,'ONLY_FULL_GROUP_BY',''))")
            cur.execute(sql)
            return [dict(r) for r in (cur.fetchall() or [])]


def _analytics_bedrock_client() -> BedrockClient:
    """Reuse one Bedrock client for analytics — avoids per-request init."""
    global _analytics_bedrock
    if _analytics_bedrock is None:
        _analytics_bedrock = BedrockClient()
    return _analytics_bedrock


@app.post("/analytics/chat")
async def analytics_chat(req: AnalyticsChatRequest, authorization: str | None = Header(default=None)):
    """
    Analytics assistant pipeline:
    normalize → LLM intent → verified SQL registry → validate → execute
    → deterministic format → optional LLM explanation → answer + debug
    """
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    _evict_stale_analytics_sessions()
    analytics_session_last_seen[req.session_id] = time.time()

    raw_filters = req.filters or {}
    from features.auth.guard import locked_centre_id
    from features.auth.service import session_from_header

    locked = locked_centre_id(session_from_header(authorization))
    branch_filter = [locked] if locked else (raw_filters.get("branches") or [])
    pipeline_req = PipelineChatRequest(
        question=req.question.strip(),
        dashboard=req.dashboard,
        session_id=req.session_id,
        filters=AnalyticsFilters(
            branches=branch_filter,
            months=raw_filters.get("months") or [],
        ),
        locked_branch_id=locked,
    )

    try:
        bedrock = _analytics_bedrock_client()
        loop = asyncio.get_event_loop()
        history = analytics_sessions.get(req.session_id, [])
        session_context = analytics_session_context.get(req.session_id)

        result = await loop.run_in_executor(
            _agent_executor,
            lambda: run_analytics_pipeline(pipeline_req, bedrock, history, session_context),
        )

        answer = result["answer"]
        from shared.text_display import ascii_safe_display
        answer = ascii_safe_display(answer)
        result["answer"] = answer
        history.append({"role": "user", "content": req.question})
        history.append({"role": "assistant", "content": answer})
        analytics_sessions[req.session_id] = history[-20:]
        dbg = result.get("debug") or {}
        if dbg.get("intent") and dbg.get("intent") != "unknown":
            analytics_session_context[req.session_id] = {
                "intent": dbg.get("intent"),
                "branch_ids": dbg.get("branch_ids"),
                "effective_months": dbg.get("effective_months"),
                "dashboard": req.dashboard,
            }

        return _make_json_safe(result)

    except Exception:
        logging.error("Analytics chat error:\n%s", traceback.format_exc())
        return {
            "answer": (
                "I could not answer that question right now. "
                "Please try rephrasing with a specific metric "
                "(e.g. collection, enrollment, leads) and time range "
                "(e.g. last 12 months, this month, branch name)."
            ),
            "debug": {"error": "internal_error"},
        }


ALLOWED_EXTENSIONS = (".csv", ".pdf", ".docx")

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    global _cached_files
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: CSV, PDF, DOCX")

    tmp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}_{file.filename}")
    try:
        content = await file.read()
        with open(tmp_path, "wb") as f:
            f.write(content)

        s3_key = file.filename
        await asyncio.to_thread(s3.upload_file, tmp_path, s3_key)

        if agent:
            await asyncio.to_thread(agent.add_file, s3_key)
            try:
                _cached_files = s3.list_all_files()
            except Exception:
                pass

        return {"message": f"Uploaded and indexed {file.filename}", "key": s3_key}
    except Exception as e:
        logging.error("Upload error:\n%s", traceback.format_exc())
        raise HTTPException(500, f"Upload failed: {e}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

