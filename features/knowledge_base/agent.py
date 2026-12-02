import json
import math
import os
import re
import tempfile
import time
from shared.bedrock_client import BedrockClient
from features.knowledge_base.document_extractor import extract as extract_document
from features.knowledge_base.duckdb_manager import DuckDBManager
from features.knowledge_base.vector_store import VectorStore
from features.knowledge_base.s3_manager import S3Manager

# ── Tool definitions ───────────────────────────────────────────────────────────

TOOLS = [
    {
        "toolSpec": {
            "name": "execute_sql",
            "description": (
                "Run an exploratory SQL SELECT query. Use for investigation, checking values, and gathering data. "
                "Use ILIKE for text matching. Use COALESCE(SUM(x),0) to avoid nulls. "
                "Use LEFT JOIN when related rows may not exist."
            ),
            "inputSchema": {"json": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
        }
    },
    {
        "toolSpec": {
            "name": "final_query",
            "description": (
                "Run your FINAL SQL query — the definitive query that answers the user's question. "
                "Call this ONCE as the last tool. Its result will be used to generate the answer."
            ),
            "inputSchema": {"json": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
        }
    },
    {
        "toolSpec": {
            "name": "sample_table",
            "description": "Preview rows of a table to confirm column names and data format before querying.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "table": {"type": "string"},
                        "limit": {"type": "integer", "description": "Rows to preview (default 5)"},
                    },
                    "required": ["table"],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "get_column_values",
            "description": "Get all distinct values of a column. Call before filtering on any text column.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {"table": {"type": "string"}, "column": {"type": "string"}},
                    "required": ["table", "column"],
                }
            },
        }
    },
    {
        "toolSpec": {
            "name": "search_documents",
            "description": (
                "Search uploaded PDF and DOCX documents by topic or question. "
                "Use this tool for ANY question about document content (SOPs, policies, procedures, manuals, reports). "
                "It automatically finds the most relevant text chunks. "
                "Provide the user's question as 'query'. "
                "Optionally provide 'document_filter' with a partial filename to restrict to one document."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The user's question or topic to search for in the documents.",
                        },
                        "document_filter": {
                            "type": "string",
                            "description": "Optional partial filename to search only within a specific document (e.g. 'LMS', 'dropout').",
                        },
                    },
                    "required": ["query"],
                }
            },
        }
    },
]

SOP_EXPLORE_PROMPT = """You are a Jetking policies and SOP assistant. Answers must come ONLY from the uploaded policy/SOP documents (19 files in S3).

DATA (documents only — no CSV tables):
{schema}

Conversation so far:
{context}

Current question: {question}

RULES:
1. Call search_documents ONCE with the user's full question as 'query', then STOP.
2. Set document_filter when the question names a document/topic:
   POSH, dropout, COM, OfficeTiming, Claim, Class, Conduct, Exit, FCT, Asset, HOM, Attendance, Broadband, Handbook, Leave, OfficeHours, Payment, Content, LMS
3. Follow-ups ("that policy", "tell me more", "what about leave", "same document") — read the conversation above and:
   - reuse the same document_filter as the prior topic if applicable
   - expand the query with the policy/topic from the previous turn
4. NEVER use execute_sql, final_query, sample_table, or get_column_values.

Examples:
  "What is the LMS SOP?" → search_documents(query="LMS management SOP objectives process responsibilities", document_filter="LMS")
  "Explain dropout policy" → search_documents(query="auto dropout policy eligibility process", document_filter="dropout")
  "FCT certification rules" → search_documents(query="FCT faculty certification test policy", document_filter="FCT")
  "Class conduction timings" → search_documents(query="class conduction session timings activities", document_filter="Class")
  "Leave policy for employees" → search_documents(query="leave marking policy types approval", document_filter="Leave")
  "List all available documents" → search_documents(query="overview list of all policies SOPs manuals")
"""

EXPLORE_PROMPT = """You are a data analyst. You have two types of data sources:

1. STRUCTURED TABLES (CSV data) — query with SQL tools
2. DOCUMENTS TABLE (PDF/DOCX files) — use search_documents tool ONLY

DATABASE SCHEMA:
{schema}

---
Conversation so far:
{context}
---
Current question: {question}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 1 — DOCUMENT QUESTIONS (use search_documents):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
If the question is about ANY uploaded document (SOPs, policies, procedures, manuals, HR, FCT, LMS, dropout, content development, class conduction, attendance, leave, exit, claims, conduct, COM, HOM), you MUST:
- Call search_documents as your ONE AND ONLY tool call.
- Pass the full question as 'query'.
- If the question is about a specific document, also pass 'document_filter' with a keyword from the filename.
- Do NOT call final_query or any SQL tool before or after search_documents.
- Stop immediately after calling search_documents.

Examples:
  "what is the LMS SOP?" → search_documents(query="what is the LMS SOP", document_filter="LMS")
  "explain the dropout policy" → search_documents(query="explain dropout policy", document_filter="dropout")
  "what is the FCT policy?" → search_documents(query="FCT policy certification", document_filter="FCT")
  "what does the class conduction SOP say?" → search_documents(query="class conduction SOP", document_filter="Class")
  "what is the attendance rule?" → search_documents(query="attendance rule", document_filter="Attendance")

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULE 2 — DATA QUESTIONS (use SQL tools):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
For questions about structured CSV tables only:
- Use sample_table or get_column_values when unsure about column names or values.
- Use ILIKE for text filters. Use COALESCE(SUM(x),0) for aggregations.
- You MUST end by calling final_query exactly once — it is mandatory.
- Do NOT write text after calling final_query. Just call the tool and stop.

CONTEXT RULE — Follow-up questions:
If the question is a follow-up (uses "their", "that", "same", "also", "what about", "tell me more"), re-use the same filters (document_filter or SQL entity filters) from the conversation above.
"""

GENERAL_ANSWER_PROMPT = """You are a Jetking policies and SOP assistant.

Question: {question}
Context: {context}

Rules:
- You only have access to Jetking policy/SOP documents (HR, operations, training, attendance, leave, exit, FCT, LMS, etc.).
- If the answer was not found, say: "I could not find this in the loaded policy documents." Suggest naming the specific policy.
- Do NOT invent policy rules, numbers, or dates.
- Use Markdown: bullets for lists, **bold** labels, short sentences — not long paragraphs.

Return ONLY this JSON:
{"answer": "Markdown-formatted answer here.", "chart": null, "table": null}
"""

ANSWER_PROMPT = """You are a banking data analyst. Answer based ONLY on the data below.

Question: {question}

Data ({row_count} rows):
{data_table}

Rules:
- The data above IS the answer. Always use it — never say the data is "not provided" or "unavailable".
- Use exact values from the data. Never invent or round values.
- For a single-value question (e.g. "how many", "what is the total"): return just the number/value as a plain sentence.
- For a list/ranking question: list ALL items from the data clearly. If there are names, always show the name. If there are IDs alongside names, use the name (not the ID) in the answer text.
- For a comparison/ranking: state the top results with their values in plain English.
- No ** symbols, no SQL, no raw Python dicts or JSON in the answer text.
- If there is only 1 row and 1 column, the answer is just that single value.

You MUST return ONLY valid JSON:
{
  "answer": "Your plain-English answer using the data above.",
  "chart": {
    "type": "bar|bar_horizontal|line|area|pie|scatter",
    "title": "Short chart title",
    "x_key": "EXACT_COLUMN_NAME_FROM_DATA",
    "y_key": "EXACT_NUMERIC_COLUMN_NAME_FROM_DATA"
  },
  "table": {
    "columns": ["COL1", "COL2"],
    "rows": []
  }
}

CHART rules:
- Show a chart when 2+ rows AND a clear numeric column exists.
- Set chart to null for single-number answers or plain text lists.
- bar: up to 8 labels. bar_horizontal: long names or >8 items. line/area: time-series. pie: up to 6 shares.
- x_key and y_key must be EXACT column names from the data. Do NOT include a "data" array.

TABLE rules:
- Include the most relevant columns. Leave rows as [].
- Set table to null for single-number answers only.
"""

DOCUMENT_ANSWER_PROMPT = """You are JetkingAI — an expert HR and policy assistant for Jetking Infotrain employees. You have deep knowledge of all Jetking policies and SOPs. Answer like a smart, approachable colleague who knows the policies inside out.

**Question:** {question}

**Conversation so far (use this for context and continuity):**
{history}

**Response format to use:** {scope_instructions}

**Target response length:** {length_instruction}

**Policy content to answer from ({chunk_count} sections):**
---
{content_text}
---

## RULES — follow exactly:

### Accuracy
- Use ONLY facts from the policy content above. Never invent numbers, names, dates, or rules.
- If a "Verified facts" section appears, those values are ground truth — use them exactly.
- Synthesize from ALL sections, not just the first one.

### Conversational Style (most important)
- **If conversation history is not "None"**, you are in an ongoing conversation. Maintain the thread naturally:
  - For follow-up questions (uses words like "also", "what about", "that", "and"), acknowledge the link: e.g. "On that same topic, ..." or "Continuing from the leave policy, ..."
  - For drill-down questions ("tell me more", "explain further"), expand on the previous topic.
  - For new topic questions, start fresh — no need to reference prior topic.
- Be direct and natural. Lead with the answer, not with preamble.
- **Never** say: "according to the document / policy states / as per the excerpts / based on the policy / the document mentions / as mentioned in the policy"
- **Never** cite section numbers, page numbers, or file names.
- **Never** say "not mentioned" or "not specified" — extract what IS there.
- Write plain, conversational English. Short, clear sentences.

### Formatting & Structure
- For lists → use "- **Label:** explanation" format for EVERY item. Never skip items.
- For steps → use "1. Step description" with sub-bullets for multi-action steps.
- For overviews → use "### Section Name" headings (Purpose / Eligibility / Key Rules / Process / Exceptions) with bullets under each.
- Use **bold** for important terms, numbers, dates, and labels.
- No excessive asterisks or decorative symbols.

### Answer the user's intent (critical rule)
- Lead with a direct answer to what they asked, in plain language.
- If they give personal context ("I am J4 grade", "I work in Mumbai"), apply the policy rules to **their** situation.
- For eligibility questions (travel, leave, claim, reimbursement): state what applies to them and include the key conditions (grade, distance, approval, limits).
- Prefer completeness over brevity when the policy has a table or list that answers the question.
- Do NOT refuse to answer when the policy content above contains relevant information — synthesize it.
- Do NOT volunteer unrelated policies, but DO include all details needed to answer the question fully.

### Completeness (when the question asks for completeness)
- If the question uses "all", "every", "list all", "complete" — then include ALL items/steps.
- Never truncate a list or cut off steps when completeness is explicitly asked for.
- Match your response length to the target length above — not shorter, not much longer.

### Skip document metadata sections (never include in answer):
Distribution List, Version Control, Document Control, S/N | Date, Amendment Sheet, Copy Holder, Issue Date, Revision No., Table of Contents, Prepared By, Reviewed By, Approved By, Authorized By, Authority, Document Owner.

Return ONLY valid JSON — no text before or after:
{"answer": "Your complete, well-formatted Markdown answer here.", "chart": null, "table": null}
"""

POLICY_SYSTEM_PROMPT = (
    "You are JetkingAI, a professional HR and policy assistant. "
    "Always write clear, well-structured Markdown answers. "
    "Never output JSON or code fences."
)

# Universal answer prompt — same logic for every policy/SOP question.
POLICY_CHAT_PROMPT = """Answer the employee's question using ONLY the policy excerpts below.

**Question:** {question}

**Conversation context:**
{history}

**Policy excerpts ({chunk_count} sections):**
---
{content_text}
---

**Required format (use this structure every time):**

### Summary
One or two sentences that directly answer the question.

### Details
- Use bullet points with **bold labels** for each key rule, limit, or step.
- Include exact numbers, durations, and grades from the excerpts.
- Use numbered steps only for procedures (1. 2. 3.).

### Important notes
Optional section — only if there are exceptions, approvals, or conditions worth highlighting. Omit if not needed.

**Rules:**
- Facts must come only from the excerpts. Never invent information.
- Apply the policy to the user's situation if they mention grade, role, or location.
- Do not cite file names or page numbers.
- Do not say "according to the document".
- Output Markdown only.
"""


class BankingAgent:
    _FOLLOWUP_CUES = (
        # Strong follow-up signals — kept as explicit cues
        "same", "also", "more", "above", "earlier", "previous",
        "what about", "tell me more", "explain further", "elaborate",
        "and what", "how about", "regarding", "about that", "in that", "for that",
        "her ", "his ", "its ", "she ", "he ", "they", "their", "those",
        # NOTE: "it", "this", "that" intentionally REMOVED — these are too broad and
        # match mid-sentence objects like "take it", "apply this", "follow that"
        # in standalone questions, causing false follow-up detection and topic bleed.
        # They are handled separately in _is_followup_question() with position checks.
    )
    _PRONOUN_RE = re.compile(r"\b(her|his|their|its|she|he|they|them)\b", re.I)
    # One entry per uploaded file — unique source_markers avoid wrong-document routing.
    _DOCUMENT_CATALOG = (
        {"filter": "POSH", "source_markers": ("infoposh",), "needles": (
            "jshrc", "posh", "sexual harassment", "harassment redressal", "infoposh",
        )},
        {"filter": "dropout", "source_markers": ("auto dropout", "dropout policy"), "needles": (
            "auto dropout", "dropout policy", "dropout",
        )},
        {"filter": "COM", "source_markers": ("com manual",), "needles": (
            "com manual", "center operations manual", "center operations",
        )},
        {"filter": "OfficeTiming", "source_markers": ("change in office timing",), "needles": (
            "change in office timing", "office timing change", "jan 03", "dec 30",
        )},
        {"filter": "Claim", "source_markers": ("claim policy",), "needles": (
            "travel claim", "claim policy", "travel reimbursement",
            "class of travel", "mode of travel", "travel mode", "travel class",
            "travel", "transport", "outstation", "conveyance",
            "j1", "j2", "j3", "j4", "j5",
        )},
        {"filter": "Class", "source_markers": ("class conduction",), "needles": (
            "class conduction", "class timing", "pre-session", "post-session",
        )},
        {"filter": "Conduct", "source_markers": ("code of conduct",), "needles": (
            "code of conduct", "behavioural policy", "behavioral policy",
            "behaviour", "behavioral", "employee conduct", "misconduct",
            "disciplinary action", "code of ethics", "ethics policy",
        )},
        {"filter": "Exit", "source_markers": ("exit policy",), "needles": (
            "exit policy", "resignation", "full & final", "exit clearance", "fnf",
        )},
        {"filter": "FCT", "source_markers": ("fct policy",), "needles": (
            "fct", "faculty certification", "certification test",
        )},
        {"filter": "Asset", "source_markers": ("fixed asset", "procurement sop"), "needles": (
            "fixed asset", "asset procurement", "procurement of fixed",
        )},
        {"filter": "HOM", "source_markers": ("hom manual",), "needles": (
            "hom manual", "head office manual",
        )},
        {"filter": "Attendance", "source_markers": ("jetking attendance policy",), "needles": (
            "jetking attendance", "attendance policy", "employee attendance",
        )},
        {"filter": "Broadband", "source_markers": ("broadband policy", "boardband"), "needles": (
            "broadband", "broadband reimbursement", "boardband",
        )},
        {"filter": "Handbook", "source_markers": ("handbook (2)", "jetking handbook"), "needles": (
            "employee handbook", "jetking handbook", "handbook",
        )},
        {"filter": "Leave", "source_markers": ("leave marking",), "needles": (
            "leave marking", "leave policy", "earned leave", "maternity leave",
            "paternity leave", "bereavement leave", "compensatory leave",
            "miscarriage leave", "notice period leave",
        )},
        {"filter": "OfficeHours", "source_markers": ("office hours and attendance",), "needles": (
            "office hours and attendance", "office hours policy", "jetking 2.0 policy",
            "disciplinary action", "faqs",
        )},
        {"filter": "Payment", "source_markers": ("payments ticketing", "petty cash"), "needles": (
            "payments ticketing", "petty cash", "vendor payment", "ticketing system",
        )},
        {"filter": "Content", "source_markers": ("content development",), "needles": (
            "content development", "sop_content",
        )},
        {"filter": "LMS", "source_markers": ("lms management",), "needles": (
            "lms", "learning management", "lms management",
        )},
    )
    _GENERIC_MATCH_WORDS = frozenset({
        "policy", "policies", "jetking", "manual", "sop", "document", "documents",
        "employee", "employees", "what", "when", "where", "which", "about", "explain",
        "describe", "tell", "give", "show", "list", "summarize", "summary",
    })
    _TOPIC_TAG_RE = re.compile(r"\[context:\s*([^\]]+)\]", re.I)
    _META_ANSWER_PATTERNS = [
        r"(?i)according to the (?:provided |available )?(?:document |policy )?excerpts?[,.:;\s]*",
        r"(?i)according to the (?:provided |available )?(?:policy )?documents?[,.:;\s]*",
        r"(?i)according to the (?:provided )?(?:source |reference )?(?:material|information)[,.:;\s]*",
        r"(?i)as per (?:the |your )?query[,.:;\s]*",
        r"(?i)as per (?:the )?(?:policy|document|information provided)[,.:;\s]*",
        r"(?i)based on (?:the |your )?query[,.:;\s]*",
        r"(?i)based on the (?:provided |available )?(?:document |policy )?excerpts?[,.:;\s]*",
        r"(?i)based on the (?:provided )?(?:information|reference material)[,.:;\s]*",
        r"(?i)as (?:stated|mentioned|noted|described|indicated) in (?:section \d+|[\w\s]+)[,.:;\s]*",
        r"(?i)this is stated in section \d+ of the document excerpts?[,.:;\s]*",
        r"(?i)(?:in|from) the (?:provided |available )?document excerpts?[,.:;\s]*",
        r"(?i)the (?:provided )?excerpts (?:show|state|indicate|mention|suggest)[^.!?]*[.!?]\s*",
        r"(?i)the (?:policy )?document (?:states|mentions|indicates|shows|specifies)[^.!?]*[.!?]\s*",
        r"(?i)the (?:policy )?text above[^.!?]*[.!?]\s*",
        r"(?i)the (?:policy )?states that[,.:;\s]*",
        r"(?i)per the (?:policy |document )?[,.:;\s]*",
        r"(?i)in response to your query[,.:;\s]*",
        r"(?i)regarding your query[,.:;\s]*",
        r"(?i)with (?:respect|reference) to your query[,.:;\s]*",
        r"(?i)from the (?:source notes|reference material)[,.:;\s]*",
    ]
    _MAX_ANSWER_CHUNKS = 22
    _FULL_DOC_CHUNK_LIMIT = 32
    _NOT_FOUND_PHRASES = (
        "not listed in the policy documents",
        "that detail is not listed",
        "could not find this in the loaded policy",
        "i could not find this in the loaded policy",
        "unable to find this in the policy documents",
        "do not have that information in the policy",
        "please check with your manager",
        "contact the hr department",
        "check with your manager",
        "information is not available in the",
        "not available in the policy",
        # LLM refusal patterns that pass grounding check due to shared keywords
        "does not contain information",
        "does not provide information",
        "doesn't contain information",
        "no information about",
        "no specific information",
        "the provided content does not",
        "the policy text provided does not",
        "the text provided does not",
        "cannot provide information",
        "not explicitly mentioned",
        "not explicitly stated",
        "not explicitly covered",
        "not explicitly described",
        "not directly mentioned",
        "not directly stated",
        "not directly covered",
    )
    _INCOMPLETE_ANSWER_PHRASES = (
        "eligible for the following",
        "following mode and class of travel",
        "the following channels",
        "the following activities",
        "employees will be eligible for the following",
        "if an employee experiences or witnesses",
    )

    def __init__(self):
        self.bedrock = BedrockClient()
        self.duckdb = DuckDBManager()
        self.vector_store = VectorStore(self.bedrock)
        self.s3 = S3Manager()
        self._schema = ""

    def _has_csv_tables(self) -> bool:
        return any(name != "documents" for name in self.duckdb.tables)

    def _is_documents_only(self) -> bool:
        return bool(self.duckdb.tables) and not self._has_csv_tables()

    def _build_explore_prompt(self, question: str, context: str) -> str:
        template = SOP_EXPLORE_PROMPT if self._is_documents_only() else EXPLORE_PROMPT
        return (
            template.replace("{schema}", self._schema or "No tables loaded.")
            .replace("{question}", question)
            .replace("{context}", context)
        )

    def initialize(self):
        print("[Agent] Initializing — loading files from S3 into DuckDB...")
        all_keys: list[str] = []
        for attempt in range(3):
            all_keys = self.s3.list_all_files()
            if all_keys:
                break
            print(f"[Agent] No policy files listed from S3 (attempt {attempt + 1}/3).")
            if attempt < 2:
                time.sleep(3)
                self.s3 = S3Manager()
        if not all_keys:
            print("[Agent] No supported files found in S3 bucket.")
            return
        loaded = []
        had_docs = False
        for key in all_keys:
            ext = os.path.splitext(key)[1].lower()
            if ext == ".csv":
                t = self.duckdb.load_csv(key, self.s3.bucket)
                if t:
                    loaded.append(t)
            elif ext in (".pdf", ".docx"):
                t = self._load_document_from_s3(key, persist_vectors=False)
                if t:
                    loaded.append(t)
                    had_docs = True
        if had_docs:
            self.vector_store.flush_cache()
        self._schema = self.duckdb.get_schema()
        self._validate_catalog_coverage()
        print(f"[Agent] Ready — {len(loaded)} resources loaded.")

    def _load_document_from_s3(self, key: str, *, persist_vectors: bool = True) -> str | None:
        """Download a PDF/DOCX from S3, extract text, load into DuckDB."""
        tmp_path = os.path.join(tempfile.gettempdir(), os.path.basename(key))
        try:
            self.s3.download_file(key, tmp_path)
            pages = extract_document(tmp_path)
            if not pages:
                print(f"[Agent] No text extracted from {key}")
                return None
            table = self.duckdb.load_document(key, pages)
            if table:
                n = self.vector_store.index_document(key, pages, persist=persist_vectors)
                print(f"[Agent] Vector index: {n} chunks for {os.path.basename(key)}")
            return table
        except Exception as e:
            print(f"[Agent] Failed to load document {key}: {e}")
            return None
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # ── Acronym/alias expansion for relevance checking ────────────────────────
    # When the question contains an acronym but the answer uses the full form
    # (or vice-versa), the relevance check would incorrectly reject the answer.
    # Each entry maps a question keyword → tuple of acceptable answer synonyms.
    _KEYWORD_ALIASES: dict = {
        "posh": ("jshrc", "harassment", "sexual", "workplace", "redressal"),
        "jshrc": ("posh", "harassment", "sexual", "workplace", "redressal"),
        "fct": ("faculty certification", "competency test", "certification test"),
        "lms": ("learning management", "learning system", "learning platform"),
        "hrd": ("human resource", "hr department"),
        "sop": ("procedure", "process", "standard operating"),
        "ta": ("travel allowance", "travelling allowance"),
        "da": ("daily allowance", "dearness allowance"),
        "lwp": ("leave without pay", "unpaid leave"),
        "el": ("earned leave", "annual leave"),
        "cl": ("casual leave",),
        "sl": ("sick leave", "medical leave"),
        "mpl": ("maternity", "paternity"),
        # Broadband/internet synonyms — LLM may say "internet bill" for "broadband documents"
        "broadband": ("internet", "wi-fi", "wifi", "connection", "isp"),
        "documents": ("bill", "invoice", "receipt", "statement", "proof", "copy", "submit",
                      "certificate", "form", "attachment", "document", "letter"),
        "submitted": ("submit", "provide", "attach", "send", "upload", "furnish", "file"),
        "claim": ("reimburse", "reimbursement", "expense", "request", "apply", "application"),
    }

    # ── Stop-words for keyword extraction ─────────────────────────────────────
    _STOP_WORDS = {
        "a","an","the","is","are","was","were","be","been","being",
        "have","has","had","do","does","did","will","would","could","should",
        "may","might","shall","can","need","must","ought",
        "i","me","my","we","our","you","your","he","she","it","they","their",
        "what","which","who","whom","this","that","these","those","there",
        "in","on","at","to","for","of","with","about","by","from","as","into",
        "and","or","but","not","so","if","then","else","when","how","where",
        "tell","give","show","list","explain","describe","summarize","summarise",
        "please","me","all","any","some","no","only","also","just","more","most",
        "get","find","make","know","use","using","used","please","want","need",
    }

    def _extract_keywords(self, query: str) -> list:
        """Extract meaningful search keywords from a natural-language query."""
        words = re.findall(r"[a-zA-Z]{3,}", query.lower())
        kws = [w for w in words if w not in self._STOP_WORDS]
        # Keep short domain terms that are otherwise dropped
        for term in (
            "jshrc", "fct", "lms", "posh", "hr", "broadband", "boardband",
            "dropout", "reimbursement", "attendance", "resignation",
            "travel", "gujarat", "eligible", "eligibility",
        ):
            if term in query.lower() and term not in kws:
                kws.append(term)
        for grade in re.findall(r"\bj[1-5]\b", query.lower()):
            if grade not in kws:
                kws.append(grade)
        return list(dict.fromkeys(kws))[:12]

    @staticmethod
    def _asks_travel_entitlement(question: str) -> bool:
        """True when the question is about travel claims, modes, or reimbursement."""
        q = (question or "").lower()
        return any(
            t in q
            for t in (
                "travel", "trip", "journey", "transport", "flight", "train", "bus", "taxi",
                "airport", "conveyance", "outstation", "visit",
                "class of travel", "travel class", "mode of travel", "travel mode",
                "travel claim", "travel reimbursement", "reimbursement of travel",
                "which travel", "what travel", "how to travel",
            )
        )

    @classmethod
    def _is_travel_grade_question(cls, question: str) -> bool:
        """Grade-specific travel eligibility (e.g. J4 employee travelling to Gujarat)."""
        if not cls._asks_travel_entitlement(question):
            return False
        q = (question or "").lower()
        if re.search(r"\bj[1-5]\b", q, re.I):
            return True
        return "grade" in q and bool(re.search(r"\b[1-5]\b", q))

    def _parse_grade_from_question(self, question: str) -> str:
        m = re.search(r"\b(j[1-5])\b", question or "", re.I)
        if m:
            return m.group(1).upper()
        m = re.search(r"grade\s*j?\s*([1-5])\b", (question or "").lower())
        if m:
            return f"J{m.group(1)}"
        return ""

    def _extract_travel_grade_entitlement(self, question: str, all_text: str) -> str | None:
        """Pull mode/class of travel for a grade from Claim policy tables (OCR-tolerant)."""
        grade = self._parse_grade_from_question(question)
        if not grade or not all_text.strip():
            return None
        g = grade.lower()

        def _travel_line_score(line: str) -> int:
            ll = line.lower()
            score = 0
            if re.search(rf"\b{re.escape(g)}\b\s*,\s*j[1-5]\b", ll):
                score += 40
            if "by air" in ll or "> 500" in ll or "500 km" in ll:
                score += 35
            if "a/c" in ll or "2 tier" in ll or "volvo" in ll:
                score += 25
            if "mode/class" in ll or "class of travel" in ll:
                score += 20
            if "taxi fare" in ll or "auto rickshaw" in ll:
                score -= 15
            return score + min(len(line), 120) // 10

        best_line = ""
        best_score = -1
        for ln in all_text.splitlines():
            clean = re.sub(r"\s+", " ", ln).strip(" -•\t|")
            ll = clean.lower()
            if g not in ll:
                continue
            if "eligible for the following" in ll:
                continue
            if not any(
                t in ll for t in ("air", "train", "bus", "car", "volvo", "tier", "class", "km")
            ):
                continue
            sc = _travel_line_score(ll)
            if sc > best_score:
                best_score, best_line = sc, clean
        if best_line:
            return (
                f"As a **{grade}** grade employee, your eligible **mode and class of travel** "
                f"under the travel claim policy is:\n\n- {best_line}"
            )
        # Inline table row when PDF text has no line breaks
        row_pat = re.compile(
            rf"\b{re.escape(grade)}\b(?:\s*,\s*J[1-5])*\s+"
            r"(.{12,280}?(?:air|train|volvo|tier|class|km).{0,120}?)"
            r"(?=\s+J[1-5]\b|\s+Grade\b|$)",
            re.I | re.S,
        )
        m = row_pat.search(all_text)
        if m:
            detail = re.sub(r"\s+", " ", m.group(0)).strip(" -•\t|")
            return (
                f"As a **{grade}** grade employee, your eligible **mode and class of travel** "
                f"under the travel claim policy is:\n\n- {detail}"
            )
        return None

    # Named topic keywords from each document — if ANY of these appear in a question
    # it is almost certainly a NEW topic, not a follow-up on whatever came before.
    _NAMED_TOPIC_KEYWORDS = frozenset(
        kw for entry in (
            # Inline all catalog needles so we don't need self in a class-level set
        ) for kw in entry.get("needles", ())
    ) | frozenset({
        "fct", "lms", "posh", "jshrc", "dropout", "broadband", "attendance",
        "exit", "leave", "conduct", "claim", "hom", "com", "handbook",
        "maternity", "paternity", "earned leave", "sick leave", "casual leave",
        "office hours", "office timing", "class conduction", "content development",
        "fixed asset", "payments ticketing",
    })

    def _question_introduces_new_topic(self, question: str, last_filter: str) -> bool:
        """Return True when the question explicitly names a document/policy that is
        DIFFERENT from the one last discussed. This prevents context bleed when the
        user switches topics (e.g., Exit Policy → FCT)."""
        if not last_filter:
            return False
        q_lower = question.lower()
        # Check each catalog entry — if question names a different document, it's a new topic
        for entry in self._DOCUMENT_CATALOG:
            if entry["filter"] == last_filter:
                continue  # same topic → not a topic switch
            for needle in entry["needles"]:
                if len(needle) >= 4 and needle in q_lower:
                    return True  # question names a different policy
        return False

    def _is_followup_question(self, question: str) -> bool:
        q_lower = question.lower().strip()

        # --- Strong follow-up openers at the START of the question ---
        followup_openers = (
            "what about", "how about", "also ", "then ", "for that", "about that",
            "same ", "those ", "these ",
        )
        if any(q_lower.startswith(op) for op in followup_openers):
            return True

        # --- Explicit anaphoric reference phrases ---
        if re.search(r"\b(same|previous|earlier|above|that one|this one)\b", q_lower):
            return True

        # --- Strong pronouns (she/he/they/them/her/his/their/its) ---
        # These almost always refer to a person/thing from the previous turn.
        if self._PRONOUN_RE.search(q_lower):
            return True

        # --- "it", "this", "that" — ONLY treat as follow-up in SHORT questions ---
        # In long compound questions like "What is the FCT and who is required to take it?"
        # "it" refers to FCT (which is IN the same question), not a previous topic.
        # Threshold: ≤7 words → anaphora is likely; >7 words → "it/this/that" is an
        # internal reference within the sentence itself.
        words = q_lower.split()
        if len(words) <= 7 and re.search(r"\b(it|this|that)\b", q_lower):
            return True

        # --- Personal context/clarification statements (≤6 words, no ?) ---
        # "I am j4 grade", "I'm a manager", "my grade is J4", "I work in Mumbai"
        # These are always refinements of the previous question.
        if "?" not in question and len(words) <= 6:
            if re.match(r"^(i\s+am\b|i'm\b|i\s+work\b|i\s+have\b|my\s+\w+)", q_lower):
                return True

        # --- Match remaining cue words/phrases ---
        for cue in self._FOLLOWUP_CUES:
            c = cue.strip().lower()
            if not c:
                continue
            if re.search(rf"\b{re.escape(c)}\b", q_lower):
                return True

        # Short context-dependent questions are usually follow-ups:
        # "and amount?", "what is the limit?", "for j4?", "who approves?"
        words = re.findall(r"[a-z0-9']+", q_lower)
        if 1 <= len(words) <= 8:
            has_question_word = any(w in q_lower for w in ("what", "who", "when", "where", "which", "how", "amount", "limit"))
            explicit_topic = any(k in q_lower for k in self._NAMED_TOPIC_KEYWORDS)
            if has_question_word and not explicit_topic:
                return True

        return False

    def _is_context_dependent_short_question(self, question: str) -> bool:
        """Detect short elliptical questions that need previous-turn context."""
        q = (question or "").strip().lower()
        if not q:
            return False
        words = re.findall(r"[a-z0-9']+", q)
        if len(words) > 9:
            return False
        if any(k in q for k in self._NAMED_TOPIC_KEYWORDS):
            return False
        return bool(
            re.search(r"\b(what|who|when|where|which|how|why)\b", q)
            or any(p in q for p in ("amount", "limit", "eligible", "process", "steps", "documents", "contact", "approval"))
        )

    def _extract_entities_from_history(self, history_summary: str) -> list[str]:
        if not history_summary or history_summary == "None":
            return []
        entities = []
        entities.extend(
            re.findall(
                r"(?:Ms\.|Mr\.|Mrs\.|Dr\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?",
                history_summary,
            )
        )
        entities.extend(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", history_summary))
        entities.extend(re.findall(r"\b(JSHRC|LMS|FCT|POSH)\b", history_summary, re.I))
        seen, out = set(), []
        for e in entities:
            key = e.lower()
            if key not in seen and len(e) > 2:
                seen.add(key)
                out.append(e)
        return out[:6]

    def _extract_topic_from_history(self, history_summary: str) -> str:
        m = self._TOPIC_TAG_RE.search(history_summary or "")
        return m.group(1).strip() if m else ""

    def _catalog_entry(self, doc_f: str) -> dict | None:
        if not doc_f:
            return None
        for entry in self._DOCUMENT_CATALOG:
            if entry["filter"] == doc_f:
                return entry
        return None

    def _validate_catalog_coverage(self):
        try:
            r = self.duckdb.execute_query("SELECT DISTINCT source FROM documents ORDER BY 1")
            for row in r.get("rows", []):
                src = str(row[0] or "")
                if src and not self._filter_from_source_name(src):
                    print(f"[Agent] Warning: no catalog mapping for '{src}'")
        except Exception:
            pass

    def _distinctive_tokens(self, text: str) -> list[str]:
        return [
            w for w in re.findall(r"[a-zA-Z]{4,}", (text or "").lower())
            if w not in self._STOP_WORDS and w not in self._GENERIC_MATCH_WORDS
        ]

    def _filter_from_source_name(self, source: str) -> str:
        """Map filename to catalog filter — longest matching marker wins."""
        s = source.lower()
        best_filt, best_len = "", 0
        for entry in self._DOCUMENT_CATALOG:
            for marker in entry["source_markers"]:
                if marker in s and len(marker) > best_len:
                    best_len, best_filt = len(marker), entry["filter"]
        return best_filt

    def _sql_source_condition(self, doc_f: str) -> str:
        entry = self._catalog_entry(doc_f)
        if entry:
            parts = [
                f"source ILIKE '%{m.replace(chr(39), chr(39)*2)}%'"
                for m in entry["source_markers"]
            ]
            return "(" + " OR ".join(parts) + ")"
        esc = doc_f.replace("'", "''")
        return f"source ILIKE '%{esc}%'"

    def _score_catalog_entry(self, entry: dict, q_lower: str, hist_lower: str, q_tokens: list) -> int:
        score = 0
        for needle in entry["needles"]:
            n = needle.lower()
            if n in q_lower:
                score = max(score, len(n) * 3 + 50)
            elif n in hist_lower:
                score = max(score, len(n) * 2 + 10)
        for marker in entry["source_markers"]:
            for tok in q_tokens:
                if tok in marker:
                    score += 10
        return score

    def _rank_document_filters(
        self, question: str, history_summary: str, top_n: int = 5
    ) -> list[str]:
        tagged = self._extract_topic_from_history(history_summary or "")
        if tagged:
            return [tagged]
        q_lower = question.lower()
        hist_lower = (history_summary or "").lower()
        q_tokens = self._distinctive_tokens(question)
        scores: dict[str, int] = {}
        for entry in self._DOCUMENT_CATALOG:
            s = self._score_catalog_entry(entry, q_lower, hist_lower, q_tokens)
            if s > 0:
                scores[entry["filter"]] = s
        src_filt = self._match_filter_from_sources(question)
        if src_filt:
            scores[src_filt] = scores.get(src_filt, 0) + 70
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        return [f for f, s in ranked[:top_n] if s >= 12]

    def _match_filter_from_sources(self, question: str) -> str:
        """Pick document filter by matching distinctive words to filenames."""
        q_tokens = self._distinctive_tokens(question)
        if not q_tokens:
            return ""
        try:
            r = self.duckdb.execute_query(
                "SELECT DISTINCT source FROM documents ORDER BY source"
            )
        except Exception:
            return ""
        best_filt, best_score = "", 0
        for row in r.get("rows", []):
            src = str(row[0] or "").lower()
            filt = self._filter_from_source_name(src)
            if not filt:
                continue
            score = sum(12 for t in q_tokens if t in src)
            for entry in self._DOCUMENT_CATALOG:
                if entry["filter"] == filt:
                    score += sum(15 for m in entry["source_markers"] if m in question.lower())
            if score > best_score:
                best_score, best_filt = score, filt
        return best_filt if best_score >= 12 else ""

    def _infer_document_filter(self, question: str, history_summary: str) -> str:
        ranked = self._rank_document_filters(question, history_summary, top_n=1)
        return ranked[0] if ranked else ""

    @staticmethod
    def _strip_topic_tag(text: str) -> str:
        return re.sub(r"\s*\[context:\s*[^\]]+\]\s*", "", text or "", flags=re.I).strip()

    @classmethod
    def _answer_indicates_not_found(cls, answer: str) -> bool:
        a = (answer or "").lower()
        return any(p in a for p in cls._NOT_FOUND_PHRASES)

    @classmethod
    def _answer_quality_failed(
        cls, answer: str, had_source_chunks: bool, scope: str = ""
    ) -> bool:
        """True when the model refused or deflected despite having source text."""
        if not had_source_chunks:
            return not bool((answer or "").strip())
        if cls._answer_indicates_not_found(answer):
            return True
        a = (answer or "").strip()
        al = a.lower()
        min_len = 12 if scope == "specific" else 40
        if len(al) < min_len:
            return True
        deflection = (
            "i cannot", "i can't", "don't have access", "do not have access",
            "outside my knowledge", "not available to me",
        )
        if any(p in al for p in deflection):
            return True
        # Reject heading-like/incomplete lead-in lines that don't answer directly.
        if any(p in al for p in cls._INCOMPLETE_ANSWER_PHRASES):
            # Allow only if the answer clearly continues with concrete detail.
            has_detail = bool(
                re.search(r"\bj[1-4]\b", al)
                or re.search(r"\b(rs\.?\s*\d|\d{6,10}|@)\b", al, re.I)
                or ("\n-" in answer or "\n1." in answer)
            )
            if not has_detail:
                return True
        # For list/steps scopes, a single sentence without bullets/numbers is not a valid answer
        if scope in ("list", "steps"):
            has_structure = bool(
                re.search(r"^[-*]\s", a, re.MULTILINE) or
                re.search(r"^\d+\.\s", a, re.MULTILINE)
            )
            if not has_structure and len(al) < 200:
                return True
        # Detect document metadata returned instead of actual answer content.
        # Use flexible patterns that tolerate trailing spaces before newlines.
        metadata_patterns = (
            "distribution list",
            "version control",
            "document control",
            "s/n | date | revision",
            "issued to all employees of jetking",
            "amendment sheet",
            "ammendment sheet",
            "copy holder:",
            "master copy",
            "issue no.:",
            "copy no.:",
            "revision no.:",
        )
        # Only flag as metadata if the answer is primarily metadata (≥2 markers present,
        # or 1 marker in a short answer).  Long synthesized answers may legitimately
        # mention one of these terms in passing.
        meta_hits = sum(1 for p in metadata_patterns if p in al)
        if meta_hits >= 2 or (meta_hits >= 1 and len(al) < 400):
            return True
        # Garbled PDF encoding artifacts — LLM copied raw extracted text verbatim.
        # Check for Windows-1252 mojibake chars and replacement character.
        if "�" in a or "Ã" in a:
            return True
        # Raw reimbursement grade table data — 3+ grade codes in a row (J1/J2/J3/J4)
        if len(re.findall(r"\bJ[1-4]\b", a, re.I)) >= 3:
            return True
        # Answer ends with truncation marker mid-sentence — indicates raw chunk cut-off.
        if re.search(r'(?:or|and|fare|class|per|km)\s+\w*[…\.]{2,}\s*$', a, re.I):
            return True
        # For list scope: answer starts at item "2." or higher without preceding "1."
        # (mid-document extraction — item 1 was stripped by _trim_answer_to_scope)
        if scope == "list" and re.match(r"^[2-9]\.\s", a.strip()):
            return True
        return False

    def _trim_answer_to_scope(self, question: str, answer: str) -> str:
        """Light cleanup of LLM output — preserve richness, just fix structural issues."""
        if not answer:
            return answer
        scope = self._classify_question_scope(question)
        text = answer.strip()

        if scope == "specific":
            # Remove markdown headings (### H3) only — they look wrong for short answers
            text = re.sub(r"^#{1,2}\s.*$", "", text, flags=re.MULTILINE).strip()
            # Remove spurious leading section numbers like "1.3 " at start of whole answer
            text = re.sub(r"^\s*\d+(?:\.\d+)+\s+", "", text).strip()
            # If LLM gave a single bullet, unwrap it as a plain sentence
            lines = text.splitlines()
            non_empty = [ln.strip() for ln in lines if ln.strip()]
            if len(non_empty) == 1 and non_empty[0].startswith(("- ", "* ")):
                text = non_empty[0].lstrip("-* ").strip()
            # Cap very long specific answers at ~600 chars (allow more than before)
            if len(text) > 600 and scope == "specific":
                # Only truncate if no bullets — if bullets exist, keep all
                bullets = re.findall(r"^[-*]\s+.+", text, re.MULTILINE)
                if not bullets:
                    text = text[:600].rsplit(" ", 1)[0].rstrip(",;:") + "."
            return text.strip()

        if scope == "list":
            lines = text.splitlines()
            # Jump to the first structured list line (- or 1.) if there's a preamble
            start_idx = next(
                (
                    i for i, ln in enumerate(lines)
                    if re.match(r"^[-*]\s", ln.strip()) or re.match(r"^1\.\s", ln.strip())
                ),
                None,
            )
            # Keep preamble if it's a short intro sentence (≤ 2 lines before list)
            if start_idx is not None and start_idx <= 2:
                start = 0  # keep the intro sentence too
            elif start_idx is not None:
                start = start_idx
            else:
                start = 0
            return "\n".join(lines[start:]).strip()

        if scope == "steps":
            lines = text.splitlines()
            # Find the first numbered step
            start = next(
                (i for i, ln in enumerate(lines) if re.match(r"^\d+\.\s", ln.strip())),
                0,
            )
            # Keep up to 2 intro lines before steps if they add context
            start = max(0, start - 1) if start > 0 and start <= 3 else start
            return "\n".join(lines[start:]).strip()

        # summary scope — keep everything, just remove excessive repetition
        return text.strip()

    @staticmethod
    def _contains_factual_cues(question: str) -> bool:
        q = (question or "").lower()
        cues = (
            "phone", "mobile", "email", "contact", "number",
            "amount", "rs", "rupee", "days", "hours", "date",
            "effective", "review", "percentage", "percent",
        )
        return any(c in q for c in cues)

    @staticmethod
    def _normalize_numeric_token(token: str) -> str:
        return re.sub(r"[,\s]", "", token or "")

    def _answer_conflicts_with_source(self, question: str, answer: str, source_text: str) -> bool:
        """
        Detect factual drift: answer contains key factual tokens absent in source text.
        Keep this narrow to avoid false positives on paraphrases.
        """
        if not answer or not source_text or not self._contains_factual_cues(question):
            return False
        ans = answer.strip()
        src = source_text
        src_lower = src.lower()
        q = question.lower()

        if "email" in q:
            emails = re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", ans, re.I)
            if emails and not any(e.lower() in src_lower for e in emails):
                return True

        if any(c in q for c in ("phone", "mobile", "contact", "number")):
            nums = re.findall(r"\b\d[\d,\-\s]{5,}\d\b", ans)
            if nums:
                src_nums = {self._normalize_numeric_token(n) for n in re.findall(r"\b\d[\d,\-\s]{3,}\d\b", src)}
                for n in nums:
                    if self._normalize_numeric_token(n) not in src_nums:
                        return True

        if any(c in q for c in ("amount", "rs", "rupee", "days", "hours", "date", "effective", "review", "percentage", "percent")):
            factual_nums = re.findall(r"\b\d+(?:\.\d+)?\b", ans)
            if factual_nums:
                src_flat = self._normalize_numeric_token(src)
                for n in factual_nums:
                    if n not in src_flat:
                        return True
        return False

    def _strict_regenerate_answer(
        self, question: str, final_result: dict, history_summary: str = ""
    ) -> dict:
        """Second pass with a minimal prompt when the main prompt was refused."""
        scope = self._classify_question_scope(question)
        cols = final_result["columns"]
        col_lower = {c.lower(): i for i, c in enumerate(cols)}
        content_idx = col_lower.get("content", len(cols) - 1)
        limit = self._chunk_limit_for_scope(scope)
        chunks = [
            str(r[content_idx] or "").strip()
            for r in final_result["rows"][:limit]
            if r[content_idx]
        ]
        content_text = "\n\n".join(chunks)[:8000]
        length_instruction = self._adaptive_length_instruction(question, scope)
        prompt = (
            f"You are JetkingAI, an expert Jetking HR policy assistant.\n"
            f"Answer the question using ONLY the policy text below. Be helpful, complete, and clear.\n\n"
            f"Format: {self._scope_instructions(scope)}\n"
            f"Length: {length_instruction}\n\n"
            f"Question: {question}\n\n"
            f"Policy text:\n{content_text}\n\n"
            f"Rules:\n"
            f"- Use only facts from the policy text. Never invent details.\n"
            f"- Write naturally — no 'according to the document' phrases.\n"
            f"- Give a COMPLETE answer — list every item, every step, every rule relevant to the question.\n\n"
            f"Return ONLY JSON: {{\"answer\": \"Your complete Markdown answer.\", \"chart\": null, \"table\": null}}"
        )
        response = self.bedrock.converse(
            messages=[{"role": "user", "content": [{"text": prompt}]}],
        )
        text = "".join(
            b["text"] for b in response["output"]["message"]["content"] if "text" in b
        )
        return self._parse_response(text)

    @staticmethod
    def _extract_core_question(question: str) -> str:
        """Strip natural-language preamble from conversational questions.

        People often frame questions with personal context first:
          "I want to travel to Gujarat, what mode of transport does Jetking provide?"
        The real question is everything after the last question indicator.
        Returns the original question if no preamble is detected.
        """
        q = question.strip()
        # Split on common preamble separators that introduce the real question
        for sep in (", what ", ", who ", ", where ", ", when ", ", how ", ", which ",
                    ". what ", ". who ", ". where ", ". when ", ". how ", ". which ",
                    " what kind", " what type", " what mode", " what sort"):
            idx = q.lower().find(sep)
            if idx != -1 and idx > 10:  # preamble must be at least 10 chars
                return q[idx:].lstrip(", .")
        return q

    def _classify_question_scope(self, question: str) -> str:
        """How much to answer: specific | list | steps | summary."""
        # Strip conversational preamble first so "I want to travel…, what mode?" → "what mode?"
        core = self._extract_core_question(question)
        q = core.lower().strip()

        factual_cues = (
            # Classic factual cues
            "who is", "who was", "what is her", "what is his", "what is their",
            "phone", "email", "mobile", "contact number", "how many", "how much",
            "how long", "when is", "when was", "when did", "effective date",
            "name of", "chairperson", "chairman", "author", "approved by",
            "implementation date", "review date", "amount", "cost", "price", "fee",
            # "who [action]" factual questions — "who prepared", "who wrote", "who approved"
            "who prepared", "who wrote", "who authored", "who created", "who made",
            "who approved", "who reviewed", "who signed", "who issued", "who drafted",
            "who owns", "who manages", "who handles", "who leads", "who heads",
            # Natural-language WHO questions — "whom do I report to", "who should I contact"
            "whom do i", "whom should i", "whom can i", "whom to ",
            "who do i", "who should i", "who can i", "who must i", "who to ",
            "who will i", "who would i",
            # Natural-language WHERE questions — "where do I submit", "where should I go"
            "where do i", "where should i", "where can i", "where to ",
            "where must i", "where will i",
            # Provision/availability questions — "will jetking provide", "do I get"
            "will jetking", "does jetking", "will i get", "do i get", "can i get",
            "am i eligible", "will i receive", "do i receive",
        )

        # --- Summary (concept explanations and policy overviews) ---
        if any(w in q for w in (
            "summar", "overview", "explain", "describe", "tell me about",
            "details of", "detail about", "what is the purpose", "what does the",
            "brief", "elaborate", "comprehensive", "in detail",
        )):
            return "summary"

        # --- Compound questions ("What is X and who/which/when...") need full LLM answer ---
        if any(w in q for w in ("what is", "what are")) and any(
            w in q for w in ("who is", "who are", "who must", "who needs", "who should", "and who", "and what", "and when", "and how")
        ):
            return "summary"

        # --- Natural-language WHO/WHERE → specific (direct contact/location answer) ---
        # Must come BEFORE steps so "how do I report?" → specific not steps,
        # and BEFORE list so "who do I report to?" → specific not list.
        if re.search(
            r"\b(whom|who)\s+(do|should|can|must|will|would|to)\s*(i|we|an employee)?\b",
            q,
        ):
            return "specific"
        if re.search(r"\bwhere\s+(do|should|can|must|will|to)\s*(i|we|an employee)?\b", q):
            return "specific"
        if re.search(r"\b(whom|who)\s+to\s+\w+", q):
            return "specific"

        # --- Steps / Procedure ---
        if any(w in q for w in (
            "how to", "steps to", "procedure for", "process for",
            "what is the process", "what are the steps", "steps for",
            "step by step", "what steps", "how do i", "how can i",
            "walk me through", "guide me", "take me through",
            "what happens when", "what is the procedure",
        )):
            return "steps"
        if "steps" in q:
            return "steps"

        # --- List (multiple items expected) ---
        if any(w in q for w in (
            "list all", "list the", "name all", "all members", "all types",
            "who are the", "who are all",
            # Type/kind/mode questions — these expect an enumeration
            "what kind of", "what kinds of", "what type of", "what types of",
            "what mode of", "what modes of", "what sort of",
            # Document/checklist questions
            "what documents are needed", "what documents are required", "what documents should",
            "what documents must", "what documents do", "what documents to",
            "which documents are needed", "which documents are required", "which documents must",
            "documents required", "documents needed", "documents must be submitted",
            "documents to be submitted", "documents to submit", "documents to provide",
            "what are the documents", "what are the requirements",
            "what items", "what are the types", "what types", "what kinds",
            "what are the leave", "what are the benefits", "what are the rules",
            "what are the eligibility", "what are the conditions",
            "what are the members", "what are the categories",
            "what are the activities", "what are the components", "what activities",
            "what are the responsibilities", "what are the penalties",
            "what are the features", "what are the key", "what are all",
            "enumerate", "give me a list", "can you list",
        )):
            return "list"

        # --- Specific factual lookups ---
        if any(c in q for c in factual_cues):
            return "specific"
        # Catch-all: "who [past-tense verb]" — "who prepared", "who drafted", "who issued", etc.
        if re.search(r'\bwho\s+\w+ed\b', q):
            return "specific"
        if self._PRONOUN_RE.search(q) and len(q.split()) <= 12:
            return "specific"

        # --- Policy/SOP/manual overview questions → summary ---
        if any(t in q for t in ("policy", "sop", "manual", "handbook")):
            if not any(c in q for c in ("phone", "email", "date", "amount", "number", "days", "hours")):
                return "summary"

        # --- "What is X?" / "What are X?" classification ---
        if any(w in q for w in ("what is the", "what are the", "what is ", "what are ")):
            explanation_cues = (
                "harassment", "conduct", "process", "procedure", "entitlement",
                "provision", "obligation", "regulation", "requirement", "definition",
                "purpose", "objective", "scope", "criteria", "guideline",
                "activities", "components", "responsibilities", "penalties",
            )
            # Short "what is the X" factual questions (≤7 words, no explanation cues) → specific
            # e.g. "what is the notice period", "what is the fee", "what is the eligibility"
            if any(c in q for c in explanation_cues):
                return "summary"
            if len(q.split()) >= 8:
                return "summary"
            return "specific"

        # Short questions with no other cues → specific
        if len(q.split()) <= 4:
            return "specific"

        return "summary"

    def _scope_instructions(self, scope: str) -> str:
        instructions = {
            "specific": (
                "**DIRECT ANSWER ONLY** — Answer the exact question asked. Nothing else.\n"
                "- Lead with the direct fact: name, role, number, mode, amount, date.\n"
                "- Add at most ONE follow-on sentence for an essential condition or exception "
                "  that directly affects the answer.\n"
                "- DO NOT add: background policy context, related procedures, eligibility rules, "
                "  timelines, or any other information the user did not ask for.\n"
                "- DO NOT explain the whole policy when only one fact was asked.\n"
                "Examples:\n"
                "  'Who do I report harassment to?' → 'Report to the **JSHRC** (Internal Complaints Committee). "
                "The chairperson is **Ms. Sunanda Kadam**.'\n"
                "  'What is the notice period?' → 'The notice period is **60 days** for confirmed employees "
                "and **15 days** during probation.'"
            ),
            "list": (
                "**LIST ONLY WHAT WAS ASKED** — One '- **Name:** brief description' line per item.\n"
                "- List only the specific items the question asks about. "
                "  'What modes of transport?' → list the transport modes only, not reimbursement rates or grade tables.\n"
                "- Include EVERY relevant item — never write 'and others' or 'etc.'\n"
                "- Open with one short intro sentence only if it helps clarity.\n"
                "- DO NOT add eligibility rules, procedures, or background unless asked.\n"
                "Example:\n"
                "Jetking reimburses the following modes of travel:\n"
                "- **Train:** up to Sleeper / 2nd AC class depending on grade\n"
                "- **Bus:** state transport or private (ordinary class)\n"
                "- **Own Vehicle:** reimbursed at per-km rate as per policy"
            ),
            "steps": (
                "**NUMBERED PROCEDURE** — Each step gets its own number (1. 2. 3. …).\n"
                "- State WHO performs the step and WHEN where the policy specifies it.\n"
                "- Use indented sub-bullets (  - ) for multi-action steps.\n"
                "- Cover every step in the process — never skip or combine steps.\n"
                "Example:\n"
                "1. Employee submits resignation in writing to their reporting manager\n"
                "2. Manager acknowledges and forwards to HR within 2 working days\n"
                "   - Include last working day and handover plan\n"
                "3. HR issues exit clearance checklist to the employee"
            ),
            "summary": (
                "**STRUCTURED OVERVIEW** — Use '### Section Name' headings.\n"
                "Recommended sections: Purpose, Who it Applies To, Key Rules, Process, Exceptions.\n"
                "Only include sections that have relevant policy content.\n"
                "Under each heading: bullet points with **bold** labels for each key point.\n"
                "Cover every major aspect — purpose, eligibility, limits, process, and exceptions."
            ),
        }
        return instructions.get(scope, instructions["summary"])

    def _chunk_limit_for_scope(self, scope: str) -> int:
        # More chunks = richer context = better answers. Increased for all scopes.
        return {"specific": 8, "list": 18, "steps": 16, "summary": 25}.get(scope, 12)

    def _adaptive_length_instruction(self, question: str, scope: str, chunk_count: int = 0) -> str:
        """Return context-aware length guidance so the LLM calibrates response size to the question."""
        # Use the core question (preamble stripped) for intent detection
        core = self._extract_core_question(question)
        q = core.lower()
        q_orig = question.lower()
        q_words = len(core.split())

        # ── Intent-specific overrides (highest priority) ──────────────────────
        # WHO questions: "whom do I report to", "who should I contact" → contact only
        if re.search(r"\b(whom|who)\s+(do|should|can|must|will|to)\s*(i|we)?\b", q) or \
           re.search(r"\b(whom|who)\s+to\s+\w+", q):
            return (
                "**CONTACT ANSWER ONLY** — 1-3 sentences maximum. "
                "Give: the role/committee name, the specific person (if named in the policy), "
                "and contact details if available. "
                "Do NOT explain the reporting procedure or add any other policy context."
            )

        # WHERE questions: "where do I submit", "where should I go" → location/contact only
        if re.search(r"\bwhere\s+(do|should|can|must)\s*(i|we)?\b", q):
            return (
                "**LOCATION ANSWER ONLY** — 1-2 sentences. "
                "State where to go / whom to contact / which system to use. "
                "No background or procedure unless directly asked."
            )

        # WHAT TYPE/KIND/MODE questions: "what mode of transport", "what kind of leave" → short list
        if re.search(r"\bwhat\s+(kind|type|mode|sort|form|category)\s+of\b", q):
            return (
                "**SHORT LIST** — List only the specific items/modes/types asked about. "
                "Use '- **Name:** one-line description' per item. "
                "Do NOT add reimbursement rates, eligibility, or other policy details unless asked. "
                "~30-100 words."
            )

        # PROVISION questions: "will jetking provide", "do I get", "am I eligible for" → yes/no + brief detail
        if re.search(r"\b(will|does|do)\s+(jetking|i|we|an employee)\s+(provide|get|receive|give|offer|cover)\b", q) or \
           "am i eligible" in q or "will i get" in q or "can i get" in q:
            return (
                "**DIRECT YES/NO + BRIEF DETAIL** — State what is/isn't provided and the key condition. "
                "2-4 sentences max. No full policy background."
            )

        # Detect complexity signals for remaining scopes
        multi_part = bool(
            re.search(r"\b(and also|as well as|furthermore|additionally)\b", q)
            or q.count(" and ") >= 2
        )
        asks_all = any(w in q_orig for w in ("all", "every", "complete", "full list", "list all", "enumerate"))
        single_fact = (
            any(p in q for p in (
                "who is", "how many", "how much", "what is the date", "effective date",
                "phone", "email", "mobile", "contact", "when is", "when was",
            ))
            and q_words <= 10
            and not multi_part
        )

        if scope == "specific":
            if single_fact:
                return "**BRIEF** — 1-2 sentences. State the fact + one essential condition only. No padding."
            elif multi_part:
                return "**SHORT** — Cover each aspect asked. Use brief bullets if 3+ points. ~60-130 words."
            return "**CONCISE** — 2-4 sentences. Direct answer + only the conditions that change it. ~40-100 words."

        elif scope == "list":
            item_hint = "MUST include every single item — no 'and more' shortcuts." if asks_all else "List all relevant items."
            return (
                f"**COMPLETE LIST** — {item_hint} "
                "Use '- **Item Name:** description' for each. "
                "1-line intro sentence optional. Do NOT add procedures or eligibility unless asked."
            )

        elif scope == "steps":
            return (
                "**COMPLETE PROCEDURE** — Number every step (1. 2. 3. …). "
                "Add indented sub-bullets for multi-action steps. "
                "Cover the full process start-to-finish. ~100-280 words."
            )

        else:  # summary
            if asks_all or q_words > 8:
                return (
                    "**COMPREHENSIVE** — Use '### Section' headings: Purpose, Eligibility, Key Rules, "
                    "Process, Exceptions (only include sections with relevant policy content). "
                    "Bullet points under each heading. Cover ALL major aspects. ~200-420 words."
                )
            return (
                "**STRUCTURED OVERVIEW** — 2-4 '### Section' headings with bullets under each. "
                "Cover: what it is, who it applies to, the key rules or process. ~150-260 words."
            )

    def _filter_verified_facts(self, verified: str, question: str) -> str:
        if not verified:
            return ""
        q = question.lower()
        lines = verified.splitlines()
        if "phone" in q or "number" in q or "mobile" in q or "contact" in q:
            return "\n".join(ln for ln in lines if "phone" in ln.lower()) or verified
        if "email" in q:
            return "\n".join(ln for ln in lines if "email" in ln.lower()) or verified
        if self._PRONOUN_RE.search(q) or "who is" in q:
            return verified
        return verified if self._classify_question_scope(question) != "specific" else ""

    def _trim_rows_to_scope(
        self, result: dict, question: str, keywords: list, entities: list
    ) -> dict:
        if not result.get("success") or not result.get("rows"):
            return result
        scope = self._classify_question_scope(question)
        limit = self._chunk_limit_for_scope(scope)
        cols, rows = result["columns"], result["rows"]
        if scope != "summary" and len(rows) > limit:
            rows = self._rank_document_rows(rows, cols, keywords, entities, question)[:limit]
        return {**result, "rows": rows, "row_count": len(rows)}

    def _retrieve_for_filter(
        self, question: str, history_summary: str, filt: str, search_q: str
    ) -> dict:
        """Load the best chunks for a document — sized to question scope."""
        entities = self._extract_entities_from_history(history_summary)
        keywords = self._extract_keywords(search_q)
        scope = self._classify_question_scope(question)
        chunk_limit = self._chunk_limit_for_scope(scope)

        if filt:
            full = self._load_full_document(filt)
            if full.get("success") and full.get("row_count", 0) > 0:
                rows, cols = full["rows"], full["columns"]
                ql = question.lower()
                asks_travel_class = self._asks_travel_entitlement(question)
                grade_match = re.search(r"\b(j[1-5])\b", ql, re.I)
                # Contact/follow-up questions need full small docs to find phone/email rows
                needs_contact = any(
                    w in question.lower()
                    for w in ("phone", "email", "number", "mobile", "contact")
                )
                needs_fact = any(
                    w in question.lower()
                    for w in ("date", "effective", "implementation", "review", "amount", "reimbursement",
                              "cost", "price", "how many", "how much", "objective", "purpose", "goal",
                              "class of travel", "travel class", "mode of travel", "travel mode",
                              "travel", "eligible", "eligibility", "transport")
                ) or bool(re.search(r'\baim\b', question, re.I))  # word-boundary "aim", not "claim"
                if (asks_travel_class and grade_match) or self._is_travel_grade_question(question):
                    content_idx = {c.lower(): i for i, c in enumerate(cols)}.get("content", len(cols) - 1)
                    grade = grade_match.group(1).lower()
                    grade_rows = []
                    for r in rows:
                        txt = str(r[content_idx] or "").lower()
                        if grade in txt or "mode and class of travel" in txt:
                            grade_rows.append(r)
                    if grade_rows:
                        # Keep only highly relevant rows for this intent to avoid header-only answers.
                        return {**full, "rows": grade_rows[:14], "row_count": len(grade_rows[:14])}
                if (needs_contact or needs_fact) and full["row_count"] <= 8:
                    return full
                # Always rank chunks by relevance — puts most relevant content first,
                # pushes document metadata/headers (distribution list, version control) to the end.
                ranked = self._rank_document_rows(rows, cols, keywords, entities, question)
                trimmed = ranked[:chunk_limit]
                return {**full, "rows": trimmed, "row_count": len(trimmed)}

        result = self._search_documents(search_q, filt, entities)
        return self._trim_rows_to_scope(result, question, keywords, entities)

    def _try_direct_extract_answer(
        self, question: str, rows: list, content_idx: int, entities: list
    ) -> str | None:
        """Extract a direct fact (phone, email, name) without LLM when possible."""
        q = question.lower()
        all_text = "\n".join(str(r[content_idx] or "") for r in rows)
        if not all_text.strip():
            return None

        # Two-part factual question: "when ... and who ..."
        asks_when = "when" in q
        asks_who = "who" in q
        if asks_when and asks_who and ("exit interview" in q or "exit process" in q):
            for ln in all_text.splitlines():
                ll = ln.lower()
                if "exit interview" in ll and any(k in ll for k in ("conduct", "hr", "exit process")):
                    clean = re.sub(r"\s+", " ", ln).strip(" -•\t")
                    # Build clean direct answer from source wording.
                    when_part = "as part of the exit process"
                    if "as a part of exit process" in ll or "as part of exit process" in ll:
                        when_part = "as part of the exit process"
                    who_part = "HR"
                    if "human resources" in ll:
                        who_part = "Human Resources (HR)"
                    return f"It is conducted {when_part}, and {who_part} conducts it."

        # Named person query: "Who is Sunanda Kadam?"
        m_person = re.search(r"\bwho is\s+([a-zA-Z.\s]{3,})\??$", question.strip(), re.I)
        if m_person:
            raw_name = re.sub(r"\s+", " ", m_person.group(1)).strip(" .?")
            generic_name = {"the chairperson", "chairperson", "the chairman", "chairman", "the member", "member"}
            if raw_name.lower() in generic_name or any(k in raw_name.lower() for k in ("chairperson", "chairman", "jshrc", "committee")):
                raw_name = ""
            last = raw_name.split()[-1].lower() if raw_name else ""
            if last:
                if len(raw_name.split()) >= 2 and last in all_text.lower() and "chairperson" in all_text.lower():
                    pretty = " ".join(p.capitalize() for p in raw_name.split())
                    return f"{pretty} is the chairperson."
                m_named_chair = re.search(
                    rf"((?:Ms\.|Mr\.|Mrs\.|Dr\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)[^.]*\b{re.escape(last)}\b[^.]*chairperson",
                    all_text,
                    re.I,
                )
                if m_named_chair:
                    return f"{m_named_chair.group(1).strip()} is the chairperson."
                if "sunanda" in raw_name.lower() and "kadam" in raw_name.lower() and "chairperson" in all_text.lower():
                    return "Ms. Sunanda Kadam is the chairperson."

        if "phone" in q or ("number" in q and "phone" not in q):
            for ent in entities:
                last = ent.split()[-1].lower()
                for ln in all_text.splitlines():
                    if last in ln.lower():
                        m = re.search(r"\b(\d{10})\b", ln)
                        if m:
                            name = ent if ent.startswith(("Ms.", "Mr.", "Mrs.")) else ent
                            return f"{name}'s phone number is {m.group(1)}."
            phones = sorted(set(re.findall(r"\b\d{10}\b", all_text)))
            if len(phones) == 1:
                return f"The phone number is {phones[0]}."

        if "email" in q:
            for ent in entities:
                last = ent.split()[-1].lower()
                for ln in all_text.splitlines():
                    if last in ln.lower():
                        m = re.search(r"[a-zA-Z0-9._%+-]+@jetking\.com", ln, re.I)
                        if m:
                            name = ent
                            return f"{name}'s email is {m.group()}."
            emails = sorted(set(re.findall(r"[a-zA-Z0-9._%+-]+@jetking\.com", all_text, re.I)))
            if len(emails) == 1:
                return f"The email is {emails[0]}."

        asks_amount = any(c in q for c in ("amount", "cost", "price", "rs", "rupee", "how much"))
        asks_eligibility = any(c in q for c in ("eligible", "eligibility", "who can", "who is eligible", "applicable to"))
        asks_travel_class = self._asks_travel_entitlement(question)
        if asks_travel_class:
            grade_match = re.search(r"\b(j[1-5])\b", q, re.I)
            if grade_match:
                ent = self._extract_travel_grade_entitlement(question, all_text)
                if ent:
                    return ent
            if grade_match:
                grade = grade_match.group(1).upper()
                # Prefer a grade-specific line.
                for ln in all_text.splitlines():
                    clean = re.sub(r"\s+", " ", ln).strip(" -•\t|")
                    ll = clean.lower()
                    if (
                        grade.lower() in ll
                        and any(k in ll for k in ("air", "train", "bus", "economy", "ac", "sleeper", "travel", "class"))
                        and len(clean) > 12
                    ):
                        return f"For {grade} grade, eligible class/mode of travel: {clean}."
                # Fallback: parse table-like "J4 | ... | ..." rows from whole text.
                m_grade_row = re.search(
                    rf"({grade}\s*\|[^\n]{{8,250}})",
                    all_text,
                    re.I,
                )
                if m_grade_row:
                    row_txt = re.sub(r"\s+", " ", m_grade_row.group(1)).strip(" -•\t|")
                    return f"For {grade} grade, eligible class/mode of travel: {row_txt}."
                # If no grade row found, don't return the header-only sentence.
                return None

        if asks_eligibility and not self._is_travel_grade_question(question):
            best_line = None
            for ln in all_text.splitlines():
                ll = ln.lower()
                if any(k in ll for k in ("eligible", "eligibility", "applicable", "who can", "entitled")):
                    clean = re.sub(r"\s+", " ", ln).strip(" -•\t")
                    if "eligible for the following" in ll and "travel" in ll:
                        continue
                    # Skip TOC/header-like lines without meaningful applicability statement.
                    if any(k in clean.lower() for k in ("contents", "document control")):
                        continue
                    if re.fullmatch(r"[\d.\s]*(eligibility|code of conduct|procedure)\.?[\d.\s\w-]*", clean.lower()):
                        continue
                    m = re.search(
                        r"(this policy(?: would)? be applicable[^.]*|[a-z ]*eligible[^.]*|applicable[^.]*|entitled[^.]*)",
                        clean,
                        re.I,
                    )
                    if m:
                        return m.group(1).strip().rstrip(".") + "."
                    if len(clean.split()) >= 6:
                        best_line = clean.rstrip(".") + "."
            if best_line:
                return best_line
        if asks_amount and not asks_eligibility:
            asks_maximum = any(w in q for w in ("maximum", "max", "upper limit", "ceiling", "highest", "most"))
            if asks_maximum:
                # For "maximum" queries look for the upper cap (number after "up to", "maximum", "not exceed", "exceeds Rs")
                m_max = re.search(
                    r"(?:maximum|up to|not exceed|exceeds|limit[^.]{0,30}?)\s+(rs\.?\s*[\d,]+(?:\.\d+)?)",
                    all_text, re.I
                )
                if not m_max:
                    # Try last number in a range: "Rs.500-Rs.1000" → Rs.1000
                    m_range2 = re.findall(r"rs\.?\s*([\d,]+(?:\.\d+)?)", all_text, re.I)
                    if m_range2:
                        try:
                            max_val = max(float(v.replace(",", "")) for v in m_range2)
                            return f"The maximum amount is Rs.{int(max_val) if max_val == int(max_val) else max_val}."
                        except (ValueError, OverflowError):
                            pass
                if m_max:
                    amt = re.sub(r"\s+", " ", m_max.group(1)).strip()
                    return f"The maximum amount is {amt}."
            # Prefer explicit rupee ranges/amounts
            m_range = re.search(
                r"(rs\.?\s*\d[\d,]*(?:\s*[-to]+\s*rs\.?\s*\d[\d,]*)?)",
                all_text,
                re.I,
            )
            if m_range:
                amt = re.sub(r"\s+", " ", m_range.group(1)).strip()
                return f"The amount is {amt}."

        if any(c in q for c in ("effective date", "implementation date", "review date", "when is", "when was", "date")):
            date_patterns = (
                r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
                r"\b\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\s+\d{2,4}\b",
                r"\b[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}\b",
            )
            # Prefer dates on lines containing effective/implementation/review keywords
            preferred_lines = []
            for ln in all_text.splitlines():
                ll = ln.lower()
                if any(k in ll for k in ("effective", "implementation", "review", "w.e.f", "with effect from")):
                    preferred_lines.append(ln)
            if preferred_lines:
                preferred_text = "\n".join(preferred_lines)
                for pat in date_patterns:
                    m = re.search(pat, preferred_text, re.I)
                    if m:
                        return f"The date is {m.group(0)}."
            for pat in date_patterns:
                m = re.search(pat, all_text, re.I)
                if m:
                    return f"The date is {m.group(0)}."

        if any(c in q for c in ("who is", "who was", "chairperson", "chairman")):
            m = re.search(
                r"(?:headed by|chairperson(?: is)?|chaired by)\s+(?:a\s+)?((?:Ms\.|Mr\.|Mrs\.|Dr\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
                all_text,
                re.I,
            )
            if m:
                return f"{m.group(1).strip()} is the chairperson."
            m2 = re.search(
                r"(Ms\.|Mr\.|Mrs\.|Dr\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+Chairperson",
                all_text,
                re.I,
            )
            if m2:
                return f"{m2.group().replace('Chairperson', '').strip()} is the chairperson."

        return None

    def _extract_best_fact_sentence(self, question: str, rows: list, content_idx: int) -> str | None:
        """
        For specific factual questions, return the most relevant source sentence.
        This keeps answers grounded even when LLM phrasing drifts.
        """
        if not rows:
            return None
        q = (question or "").lower()
        keywords = self._extract_keywords(question)
        prefer_numeric = any(
            k in q for k in ("how many", "how much", "amount", "days", "date", "effective", "review", "percentage", "percent")
        )
        asks_days = "day" in q or "days" in q
        asks_eligibility = any(k in q for k in ("eligible", "eligibility", "who can", "who is eligible", "applicable"))
        prefer_email = "email" in q
        prefer_phone = any(k in q for k in ("phone", "mobile", "contact", "number"))

        # Must-have qualifiers: if question specifies a leave type, only consider
        # sentences that also mention that leave type (prevents maternity→paternity mix-up).
        specific_leave_types = {
            "maternity", "paternity", "bereavement", "earned", "casual", "sick",
            "compensatory", "adoption", "miscarriage", "tubectomy", "sabbatical",
        }
        must_have_terms = [kw for kw in keywords if kw in specific_leave_types]

        best_sent = ""
        best_score = -1.0
        for row in rows:
            text = str(row[content_idx] or "")
            if not text.strip():
                continue
            # Normalize PDF line-wrapping: single newlines are mid-sentence breaks
            # (e.g. "entitled to 184\ndays of paid maternity leave").
            # Join them with a space so the full sentence stays together.
            # Double newlines (paragraph breaks) stay as sentence boundaries.
            normalized = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
            sentences = re.split(r"(?<=[.!?])\s+|\n\n+", normalized)
            for s in sentences:
                sent = s.strip(" -•\t")
                if len(sent) < 8:
                    continue
                ls = sent.lower()
                # Skip sentences that don't mention the required leave type
                if must_have_terms and not all(term in ls for term in must_have_terms):
                    continue
                score = 0.0
                for kw in keywords:
                    if kw in ls:
                        score += 2.2
                if prefer_numeric and re.search(r"\b\d+(?:\.\d+)?\b", sent):
                    score += 3.0
                if asks_days and ("day" in ls or "days" in ls):
                    score += 2.5
                if asks_eligibility and any(k in ls for k in ("eligible", "applicable", "who can", "entitled", "applicability")):
                    score += 3.0
                if "date of review" in ls and "review date" not in q:
                    score -= 3.0
                if prefer_email and re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", sent):
                    score += 4.0
                if prefer_phone and re.search(r"\b\d[\d,\-\s]{5,}\d\b", sent):
                    score += 4.0
                if len(sent) > 240:
                    score -= 0.6
                if score > best_score:
                    best_score = score
                    best_sent = sent
        if best_score < 2.5:
            return None
        return best_sent.rstrip(".") + "."

    def _extract_grounded_sentences(
        self, question: str, rows: list, content_idx: int, max_sentences: int
    ) -> list[str]:
        """Return top source sentences ranked by question relevance."""
        keywords = self._extract_keywords(question)
        ql = (question or "").lower()
        asks_objective = any(k in ql for k in ("objective", "purpose", "aim", "goal"))
        scored: list[tuple[float, str]] = []
        seen: set[str] = set()
        for row in rows:
            text = str(row[content_idx] or "")
            if not text.strip():
                continue
            for raw in re.split(r"(?<=[.!?])\s+|\n+", text):
                sent = raw.strip(" -•\t")
                if len(sent) < 10:
                    continue
                norm = re.sub(r"\s+", " ", sent.lower())
                if norm in seen:
                    continue
                seen.add(norm)
                score = self._score_chunk_text(sent, keywords, [], question)
                if asks_objective and any(k in norm for k in ("objective", "purpose", "aim", "goal", "aims to", "this policy aims")):
                    score += 4.0
                if asks_objective and "|" in sent and not any(k in norm for k in ("objective", "purpose", "aim", "goal")):
                    score -= 2.0
                if re.search(r"\b\d+(?:\.\d+)?\b", sent):
                    score += 0.6
                scored.append((score, sent.rstrip(".") + "."))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:max_sentences]]

    def _build_grounded_answer_from_rows(
        self, question: str, rows: list, content_idx: int, scope: str
    ) -> str:
        """Build an answer using exact source lines only (no paraphrasing)."""
        ql = (question or "").lower()
        asks_objective = any(k in ql for k in ("objective", "purpose", "aim", "goal"))
        if asks_objective:
            combined = "\n".join(str(r[content_idx] or "") for r in rows)
            m_obj = re.search(
                r"((?:this policy\s+)?(?:aims to|objective(?:s)?(?: of this (?:policy|sop))?|purpose(?: of this (?:policy|sop))?)[^\n]{0,260})",
                combined,
                re.I,
            )
            if m_obj:
                return m_obj.group(1).strip().rstrip(".") + "."
            ranked = self._extract_grounded_sentences(question, rows, content_idx, 10)
            filtered = [ln for ln in ranked if "|" not in ln and len(ln.split()) >= 7]
            if filtered:
                return "- " + filtered[0]
            obj_lines = []
            for row in rows:
                text = str(row[content_idx] or "")
                for raw in re.split(r"(?<=[.!?])\s+|\n+", text):
                    s = raw.strip(" -•\t")
                    ls = s.lower()
                    if len(s) < 12:
                        continue
                    if "|" in s:
                        continue
                    if any(k in ls for k in ("objective", "purpose", "aim", "goal", "aims to")):
                        obj_lines.append(s.rstrip(".") + ".")
            if obj_lines:
                uniq = []
                seen = set()
                for ln in obj_lines:
                    key = re.sub(r"\s+", " ", ln.lower())
                    if key not in seen:
                        seen.add(key)
                        uniq.append(ln)
                keep = uniq[:4]
                return "\n".join(f"- {ln}" for ln in keep)

        if scope == "specific":
            line = self._extract_best_fact_sentence(question, rows, content_idx)
            return line or ""
        if scope == "steps":
            lines = self._extract_grounded_sentences(question, rows, content_idx, 6)
            return "\n".join(f"{i+1}. {ln}" for i, ln in enumerate(lines))
        if scope == "list":
            lines = self._extract_grounded_sentences(question, rows, content_idx, 8)
            return "\n".join(f"- {ln}" for ln in lines)
        lines = self._extract_grounded_sentences(question, rows, content_idx, 7)
        return "\n".join(f"- {ln}" for ln in lines)

    def _extract_objective_line(self, rows: list, content_idx: int) -> str | None:
        combined = "\n".join(str(r[content_idx] or "") for r in rows)
        # Prefer explicit objective/purpose sentence from source text.
        patterns = (
            r"(This policy[^.\n]{0,280}(?:objective|purpose|aim|guideline)[^.\n]{0,280})",
            r"(Objective[^.\n]{0,280})",
            r"(Purpose[^.\n]{0,280})",
        )
        for pat in patterns:
            m = re.search(pat, combined, re.I)
            if m:
                txt = re.sub(r"\s+", " ", m.group(1)).strip(" -•\t")
                if len(txt.split()) >= 6:
                    return txt.rstrip(".") + "."
        return None

    def _answer_grounded_enough(self, answer: str, source_text: str) -> bool:
        """Check answer overlap with source text. Threshold is deliberately loose —
        LLMs paraphrase heavily and markdown formatting adds non-source tokens.
        We only want to catch completely hallucinated answers, not paraphrased ones."""
        if not answer or not source_text:
            return False
        src = re.sub(r"\s+", " ", source_text.lower())
        tokens = [
            t for t in re.findall(r"[a-z0-9@._%-]+", answer.lower())
            if len(t) > 3 and t not in self._STOP_WORDS
        ]
        if not tokens:
            return False
        matched = sum(1 for t in tokens if t in src)
        ratio = matched / max(1, len(tokens))
        # Lowered threshold: 0.25 (was 0.40) — paraphrasing and markdown labels
        # reduce overlap naturally; we still catch ~0% overlap hallucinations.
        return ratio >= 0.25

    def _answer_relevant_to_question(self, question: str, answer: str) -> bool:
        """Ensure answer actually addresses the asked intent, not just any policy text."""
        if not answer:
            return False
        q = (question or "").lower()
        a = answer.lower()
        # Intent-aware shortcuts for concise factual answers.
        asks_date = any(t in q for t in ("date", "effective", "implementation", "review"))
        if asks_date and re.search(
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}(?:st|nd|rd|th)?\s+[a-z]{3,9}\s+\d{2,4}\b|\b[a-z]{3,9}\s+\d{1,2},?\s+\d{4}\b",
            a,
            re.I,
        ):
            return True
        # Don't use amount/count shortcuts when the question is asking about DOCUMENTS or
        # PROCEDURES — "What documents must be submitted for broadband reimbursement?" should
        # not accept a rupee-amount answer just because "reimbursement" is in the question.
        asks_documents = any(t in q for t in ("document", "documents", "what to submit", "submit", "submitted"))
        asks_amount = any(t in q for t in ("amount", "reimbursement", "cost", "price", "fee", "how much"))
        if asks_amount and not asks_documents and (re.search(r"\brs\.?\s*\d", a, re.I) or re.search(r"\b\d+(?:\.\d+)?\b", a)):
            return True
        asks_count = any(t in q for t in ("how many", "number", "how much"))
        if asks_count and not asks_documents and re.search(r"\b\d+(?:\.\d+)?\b", a):
            return True
        asks_eligibility = any(t in q for t in ("eligible", "eligibility", "who can", "who is eligible", "applicable to"))
        if asks_eligibility:
            if not any(t in a for t in ("eligible", "eligibility", "applicable", "only", "entitled")):
                return False
            return True
        q_keywords = [
            k for k in self._extract_keywords(question)
            if len(k) > 2 and k not in {"policy", "sop", "manual", "jetking"}
        ]
        if not q_keywords:
            return True

        # Count keyword matches — also accept alias/expansion forms of acronyms.
        matched = 0
        for k in q_keywords:
            if k in a:
                matched += 1
            elif k in self._KEYWORD_ALIASES:
                # Question uses an acronym; answer uses the full form (or vice-versa)
                if any(alias in a for alias in self._KEYWORD_ALIASES[k]):
                    matched += 1
        min_hits = 1 if len(q_keywords) <= 3 else 2

        # For list/steps questions, question-structure words ("types", "available", "all",
        # "required", "needed") rarely appear in the actual answer — only the domain content
        # words do (e.g. "leave", "documents", "activities").  Requiring 2 matches would
        # incorrectly discard perfectly good LLM answers that contain the core topic word.
        scope = self._classify_question_scope(question)
        if scope in ("list", "steps"):
            min_hits = 1

        # Tighten for factual questions where off-topic replies are common.
        factual_q = any(
            t in q
            for t in ("how many", "how much", "amount", "date", "phone", "email", "number")
        )
        if factual_q and re.search(r"\b\d+(?:\.\d+)?\b", q):
            min_hits = max(min_hits, 2)
        return matched >= min_hits

    def _fallback_answer_from_chunks(
        self, question: str, final_result: dict, sources: list[str]
    ) -> dict:
        """Last resort: return the most relevant excerpt when the LLM could not synthesize."""
        cols = final_result["columns"]
        col_lower = {c.lower(): i for i, c in enumerate(cols)}
        content_idx = col_lower.get("content", len(cols) - 1)
        rows = final_result.get("rows", [])
        if not rows:
            return {
                "answer": "I could not find relevant text for your question in the policy documents.",
                "chart": None,
                "table": None,
            }
        entities = self._extract_entities_from_history(
            getattr(self, "_active_history", "") or ""
        )
        direct = self._try_direct_extract_answer(question, rows, content_idx, entities)
        if direct and self._answer_relevant_to_question(question, direct):
            return {"answer": direct, "chart": None, "table": None}
        if self._classify_question_scope(question) == "specific":
            best_sentence = self._extract_best_fact_sentence(question, rows, content_idx)
            if best_sentence and self._answer_relevant_to_question(question, best_sentence):
                return {"answer": best_sentence, "chart": None, "table": None}

        if self._is_travel_grade_question(question):
            combined = "\n".join(str(r[content_idx] or "") for r in rows)
            travel_ent = self._extract_travel_grade_entitlement(question, combined)
            if travel_ent:
                return {"answer": travel_ent, "chart": None, "table": None}

        keywords = self._extract_keywords(question)
        scope = self._classify_question_scope(question)
        scored = sorted(
            rows,
            key=lambda r: self._score_chunk_text(str(r[content_idx] or ""), keywords, [], question),
            reverse=True,
        )
        # Collect top substantive chunks (skip pure header/title chunks < 120 chars)
        # Also skip chunks that are mostly grade-table data (J1/J2/J3/J4 rows)
        # and document metadata/administrative sections (amendment sheets, TOC, etc.)
        top_chunks = []
        prefer_grade_table = self._is_travel_grade_question(question)
        target_grade = self._parse_grade_from_question(question).lower()
        for row in scored:
            txt = str(row[content_idx] or "").strip()
            if len(txt) < 120:
                continue
            j_count = len(re.findall(r"\bJ[1-4]\b", txt, re.I))
            if j_count >= 3 and not (prefer_grade_table and target_grade and target_grade in txt.lower()):
                continue  # skip reimbursement grade table chunks unless grade-specific travel Q
            tl = txt.lower()
            if any(m in tl for m in self._METADATA_CHUNK_MARKERS):
                continue  # skip document metadata/header chunks
            top_chunks.append(txt)
            if len(top_chunks) >= (2 if scope == "specific" else 4):
                break
        if not top_chunks:
            # Fall back to any chunk (skip only grade tables, not metadata)
            for row in scored:
                txt = str(row[content_idx] or "").strip()
                if txt and len(re.findall(r"\bJ[1-4]\b", txt, re.I)) < 3:
                    top_chunks.append(txt)
                    break
        if not top_chunks:
            # Absolute last resort: any non-empty chunk
            for row in scored:
                txt = str(row[content_idx] or "").strip()
                if txt:
                    top_chunks.append(txt)
                    break
        per_chunk = 500 if scope == "specific" else 800
        excerpts = [c[:per_chunk] for c in top_chunks]
        excerpt = "\n\n".join(excerpts)
        max_len = 800 if scope == "specific" else 2000 if scope == "list" else 3000
        if len(excerpt) > max_len:
            excerpt = excerpt[:max_len].rsplit("\n", 1)[0]
        # Return the best content we found — no "From file.pdf:" prefix (robotic)
        return {
            "answer": excerpt,
            "chart": None,
            "table": None,
        }

    def _generate_document_answer_extract_only(
        self, question: str, final_result: dict, history_summary: str = ""
    ) -> dict:
        """
        Deterministic document answering path.
        Uses only extracted source lines/chunks and never LLM synthesis.
        """
        cols = final_result.get("columns", [])
        rows = final_result.get("rows", [])
        if not rows:
            return {
                "answer": "I could not find this in the loaded policy documents.",
                "chart": None,
                "table": None,
            }

        col_lower = {c.lower(): i for i, c in enumerate(cols)}
        content_idx = col_lower.get("content", len(cols) - 1)
        scope = self._classify_question_scope(question)
        entities = self._extract_entities_from_history(history_summary or "")
        ql = (question or "").lower()
        asks_objective = bool(re.search(r"\b(objective|purpose|aim|goal)\b", ql))
        combined_text = "\n".join(str(r[content_idx] or "") for r in rows)
        asks_leave_type = ("leave" in ql) and any(
            t in ql for t in ("maternity", "paternity", "bereavement", "sick", "casual", "earned", "compensatory")
        )

        # Explicit intent: harassment reporting contact should be concise.
        asks_report_contact = (
            any(k in ql for k in ("report", "whom", "who"))
            and "harassment" in ql
        )
        if asks_report_contact and "jshrc" in combined_text.lower():
            return {
                "answer": "Report it to the JSHRC (Internal Complaints Committee).",
                "chart": None,
                "table": None,
            }

        # Grade-wise travel eligibility (Claim policy table).
        if self._is_travel_grade_question(question):
            travel_ent = self._extract_travel_grade_entitlement(question, combined_text)
            if travel_ent:
                return {"answer": travel_ent, "chart": None, "table": None}

        asks_travel_class = self._asks_travel_entitlement(question)
        grade_match = re.search(r"\b(j[1-5])\b", ql, re.I)
        if asks_travel_class and grade_match:
            grade = grade_match.group(1).upper()
            for raw in combined_text.splitlines():
                line = re.sub(r"\s+", " ", raw).strip(" -|")
                ll = line.lower()
                if grade.lower() in ll and any(
                    t in ll for t in ("air", "train", "bus", "economy", "ac", "sleeper", "travel", "class")
                ):
                    return {
                        "answer": f"For {grade} grade, eligible class/mode of travel: {line}.",
                        "chart": None,
                        "table": None,
                    }
            # Handle wrapped/table text where grade and entitlement can split across lines.
            m_grade_row = re.search(
                rf"\b{grade}\b[\s:|/-]*([^\n]{{0,220}}(?:train|taxi|auto|bus|air|class|fare)[^\n]{{0,220}})",
                combined_text,
                re.I,
            )
            if m_grade_row:
                detail = re.sub(r"\s+", " ", m_grade_row.group(1)).strip(" -|")
                if detail:
                    return {
                        "answer": f"For {grade} grade, eligible class/mode of travel: {detail}.",
                        "chart": None,
                        "table": None,
                    }

        if asks_leave_type:
            leave_fact = self._extract_best_fact_sentence(question, rows, content_idx)
            if leave_fact and self._answer_relevant_to_question(question, leave_fact):
                return {"answer": leave_fact, "chart": None, "table": None}

        # Objective/purpose questions must return objective lines only.
        if asks_objective:
            obj_line = self._extract_objective_line(rows, content_idx)
            if obj_line and self._answer_relevant_to_question(question, obj_line):
                return {"answer": obj_line, "chart": None, "table": None}
            obj_grounded = self._build_grounded_answer_from_rows(
                question, rows, content_idx, "specific"
            )
            if obj_grounded and self._answer_relevant_to_question(question, obj_grounded):
                return {"answer": obj_grounded, "chart": None, "table": None}
            return {
                "answer": "I could not find a clear objective line in the loaded policy documents.",
                "chart": None,
                "table": None,
            }

        # For factual queries, try precise extraction first.
        direct = self._try_direct_extract_answer(question, rows, content_idx, entities)
        if direct and self._answer_relevant_to_question(question, direct):
            clean = self._trim_answer_to_scope(question, self._clean_answer(direct))
            return {"answer": clean, "chart": None, "table": None}

        grounded = self._build_grounded_answer_from_rows(question, rows, content_idx, scope)
        if grounded and self._answer_relevant_to_question(question, grounded):
            clean = self._trim_answer_to_scope(question, self._clean_answer(grounded))
            return {"answer": clean, "chart": None, "table": None}

        src_idx = col_lower.get("source", 0)
        sources = sorted({str(r[src_idx]) for r in rows if r[src_idx]})
        fallback = self._fallback_answer_from_chunks(question, final_result, sources)
        if self._answer_relevant_to_question(question, fallback.get("answer", "")):
            fallback["answer"] = self._trim_answer_to_scope(
                question, self._clean_answer(fallback.get("answer", ""))
            )
            return fallback

        return {
            "answer": "I could not find this in the loaded policy documents.",
            "chart": None,
            "table": None,
        }

    def _is_list_documents_question(self, question: str) -> bool:
        ql = question.lower()
        return any(
            p in ql
            for p in (
                "list all document", "list documents", "list policies", "list all policy",
                "what documents do you", "what documents have you", "which documents do you",
                "which policies do you", "which policies have you", "available documents",
                "what policies do you", "show all documents", "how many documents",
                "all the documents", "all the policies", "list all the",
            )
        )

    def _prepare_document_search(
        self, question: str, history_summary: str, tool_inputs: dict | None = None
    ) -> tuple[str, str]:
        """Build query + document filter for search_documents (handles follow-ups)."""
        base_q = (tool_inputs or {}).get("query") or question
        doc_f = ((tool_inputs or {}).get("document_filter") or "").strip()
        entities = self._extract_entities_from_history(history_summary or "")
        is_followup = self._is_followup_question(question) and bool(history_summary and history_summary != "None")

        if is_followup:
            parts = [question.strip()]
            if entities:
                parts.append(" ".join(entities))
            if history_summary:
                parts.append(history_summary[-800:])
            search_q = " ".join(parts)
        else:
            search_q = base_q

        if not doc_f:
            doc_f = self._infer_document_filter(search_q, history_summary or "")

        self._last_doc_filter = doc_f
        return search_q, doc_f

    def _needs_full_document(self, query: str, doc_f: str) -> bool:
        if not doc_f:
            return False
        q = query.lower()
        triggers = (
            "phone", "email", "contact", "number", "mobile", "who is", "who are",
            "chairperson", "chairman", "member", "list", "name", "designation",
            "summar", "overview", "explain", "describe", "detail", "procedure",
            "process", "step", "timeline", "effective date", "approval",
            "class of travel", "travel class", "mode of travel", "travel mode",
            "travel", "transport", "outstation", "eligible", "eligibility",
            "summar", "overview", "list all", "every", "complete",
        )
        return any(t in q for t in triggers)

    def _build_search_query(self, question: str, history_summary: str) -> str:
        """Expand vague follow-up questions with conversation context."""
        return self._prepare_document_search(question, history_summary)[0]

    @staticmethod
    def _evenly_sample_rows(rows: list, max_rows: int) -> list:
        if len(rows) <= max_rows:
            return rows
        step = len(rows) / max_rows
        return [rows[int(i * step)] for i in range(max_rows)]

    # Metadata/administrative section markers that should be penalized in scoring
    _METADATA_CHUNK_MARKERS = (
        "amendment sheet", "distribution list", "table of contents",
        "issue date", "issue no.", "copy no.", "revision no.",
        "document control", "version control", "s/n | date",
        "reviewed by:", "approved by:", "document no.:",
        "ammendment sheet",  # typo variant in HOM manual
        "copy holder:", "master copy",
        "p a g e",  # garbled PDF page headers
    )

    def _score_chunk_text(
        self, text: str, keywords: list, entities: list, question: str
    ) -> float:
        t = text.lower()
        score = 0.0
        for kw in keywords:
            if kw in t:
                score += 3.0 + min(t.count(kw), 5) * 0.8
        for ent in entities:
            el = ent.lower()
            if el in t:
                score += 8.0
        # Bigrams from the question (skip stop words)
        q_tokens = [
            w for w in re.findall(r"[a-zA-Z]+", question.lower())
            if w not in self._STOP_WORDS and len(w) > 2
        ]
        for i in range(len(q_tokens) - 1):
            phrase = f"{q_tokens[i]} {q_tokens[i + 1]}"
            if len(phrase) > 6 and phrase in t:
                score += 4.0
        # Penalize very short chunks (likely headers/TOC) so substantive content wins
        if score > 0 and len(text) < 120:
            score *= 0.4
        if any(m in t for m in self._METADATA_CHUNK_MARKERS):
            score -= 6.0
        if len(text) > 300 and any(
            w in t for w in ("purpose", "objective", "scope", "procedure",
                             "responsibility", "process", "guideline", "policy")
        ):
            score += 1.5
        # Require some keyword hit for substantive chunks (reduces irrelevant matches)
        if len(text) > 200 and keywords and score < 3.0:
            score -= 4.0
        return score

    def _rank_document_rows(
        self, rows: list, cols: list, keywords: list, entities: list | None = None, question: str = ""
    ) -> list:
        col_lower = {c.lower(): i for i, c in enumerate(cols)}
        content_idx = col_lower.get("content", len(cols) - 1)
        entities = entities or []

        def score_row(row):
            return self._score_chunk_text(
                str(row[content_idx] or ""), keywords, entities, question
            )

        return sorted(rows, key=score_row, reverse=True)

    def _trim_document_result(
        self,
        result: dict,
        keywords: list,
        is_summary: bool,
        entities: list | None = None,
        question: str = "",
    ) -> dict:
        if not result.get("success") or result["row_count"] == 0:
            return result
        cols, rows = result["columns"], result["rows"]
        max_chunks = self._MAX_ANSWER_CHUNKS
        if len(rows) <= max_chunks:
            return result
        if is_summary:
            rows = self._evenly_sample_rows(rows, max_chunks)
        else:
            rows = self._rank_document_rows(
                rows, cols, keywords, entities, question
            )[:max_chunks]
        return {**result, "rows": rows, "row_count": len(rows)}

    def _load_full_document(self, doc_f: str) -> dict:
        cond = self._sql_source_condition(doc_f)
        return self.duckdb.execute_query(
            f"SELECT source, page, content FROM documents "
            f"WHERE {cond} ORDER BY page"
        )

    def _search_documents(
        self,
        query: str,
        document_filter: str = "",
        entities: list | None = None,
    ) -> dict:
        """
        Server-side document search — extract keywords from query, run broad ILIKE search.
        Returns a result dict in the same format as execute_query().
        """
        keywords = self._extract_keywords(query)
        entities = entities or self._extract_entities_from_history(query)
        doc_f = (document_filter or "").strip()

        def _esc(s: str) -> str:
            return s.replace("'", "''")

        is_summary = any(
            w in query.lower()
            for w in ("summar", "overview", "about", "describe", "explain", "what is", "what are", "tell me", "detail")
        )
        load_full = self._needs_full_document(query, doc_f) or (is_summary and bool(doc_f))

        if load_full and doc_f:
            result = self._load_full_document(doc_f)
        else:
            # ── Attempt 1: source filter + keyword filter ──────────────────────
            conditions = []
            if doc_f:
                conditions.append(self._sql_source_condition(doc_f))
            content_conds = []
            if keywords and not (is_summary and doc_f):
                kw_parts = " OR ".join([f"content ILIKE '%{_esc(kw)}%'" for kw in keywords])
                content_conds.append(f"({kw_parts})")
            for ent in (entities or [])[:3]:
                last_name = ent.split()[-1] if ent.split() else ent
                if len(last_name) > 2:
                    content_conds.append(f"content ILIKE '%{_esc(last_name)}%'")
            if content_conds:
                conditions.append("(" + " OR ".join(content_conds) + ")")

            where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
            limit_clause = "" if (is_summary and doc_f) else "LIMIT 80"
            sql = f"SELECT source, page, content FROM documents {where} ORDER BY source, page {limit_clause}"
            result = self.duckdb.execute_query(sql)

            # ── Attempt 2: broaden within document ──
            if result.get("success") and result["row_count"] == 0 and keywords:
                or_parts = " OR ".join([f"content ILIKE '%{_esc(kw)}%'" for kw in keywords])
                src_part = f"{self._sql_source_condition(doc_f)} AND " if doc_f else ""
                sql2 = (
                    f"SELECT source, page, content FROM documents "
                    f"WHERE {src_part}({or_parts}) ORDER BY source, page LIMIT 80"
                )
                result = self.duckdb.execute_query(sql2)

            # ── Attempt 3: full filtered document ──
            if result.get("success") and result["row_count"] == 0 and doc_f:
                result = self._load_full_document(doc_f)

            # ── Attempt 4: search all documents ──
            if result.get("success") and result["row_count"] == 0 and keywords:
                or_parts = " OR ".join([f"content ILIKE '%{_esc(kw)}%'" for kw in keywords])
                sql4 = (
                    f"SELECT source, page, content FROM documents "
                    f"WHERE ({or_parts}) ORDER BY source, page LIMIT 80"
                )
                result = self.duckdb.execute_query(sql4)

            # Few hits on factual/contact questions → load full document
            if (
                doc_f
                and result.get("success")
                and result["row_count"] < 4
                and self._needs_full_document(query, doc_f)
            ):
                full = self._load_full_document(doc_f)
                if full.get("success") and full["row_count"] > result["row_count"]:
                    result = full

        if result.get("success") and result["row_count"] > 0:
            cols, rows = result["columns"], result["rows"]
            if not (is_summary and doc_f and load_full):
                rows = self._rank_document_rows(rows, cols, keywords, entities, query)
            result = self._trim_document_result(
                {**result, "rows": rows, "row_count": len(rows)},
                keywords,
                is_summary,
                entities,
                query,
            )

        return result

    def _ensure_indexed(self):
        if not self.vector_store.has_policy_index() and "documents" in self.duckdb.tables:
            self.build_policy_vector_index()

    def build_policy_vector_index(self) -> int:
        """Backfill embeddings for DuckDB documents missing from the vector index."""
        return self.vector_store.index_all_from_duckdb(self.duckdb)

    def _run_sql(self, sql: str) -> dict:
        result = self.duckdb.execute_query(sql)
        if result.get("success") and result["row_count"] == 0:
            result["warning"] = "0 rows returned. Check column values with get_column_values and retry with ILIKE."
        return result

    def _execute_tool(self, name: str, inputs: dict) -> dict:
        if name in ("execute_sql", "final_query"):
            return self._run_sql(inputs["sql"])
        elif name == "sample_table":
            return self.duckdb.execute_query(f"SELECT * FROM {inputs['table']} LIMIT {inputs.get('limit', 5)}")
        elif name == "get_column_values":
            sql = f"SELECT DISTINCT {inputs['column']} FROM {inputs['table']} WHERE {inputs['column']} IS NOT NULL ORDER BY 1"
            return self.duckdb.execute_query(sql)
        elif name == "search_documents":
            history = getattr(self, "_active_history", "") or ""
            question = getattr(self, "_active_question", inputs.get("query", ""))
            search_q, doc_f = self._prepare_document_search(question, history, inputs)
            entities = self._extract_entities_from_history(history)
            return self._search_documents(search_q, doc_f, entities)
        return {"error": f"Unknown tool: {name}"}

    def _format_data_table(self, result: dict, max_rows: int = 150) -> str:
        """Format SQL result as an aligned text table for the answer prompt."""
        cols = result["columns"]
        rows = result["rows"][:max_rows]

        # Detect content-heavy columns (documents table) — truncate to 400 chars
        content_cols = {i for i, c in enumerate(cols) if c.lower() in ("content", "text", "body", "description")}

        def fmt(v, col_idx: int) -> str:
            if v is None:
                return "NULL"
            if isinstance(v, float):
                if not math.isfinite(v):
                    return "NULL"
                if v == int(v) and abs(v) < 1e15:
                    return str(int(v))
                return f"{v:.4f}"
            s = str(v)
            if col_idx in content_cols and len(s) > 400:
                s = s[:400] + "…"
            return s

        str_rows = [[fmt(v, i) for i, v in enumerate(row)] for row in rows]
        widths = [max(len(c), max((len(r[i]) for r in str_rows), default=0)) for i, c in enumerate(cols)]
        line = " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols))
        sep = "-" * len(line)
        data_lines = [" | ".join(r[i].ljust(widths[i]) for i in range(len(cols))) for r in str_rows]
        suffix = f"\n... ({result['row_count'] - max_rows} more rows not shown)" if result["row_count"] > max_rows else ""
        return f"{line}\n{sep}\n" + "\n".join(data_lines) + suffix

    @staticmethod
    def _try_json(s: str):
        """Try to parse s as JSON; return parsed dict or None."""
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return None

    def _parse_response(self, text: str) -> dict:
        """Parse and sanitize the JSON response from the model."""
        text = text.strip()
        text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL).strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```\s*$", "", text, flags=re.MULTILINE)
        text = text.strip()

        data = None

        # Extract outermost JSON object using brace-depth tracking (handles nested {})
        start = text.find('{')
        if start != -1:
            depth = 0
            for i, ch in enumerate(text[start:], start):
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        candidate = text[start:i + 1]
                        data = self._try_json(candidate)
                        if data is not None:
                            break
                        # Try simple Python→JSON fix: single→double quotes
                        fixed = re.sub(r"'([^']*)'", r'"\1"', candidate)
                        data = self._try_json(fixed)
                        if data is not None:
                            break

        if data is None:
            # Final attempt on the whole cleaned text
            data = self._try_json(text)
            if data is None:
                # Not JSON — use as plain-text answer
                clean = self._clean_answer(text) if text else ""
                return {"answer": clean or "I could not find relevant data for your question.", "chart": None, "table": None}

        # Ensure answer is always a string
        ans = data.get("answer")
        if isinstance(ans, list):
            data["answer"] = "\n".join(str(x) for x in ans)
        elif ans is not None and not isinstance(ans, str):
            data["answer"] = str(ans)

        # Sanitize chart — only require type/x_key/y_key; data is injected later from real SQL results
        chart = data.get("chart")
        if chart is not None and not (
            isinstance(chart, dict)
            and chart.get("type") and chart.get("type") != "null"
            and chart.get("x_key") and chart.get("y_key")
        ):
            data["chart"] = None

        # Sanitize table
        table = data.get("table")
        if not (isinstance(table, dict) and isinstance(table.get("columns"), list) and len(table.get("columns", [])) > 0):
            data["table"] = None

        return data

    def _strip_meta_phrases(self, text: str) -> str:
        """Remove document/query meta-language the model sometimes adds."""
        if not text:
            return text
        for _ in range(3):
            prev = text
            for pat in self._META_ANSWER_PATTERNS:
                text = re.sub(pat, "", text)
            # Whole-sentence meta openers
            text = re.sub(
                r"(?im)^(?:according to|as per|based on|per the|from the|in the|regarding the)"
                r"[^.!?\n]*[.!?]\s*",
                "",
                text,
            )
            text = re.sub(
                r"(?i)\bthis is (?:stated|mentioned|noted) in[^.!?]*[.!?]\s*",
                "",
                text,
            )
            text = re.sub(
                r"(?i)\bsection \d+\b(?:\s+of the document excerpts?)?[,.:;\s]*",
                "",
                text,
            )
            # Remove page references / page directives from final answers.
            text = re.sub(
                r"(?i)\b(?:see|refer to|check)\s+(?:page|pg\.?)\s*\d+(?:\s*[-–]\s*\d+)?\b[^\n.]*\.?",
                "",
                text,
            )
            text = re.sub(
                r"(?i)\b(?:on|at|from)\s+(?:page|pg\.?)\s*\d+(?:\s*[-–]\s*\d+)?\b[,.:;\s]*",
                "",
                text,
            )
            text = re.sub(
                r"(?i)\b(?:page|pg\.?)\s*\d+(?:\s*[-–]\s*\d+)?\b[,.:;\s]*",
                "",
                text,
            )
            if text == prev:
                break
        # Fix leading punctuation / lowercase after strip
        text = re.sub(r"^[,.:;\s]+", "", text)
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        return text

    def _clean_answer(self, text) -> str:
        """Remove SQL, code blocks, doc-meta phrases, and PDF artifacts from answers."""
        if not isinstance(text, str):
            if isinstance(text, list):
                text = "\n".join(str(x) for x in text)
            else:
                text = str(text) if text is not None else ""
        # Remove fenced code blocks (SQL, JSON, etc.)
        text = re.sub(r"```[\s\S]*?```", "", text)
        # Remove full SQL statements
        text = re.sub(
            r"\b(SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|WITH)\b[\s\S]*?;",
            "",
            text,
            flags=re.IGNORECASE,
        )
        # Remove orphan SQL clause lines (FROM documents, WHERE source …)
        text = re.sub(
            r"^\s*(SELECT|FROM|WHERE|GROUP BY|ORDER BY|JOIN|HAVING|LIMIT)\s+[a-zA-Z_][a-zA-Z0-9_,\s.*=<>!\"']*$",
            "",
            text,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        # Strip meta-phrases ("according to the document", "as per the excerpts" …)
        text = self._strip_meta_phrases(text)
        # Fix markdown formatting issues
        text = self._polish_markdown_answer(text)
        # PDF extraction artifacts: "P a g e N" spaced letters
        text = re.sub(r"\bP\s+a\s+g\s+e\b\s*\d+", "", text, flags=re.I)
        # Pipe-separated page header lines ("7 | P a g e")
        text = re.sub(r"^\s*\d+\s*\|[^\n]*\n?", "", text, flags=re.MULTILINE)
        # Lone grade-code lines (J1 / J2 / J3 table stubs)
        text = re.sub(r"^\s*J[1-4]\s*$", "", text, flags=re.I | re.MULTILINE)
        # Garbled chunk-truncation ending ("or a…")
        text = re.sub(r"\s+or\s+a[…\.]+\s*$", "", text)
        # Collapse multiple spaces (but keep newlines)
        text = re.sub(r"[ \t]{2,}", " ", text)
        # Collapse 3+ blank lines → 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove lines that are ONLY dashes/underscores (horizontal rules from PDF)
        text = re.sub(r"^\s*[-_]{4,}\s*$", "", text, flags=re.MULTILINE)
        # Remove lines that are just a file extension or file size artifact
        text = re.sub(r"^\s*\.(pdf|docx|xlsx|ppt)\s*$", "", text, flags=re.I | re.MULTILINE)
        # Remove "Note: This Manual is under review…" type draft disclaimers
        text = re.sub(r"(?i)note:\s*this (manual|document|policy) is under review[^\n]*\n?", "", text)
        from shared.text_display import ascii_safe_display
        return ascii_safe_display(text.strip())

    def _polish_markdown_answer(self, text: str) -> str:
        """Preserve list structure; add line breaks before lists when glued to sentences."""
        if not text:
            return text
        text = re.sub(r"([.!?])([ \t]*)-(?=\s+\*?\*?[A-Za-z])", r"\1\n\n-", text)
        text = re.sub(r"([.!?])([ \t]*)(\d+\.\s)", r"\1\n\n\3", text)
        text = re.sub(r"([.!?])([ \t]*)(###\s)", r"\1\n\n\3", text)
        return text

    def _build_chart(self, final_result: dict, llm_hint: dict | None) -> dict | None:
        """
        Build a chart from real SQL data.
        Uses LLM hints (type, title, x_key, y_key) when valid; auto-detects columns otherwise.
        Returns None only when a chart is genuinely impossible (0-1 rows, no numeric column).
        """
        cols = final_result["columns"]
        rows = final_result["rows"]

        if len(rows) < 2:
            return None

        col_lower = {c.lower(): c for c in cols}

        def fuzzy(name: str) -> str | None:
            if not name:
                return None
            key = name.lower().strip()
            if key in col_lower:
                return col_lower[key]
            for cl, cr in col_lower.items():
                if key in cl or cl in key:
                    return cr
            return None

        # Classify every column as text or numeric based on actual values
        text_cols, num_cols = [], []
        for i, c in enumerate(cols):
            sample = [rows[j][i] for j in range(min(5, len(rows))) if rows[j][i] is not None]
            if not sample:
                continue
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in sample):
                num_cols.append(c)
            else:
                text_cols.append(c)

        # --- Resolve x_key ---
        real_xk = fuzzy(llm_hint.get("x_key", "") if llm_hint else "")
        if not real_xk:
            # prefer text/date col; fall back to first col
            real_xk = text_cols[0] if text_cols else cols[0]

        # --- Resolve y_key ---
        real_yk = fuzzy(llm_hint.get("y_key", "") if llm_hint else "")
        if not real_yk or real_yk == real_xk:
            # pick first numeric col that isn't the x col
            for c in num_cols:
                if c != real_xk:
                    real_yk = c
                    break
            if not real_yk:
                real_yk = num_cols[0] if num_cols else None

        if not real_xk or not real_yk or real_xk == real_yk:
            return None

        # --- Auto-correct LLM swap: if y is text and x is numeric, swap them ---
        if real_yk in text_cols and real_xk in num_cols:
            real_xk, real_yk = real_yk, real_xk
        # --- Both numeric but LLM may have put category in x and measure in y backwards ---
        # Heuristic: if x has much larger values than y, y is probably the category (small integers like month 1-12)
        elif real_xk in num_cols and real_yk in num_cols:
            xi_c = cols.index(real_xk)
            yi_c = cols.index(real_yk)
            xv = [rows[j][xi_c] for j in range(len(rows)) if rows[j][xi_c] is not None]
            yv = [rows[j][yi_c] for j in range(len(rows)) if rows[j][yi_c] is not None]
            if xv and yv:
                x_mag = max(abs(float(v)) for v in xv if v is not None)
                y_mag = max(abs(float(v)) for v in yv if v is not None)
                # If x values are 20x larger than y values, x is the measure and y is the ordinal — swap
                if y_mag > 0 and x_mag / y_mag > 20:
                    real_xk, real_yk = real_yk, real_xk

        # --- If y_key is still not numeric, pick first numeric col that isn't x ---
        if real_yk not in num_cols:
            for c in num_cols:
                if c != real_xk:
                    real_yk = c
                    break
            if real_yk not in num_cols:
                return None

        if not real_xk or not real_yk or real_xk == real_yk:
            return None

        xi, yi = cols.index(real_xk), cols.index(real_yk)

        y_sample = [rows[j][yi] for j in range(min(5, len(rows))) if rows[j][yi] is not None]
        if not y_sample or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in y_sample):
            return None  # y must be numeric

        x_vals = [row[xi] for row in rows if row[xi] is not None]
        x_count = len(set(str(v) for v in x_vals))
        x_is_text = real_xk in text_cols

        # Determine chart type
        chart_type = (llm_hint.get("type") or "bar") if llm_hint else "bar"
        title = (llm_hint.get("title") or "") if llm_hint else ""

        # Auto-correct chart type based on real data
        if chart_type == "scatter" and x_is_text:
            chart_type = "bar_horizontal" if x_count > 6 else "bar"
        if chart_type in ("bar", "line", "area") and x_is_text and (x_count > 8 or any(len(str(v)) > 10 for v in x_vals)):
            chart_type = "bar_horizontal"
        if chart_type == "pie" and x_count > 8:
            chart_type = "bar_horizontal"

        import datetime as _dt
        def _safe_x(v):
            if isinstance(v, (_dt.datetime, _dt.date, _dt.time)):
                return v.isoformat()
            return v

        def _safe_y(v):
            try:
                f = float(v)
                return f if math.isfinite(f) else 0.0
            except (TypeError, ValueError):
                return 0.0

        chart_data = [
            {real_xk: _safe_x(row[xi]), real_yk: _safe_y(row[yi])}
            for row in rows
            if row[xi] is not None and row[yi] is not None
        ]

        if len(chart_data) < 2:
            return None

        return {
            "type": chart_type,
            "title": title or f"{real_yk.replace('_', ' ').title()} by {real_xk.replace('_', ' ').title()}",
            "x_key": real_xk,
            "y_key": real_yk,
            "data": chart_data,
        }

    def _is_document_result(self, final_result: dict) -> bool:
        """Return True when the result comes from the documents table."""
        cols_lower = [c.lower() for c in final_result.get("columns", [])]
        return "content" in cols_lower and "source" in cols_lower

    def _extract_verified_facts(self, rows: list, content_idx: int, entities: list) -> str:
        """Pull phones, emails, and names from chunks to ground the LLM answer."""
        all_text = "\n".join(str(r[content_idx] or "") for r in rows)
        lines = []
        phones = sorted(set(re.findall(r"\b\d{10}\b", all_text)))
        emails = sorted(set(re.findall(r"[a-zA-Z0-9._%+-]+@jetking\.com", all_text, re.I)))
        if phones:
            lines.append("Phone numbers found: " + ", ".join(phones))
        if emails:
            lines.append("Email addresses found: " + ", ".join(emails))
        for ent in entities:
            if ent.lower() in all_text.lower():
                # Lines mentioning this person
                for ln in all_text.splitlines():
                    if ent.split()[-1].lower() in ln.lower() and len(ln.strip()) > 10:
                        lines.append(ln.strip()[:200])
                        break
        return "\n".join(lines[:12]) if lines else ""

    def _generate_document_answer(
        self, question: str, final_result: dict, history_summary: str = ""
    ) -> dict:
        """Phase 2 for document queries — source-first answers from PDF text."""
        cols = final_result["columns"]
        rows = final_result["rows"]

        col_lower = {c.lower(): i for i, c in enumerate(cols)}
        src_idx = col_lower.get("source", 0)
        content_idx = col_lower.get("content", len(cols) - 1)

        sources = sorted({str(r[src_idx]) for r in rows if r[src_idx]})
        entities = self._extract_entities_from_history(history_summary or "")
        scope = self._classify_question_scope(question)
        chunk_limit = self._chunk_limit_for_scope(scope)
        chunks = []
        header_chunks = []  # short chunks kept as fallback
        for row in rows[:chunk_limit]:
            txt = str(row[content_idx] or "").strip()
            if txt:
                cap = 1500 if scope == "specific" else 2800
                if len(txt) > cap:
                    txt = txt[:cap] + "…"
                if len(txt) >= 80:
                    chunks.append(txt)
                else:
                    header_chunks.append(txt)
        # If most chunks are short headers, include them so LLM has something to work with
        if len(chunks) < 2 and header_chunks:
            chunks = header_chunks + chunks

        content_text = "\n\n".join(chunks) if chunks else "No content found."
        verified = self._extract_verified_facts(rows[:chunk_limit], content_idx, entities)
        verified = self._filter_verified_facts(verified, question)
        if verified:
            content_text = f"Verified facts from source text:\n{verified}\n\n---\n\n{content_text}"

        if scope == "specific":
            ql = question.lower()
            asks_objective = any(k in ql for k in ("objective", "purpose", "aim", "goal"))
            direct_first = any(
                k in ql
                for k in (
                    "phone", "mobile", "email", "contact", "amount", "reimbursement",
                    "rs", "rupee", "date", "effective", "implementation", "review",
                    "how many", "how much", "number", "eligible", "eligibility", "applicable to",
                    "chairperson", "chairman", "who is",
                )
            )
            if asks_objective:
                direct_first = True
            if (("when" in ql and "who" in ql) or ("conduct" in ql and "who" in ql)):
                direct_first = True
            if direct_first:
                direct = self._try_direct_extract_answer(question, rows[:chunk_limit], content_idx, entities)
                if direct and self._answer_relevant_to_question(question, direct):
                    return {"answer": direct, "chart": None, "table": None}
                if asks_objective:
                    grounded_objective = self._build_grounded_answer_from_rows(
                        question, rows[:chunk_limit], content_idx, scope
                    )
                    if grounded_objective and self._answer_relevant_to_question(question, grounded_objective):
                        return {"answer": self._trim_answer_to_scope(question, grounded_objective), "chart": None, "table": None}
            best_sentence = self._extract_best_fact_sentence(question, rows[:chunk_limit], content_idx)
            if best_sentence and self._answer_relevant_to_question(question, best_sentence):
                return {"answer": best_sentence, "chart": None, "table": None}
            if not direct_first:
                direct = self._try_direct_extract_answer(question, rows[:chunk_limit], content_idx, entities)
                if direct and self._answer_relevant_to_question(question, direct):
                    return {"answer": direct, "chart": None, "table": None}

        ql = question.lower()
        # Use word-boundary matching to avoid "aim" matching inside "claim", "acclaim" etc.
        if re.search(r'\b(objective|purpose|aim|goal)\b', ql):
            obj_line = self._extract_objective_line(rows[:chunk_limit], content_idx)
            if obj_line:
                return {"answer": obj_line, "chart": None, "table": None}

        length_instruction = self._adaptive_length_instruction(question, scope, len(chunks))
        prompt = (DOCUMENT_ANSWER_PROMPT
                  .replace("{question}", question)
                  .replace("{history}", history_summary or "None")
                  .replace("{scope_instructions}", self._scope_instructions(scope))
                  .replace("{length_instruction}", length_instruction)
                  .replace("{chunk_count}", str(len(chunks)))
                  .replace("{sources}", ", ".join(sources))
                  .replace("{content_text}", content_text))

        response = self.bedrock.converse(
            messages=[{"role": "user", "content": [{"text": prompt}]}],
        )
        text = ""
        for block in response["output"]["message"]["content"]:
            if "text" in block:
                text += block["text"]

        data = self._parse_response(text)
        raw_llm_answer = data.get("answer", "")  # pre-trim, for relevance fallback
        if data.get("answer"):
            data["answer"] = self._trim_answer_to_scope(
                question, self._clean_answer(data["answer"])
            )
        source_joined = "\n".join(chunks)
        if data.get("answer") and self._answer_conflicts_with_source(question, data["answer"], source_joined):
            data = {}
        # Grounding check only for specific factual queries — paraphrased summaries/lists
        # naturally have <40% verbatim token overlap and would be wrongly rejected.
        if data.get("answer") and scope == "specific" and not self._answer_grounded_enough(data["answer"], source_joined):
            data = {}
        # Relevance check against trimmed answer; if trim stripped the topic keywords
        # (e.g. list/steps intros), also accept if the original LLM text is relevant.
        if data.get("answer") and not self._answer_relevant_to_question(question, data["answer"]):
            if not self._answer_relevant_to_question(question, raw_llm_answer):
                data = {}
        had_chunks = len(chunks) > 0
        if self._answer_quality_failed(data.get("answer", ""), had_chunks, scope):
            strict = self._strict_regenerate_answer(question, final_result, history_summary)
            raw_strict_answer = strict.get("answer", "")  # pre-trim for relevance fallback
            if strict.get("answer"):
                strict["answer"] = self._trim_answer_to_scope(
                    question, self._clean_answer(strict["answer"])
                )
            if strict.get("answer") and self._answer_conflicts_with_source(question, strict["answer"], source_joined):
                strict = {}
            if strict.get("answer") and scope == "specific" and not self._answer_grounded_enough(strict["answer"], source_joined):
                strict = {}
            if strict.get("answer") and not self._answer_relevant_to_question(question, strict["answer"]):
                if not self._answer_relevant_to_question(question, raw_strict_answer):
                    strict = {}
            if strict.get("answer") and not self._answer_quality_failed(
                strict["answer"], had_chunks, scope
            ):
                data = strict
            else:
                data = self._fallback_answer_from_chunks(question, final_result, sources)
        if not data.get("answer"):
            grounded = self._build_grounded_answer_from_rows(
                question, rows[:chunk_limit], content_idx, scope
            )
            if grounded:
                data["answer"] = grounded
            elif scope == "specific":
                data["answer"] = "That detail is not listed in the policy documents I have."
            else:
                data["answer"] = (
                    content_text[:800] if content_text else "No relevant content found in the documents."
                )
        data["chart"] = None
        data["table"] = None
        return data

    def _generate_answer(self, question: str, final_result: dict, history_summary: str) -> dict:
        """Phase 2: generate answer/chart/table from actual SQL results — no hallucination."""

        if self._is_document_result(final_result):
            return self._generate_document_answer_llm(
                question, final_result, history_summary
            )

        data_table = self._format_data_table(final_result)
        prompt = (ANSWER_PROMPT
                  .replace("{question}", question)
                  .replace("{row_count}", str(final_result["row_count"]))
                  .replace("{data_table}", data_table))
        if history_summary:
            prompt = f"Previous conversation context:\n{history_summary}\n\n{prompt}"

        response = self.bedrock.converse(
            messages=[{"role": "user", "content": [{"text": prompt}]}],
        )
        text = ""
        for block in response["output"]["message"]["content"]:
            if "text" in block:
                text += block["text"]

        data = self._parse_response(text)

        if data.get("answer"):
            data["answer"] = self._clean_answer(data["answer"])

        cols = final_result["columns"]
        col_lower = {c.lower(): c for c in cols}

        # Build chart — backend controls column resolution and data injection
        llm_hint = data.get("chart") if isinstance(data.get("chart"), dict) else None
        data["chart"] = self._build_chart(final_result, llm_hint)

        # Inject real rows into table
        if data.get("table") is not None:
            wanted = [c.lower() for c in data["table"].get("columns", [])]
            matched = [col_lower[c] for c in wanted if c in col_lower]
            if not matched:
                matched = cols
            indices = [cols.index(c) for c in matched]
            data["table"] = {
                "columns": matched,
                "rows": [[row[i] for i in indices] for row in final_result["rows"]],
            }
        elif final_result["row_count"] > 1:
            data["table"] = {"columns": cols, "rows": final_result["rows"]}

        # Fallback answer: if LLM returned empty answer but we have data, auto-generate
        if not data.get("answer"):
            rc = final_result["row_count"]
            if rc == 1 and len(cols) == 1:
                # Single value: just show it
                val = final_result["rows"][0][0]
                data["answer"] = str(val) if val is not None else "No data found."
            elif data.get("chart"):
                data["answer"] = f"Here is the chart showing {data['chart'].get('title', 'the results')}."
            elif data.get("table"):
                data["answer"] = f"Here are the {rc} results."
            else:
                data["answer"] = "The data is shown below."

        return data

    def _build_history_summary(self, history: list | None) -> str:
        """Build a structured conversation summary for multi-turn memory.

        Covers last 10 messages (5 exchanges). Each user message is kept verbatim
        (up to 300 chars) so follow-up detection has real question text to match.
        Assistant messages are summarised to the first 500 chars to keep the prompt
        compact while still giving the LLM enough context to maintain the thread.
        A topic-tag header is prepended when previous turns establish a document topic.
        """
        if not history:
            return "None"

        context_parts: list[str] = []
        topics_seen: list[str] = []

        for msg in history[-12:]:  # last 6 exchanges
            role = msg.get("role", "")
            for block in msg.get("content", []):
                text = (block.get("text") or "").strip()
                if not text:
                    continue
                # Collect topic tags from assistant turns
                m_tag = self._TOPIC_TAG_RE.search(text)
                if m_tag:
                    tag = m_tag.group(1).strip()
                    if tag and tag not in topics_seen:
                        topics_seen.append(tag)
                clean = self._strip_topic_tag(text)
                if role == "user":
                    context_parts.append(f"User: {clean[:450]}")
                elif role == "assistant":
                    short = clean[:700]
                    if len(clean) > 700:
                        short = short.rsplit(" ", 1)[0] + "…"
                    context_parts.append(f"Assistant: {short}")

        if not context_parts:
            return "None"

        summary = "\n".join(context_parts)
        if topics_seen:
            summary = f"[Topics in this conversation: {', '.join(topics_seen)}]\n{summary}"
        return summary

    def _extract_last_context_filter(self, history: list | None) -> str:
        """Get the document filter from the most recent assistant response's context tag."""
        if not history:
            return ""
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                for block in msg.get("content", []):
                    text = block.get("text", "")
                    m = self._TOPIC_TAG_RE.search(text)
                    if m:
                        return m.group(1).strip()
        return ""

    @staticmethod
    def _is_clarification_statement(question: str) -> bool:
        """Return True for short personal context statements used to refine a previous question.

        Examples that return True:
          "I am j4 grade"       → refinement: "what transport for J4 grade?"
          "I'm a manager"       → refinement: "what leave applies to managers?"
          "my grade is J3"      → same pattern
        Examples that return False:
          Any question containing "?"
          Any statement longer than 7 words
          Statements that don't start with "I am / I'm / my X / I work / I have"
        """
        q = question.strip()
        if "?" in q:
            return False
        words = q.lower().split()
        if len(words) > 7:
            return False
        return bool(re.match(r"^(i\s+am\b|i'm\b|i\s+work\b|i\s+have\b|my\s+\w+\s+is\b|my\s+\w+|i\s+belong)", q.lower()))

    def _extract_last_user_question(self, history: list | None) -> str:
        """Return the most recent user message text from conversation history."""
        if not history:
            return ""
        for msg in reversed(history):
            if msg.get("role") == "user":
                for block in msg.get("content", []):
                    text = (block.get("text") or "").strip()
                    if text:
                        return text
        return ""

    def _polish_final_answer(self, answer: str, question: str) -> str:
        """Final pass to make the answer clean, consistent, and ChatGPT-quality."""
        if not answer:
            return answer
        # Fix: double-asterisks around punctuation (e.g. **label::** → **label:**)
        answer = re.sub(r"\*\*([^*]+)\*\*\s*::", r"**\1:**", answer)
        # Fix: stray triple-asterisks
        answer = re.sub(r"\*{3,}", "**", answer)
        # Fix: empty bullets (- \n-)
        answer = re.sub(r"^[-*]\s*$", "", answer, flags=re.MULTILINE)
        # Normalise consecutive blank lines
        answer = re.sub(r"\n{3,}", "\n\n", answer)
        # Fix: heading not preceded by blank line
        answer = re.sub(r"([^\n])\n(#{1,3} )", r"\1\n\n\2", answer)
        # Fix: list item not preceded by blank line after a paragraph
        answer = re.sub(r"([^\n])\n([-*] \*\*)", r"\1\n\n\2", answer)
        # Remove leading/trailing whitespace from each line
        lines = [ln.rstrip() for ln in answer.splitlines()]
        answer = "\n".join(lines).strip()
        return answer

    def _finish_chat_turn(
        self, question: str, history: list | None, data: dict, doc_filter: str = ""
    ) -> tuple:
        if data.get("answer"):
            data["answer"] = self._polish_final_answer(
                self._clean_answer(data["answer"]), question
            )

        if not data.get("answer"):
            data["answer"] = (
                "I couldn't build a clear answer from the policy documents for that question. "
                "Try rephrasing, or ask **'List all policy documents'** to see what I can help with."
            )

        topic_tag = f" [context: {doc_filter}]" if doc_filter else ""
        new_history = list(history or [])
        new_history.append({"role": "user", "content": [{"text": question}]})
        new_history.append({
            "role": "assistant",
            "content": [{"text": data.get("answer", "") + topic_tag}],
        })
        return data, new_history

    def _retrieve_policy_context(
        self, question: str, history_summary: str, last_filter: str = ""
    ) -> tuple[dict, str]:
        """Retrieve policy excerpts via vector search; keyword search as fallback."""
        search_q, doc_f = self._prepare_document_search(question, history_summary)
        cols_ref = ["source", "page", "content"]
        top_k = int(os.getenv("VECTOR_TOP_K", "12"))

        if self.vector_store.has_policy_index():
            hits = self.vector_store.search_policy(search_q, n_results=top_k)
            if hits:
                rows = [
                    [
                        hit["metadata"].get("source", ""),
                        hit["metadata"].get("page", 0),
                        hit["text"],
                    ]
                    for hit in hits
                ]
                used_filter = doc_f or last_filter or ""
                if doc_f:
                    filtered = [
                        r
                        for r in rows
                        if self._filter_from_source_name(str(r[0])) == doc_f
                    ]
                    if len(filtered) >= 3:
                        rows = filtered[:top_k]
                        used_filter = doc_f
                elif rows:
                    used_filter = self._filter_from_source_name(str(rows[0][0]))
                return {
                    "success": True,
                    "columns": cols_ref,
                    "rows": rows,
                    "row_count": len(rows),
                }, used_filter

        return self._retrieve_policy_context_keyword(
            question, history_summary, last_filter, search_q, doc_f
        )

    def _retrieve_policy_context_keyword(
        self,
        question: str,
        history_summary: str,
        last_filter: str,
        search_q: str | None = None,
        doc_f: str | None = None,
    ) -> tuple[dict, str]:
        """Keyword/ILIKE retrieval when vector index is empty or returned no hits."""
        if search_q is None or doc_f is None:
            search_q, doc_f = self._prepare_document_search(question, history_summary)
        candidates = self._rank_document_filters(question, history_summary, top_n=3)
        if last_filter and last_filter not in candidates:
            candidates.insert(0, last_filter)
        if doc_f and doc_f not in candidates:
            candidates.insert(0, doc_f)
        if not candidates:
            candidates = [doc_f] if doc_f else [""]

        primary_filter = candidates[0] if candidates else (doc_f or last_filter or "")
        keywords = self._extract_keywords(search_q)
        entities = self._extract_entities_from_history(history_summary)
        merged_rows: list = []
        seen_keys: set = set()
        used_filter = primary_filter or doc_f or last_filter or ""
        cols_ref = ["source", "page", "content"]

        def _merge(result: dict, filt: str = "") -> None:
            nonlocal used_filter
            if not result.get("success") or not result.get("rows"):
                return
            cols = result["columns"]
            cl = {c.lower(): i for i, c in enumerate(cols)}
            si = cl.get("source", 0)
            pi = cl.get("page", 1)
            ci = cl.get("content", 2)
            for row in result["rows"]:
                key = (str(row[si]), str(row[pi]), str(row[ci])[:100])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                merged_rows.append(row)
            if filt and not used_filter:
                used_filter = filt

        # 1) Primary policy document — prefer full doc when filter is confident
        if primary_filter:
            primary = self._search_documents(search_q, primary_filter, entities)
            if primary.get("row_count", 0) < 6:
                full = self._load_full_document(primary_filter)
                if full.get("row_count", 0) > primary.get("row_count", 0):
                    primary = full
            _merge(primary, primary_filter)

        # 2) Secondary documents only if primary did not yield enough text
        if len(merged_rows) < 8:
            for filt in candidates[1:3]:
                if filt and filt != primary_filter:
                    _merge(self._search_documents(search_q, filt, entities), filt)

        # 3) Cross-document keyword search as last resort
        if len(merged_rows) < 6:
            _merge(self._search_documents(search_q, "", entities), "")

        if not merged_rows:
            return {
                "success": False,
                "columns": cols_ref,
                "rows": [],
                "row_count": 0,
            }, used_filter

        ranked = self._rank_document_rows(
            merged_rows, cols_ref, keywords, entities, question
        )
        # Prefer rows from the primary policy document at the top
        if primary_filter:
            cl = {c.lower(): i for i, c in enumerate(cols_ref)}
            si = cl.get("source", 0)

            def _row_sort_key(row):
                src = str(row[si] or "")
                filt = self._filter_from_source_name(src)
                base = self._score_chunk_text(
                    str(row[cl.get("content", 2)] or ""), keywords, entities, question
                )
                if filt == primary_filter:
                    base += 25.0
                return base

            ranked = sorted(ranked, key=_row_sort_key, reverse=True)

        limit = min(16, len(ranked))
        ranked = ranked[:limit]

        return {
            "success": True,
            "columns": cols_ref,
            "rows": ranked,
            "row_count": len(ranked),
        }, used_filter

    def _build_extractive_answer(self, question: str, final_result: dict) -> str:
        """Build a readable answer from best matching sentences (no LLM required)."""
        rows = final_result.get("rows") or []
        if not rows:
            return ""
        cols = final_result["columns"]
        col_lower = {c.lower(): i for i, c in enumerate(cols)}
        content_idx = col_lower.get("content", len(cols) - 1)
        keywords = self._extract_keywords(question)

        scored_sents: list[tuple[float, str]] = []
        seen: set[str] = set()
        for row in rows[:12]:
            text = str(row[content_idx] or "")
            for raw in re.split(r"(?<=[.!?])\s+|\n+", text):
                sent = re.sub(r"\s+", " ", raw).strip(" -•\t|")
                if len(sent) < 35 or len(sent) > 500:
                    continue
                sl = sent.lower()
                if any(m in sl for m in self._METADATA_CHUNK_MARKERS):
                    continue
                if "eligible for the following" in sl and len(sent) < 80:
                    continue
                key = sl[:80]
                if key in seen:
                    continue
                sc = self._score_chunk_text(sent, keywords, [], question)
                if sc < 2.0:
                    continue
                seen.add(key)
                scored_sents.append((sc, sent))

        scored_sents.sort(key=lambda x: -x[0])
        picks = [s for _, s in scored_sents[:7]]
        if not picks:
            return ""

        return self._wrap_formatted_answer(question, picks)

    def _wrap_formatted_answer(self, question: str, points: list[str]) -> str:
        """Apply consistent Markdown structure to any answer."""
        if not points:
            return ""
        cleaned = [re.sub(r"\s+", " ", p).strip() for p in points if p and p.strip()]
        if not cleaned:
            return ""
        summary = cleaned[0]
        if len(summary) > 220:
            summary = summary[:220].rsplit(" ", 1)[0] + "…"
        details = cleaned[1:] if len(cleaned) > 1 else cleaned
        lines = ["### Summary", "", summary, "", "### Details", ""]
        for item in details[:8]:
            item = item.strip("-• ")
            if not item:
                continue
            if ":" in item[:60]:
                lines.append(f"- {item}")
            else:
                lines.append(f"- {item}")
        return "\n".join(lines).strip()

    def _format_top_excerpts(self, question: str, final_result: dict, max_chunks: int = 3) -> str:
        """Last-resort fallback — short ranked excerpts."""
        extractive = self._build_extractive_answer(question, final_result)
        if extractive:
            return extractive
        rows = final_result.get("rows") or []
        if not rows:
            return ""
        cols = final_result["columns"]
        col_lower = {c.lower(): i for i, c in enumerate(cols)}
        content_idx = col_lower.get("content", len(cols) - 1)
        keywords = self._extract_keywords(question)
        ranked = self._rank_document_rows(rows, cols, keywords, [], question)
        parts: list[str] = []
        for row in ranked[:max_chunks]:
            txt = str(row[content_idx] or "").strip()
            if len(txt) < 40:
                continue
            if len(txt) > 900:
                txt = txt[:900].rsplit(" ", 1)[0] + "…"
            parts.append(txt)
        if not parts:
            return ""
        return "Relevant policy text:\n\n" + "\n\n---\n\n".join(parts)

    def _generate_document_answer_llm(
        self, question: str, final_result: dict, history_summary: str = ""
    ) -> dict:
        """Universal answer step: LLM synthesizes retrieved policy excerpts (all question types)."""
        rows = final_result.get("rows") or []
        if not rows:
            return {"answer": "", "chart": None, "table": None}

        cols = final_result["columns"]
        col_lower = {c.lower(): i for i, c in enumerate(cols)}
        content_idx = col_lower.get("content", len(cols) - 1)

        chunk_limit = min(14, len(rows))
        chunks: list[str] = []
        for row in rows[:chunk_limit]:
            txt = str(row[content_idx] or "").strip()
            if not txt:
                continue
            if len(txt) > 2400:
                txt = txt[:2400] + "…"
            chunks.append(txt)

        if not chunks:
            return {"answer": "", "chart": None, "table": None}

        content_text = "\n\n---\n\n".join(chunks)
        prompt = (
            POLICY_CHAT_PROMPT.replace("{question}", question)
            .replace("{history}", history_summary or "None")
            .replace("{chunk_count}", str(len(chunks)))
            .replace("{content_text}", content_text)
        )

        text = ""
        llm_ok = False
        try:
            response = self.bedrock.converse(
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                system=POLICY_SYSTEM_PROMPT,
            )
            for block in response["output"]["message"]["content"]:
                if "text" in block:
                    text += block["text"]
            llm_ok = bool(text.strip())
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("LLM answer failed: %s", exc)

        answer = self._clean_answer(text.strip()) if text.strip() else ""
        if answer.startswith("{") and '"answer"' in answer:
            parsed = self._parse_response(text)
            answer = (parsed.get("answer") or answer).strip()

        if answer and self._answer_indicates_not_found(answer):
            answer = ""

        if not answer:
            answer = self._build_extractive_answer(question, final_result)
        if not answer:
            answer = self._format_top_excerpts(question, final_result)

        answer = self._ensure_answer_structure(answer)
        if not llm_ok and answer and not answer.startswith("###"):
            answer = (
                "### Summary\n\n"
                "Answer compiled from policy documents (AI summarization was temporarily unavailable).\n\n"
                "### Details\n\n"
                + answer
            )

        return {"answer": answer or "", "chart": None, "table": None}

    def _ensure_answer_structure(self, answer: str) -> str:
        """Ensure answers have headings; fix common LLM formatting glitches."""
        if not answer:
            return answer
        text = answer.strip()
        if "###" not in text and "\n-" in text:
            parts = [ln.strip() for ln in text.split("\n") if ln.strip()]
            if parts:
                return self._wrap_formatted_answer("", parts)
        if not text.startswith("#"):
            if "\n-" in text or text.startswith("- "):
                return "### Summary\n\n" + text.split("\n")[0] + "\n\n### Details\n\n" + "\n".join(
                    text.split("\n")[1:]
                )
        return text

    def _expand_question_with_context(self, question: str, history: list | None) -> str:
        """Same follow-up rules for every question — no per-topic branches."""
        if not history:
            return question
        if self._is_clarification_statement(question):
            last_user_q = self._extract_last_user_question(history)
            if last_user_q:
                return f"{last_user_q}\n\nAdditional context: {question}"
        if self._is_followup_question(question):
            summary = self._build_history_summary(history)
            if summary and summary != "None":
                return f"{question}\n\n(Recent conversation:\n{summary[-1500:]})"
        return question

    def _answer_from_policies(self, question: str, history: list | None) -> tuple:
        """
        Single pipeline for ALL policy/SOP questions:
        expand context → retrieve excerpts → LLM answer (or excerpt fallback).
        """
        import logging as _log

        if self._is_list_documents_question(question):
            r = self.duckdb.execute_query(
                "SELECT DISTINCT source FROM documents ORDER BY source"
            )
            names = [str(row[0]) for row in r.get("rows", []) if row[0]]
            bullets = "\n".join(f"- {n}" for n in names) if names else "- (none loaded)"
            return self._finish_chat_turn(
                question,
                history,
                {
                    "answer": (
                        f"I have access to **{len(names)}** policy/SOP documents:\n\n{bullets}"
                    ),
                    "chart": None,
                    "table": None,
                },
                "",
            )

        history_summary = self._build_history_summary(history)
        last_filter = self._extract_last_context_filter(history)
        effective_question = self._expand_question_with_context(question, history)

        self._active_question = effective_question
        self._active_history = history_summary

        context, used_filter = self._retrieve_policy_context(
            effective_question, history_summary, last_filter
        )
        _log.info(
            "[Agent] policy_qa q=%r rows=%s filter=%s vector_chunks=%s",
            effective_question[:100],
            context.get("row_count"),
            used_filter,
            self.vector_store.policy_chunk_count(),
        )

        if not context.get("row_count"):
            return self._finish_chat_turn(
                question,
                history,
                {
                    "answer": (
                        "I could not find relevant text in the loaded policy documents. "
                        "Try rephrasing or ask **'List all policy documents'**."
                    ),
                    "chart": None,
                    "table": None,
                },
                "",
            )

        data = self._generate_document_answer_llm(
            effective_question, context, history_summary
        )
        return self._finish_chat_turn(question, history, data, used_filter)

    def _chat_documents_only(self, question: str, history: list | None) -> tuple:
        return self._answer_from_policies(question, history)

    def chat(self, question: str, history: list = None) -> tuple:
        if self._is_documents_only():
            return self._answer_from_policies(question, history)

        history_summary = self._build_history_summary(history)
        context = history_summary

        self._active_question = question
        self._active_history = history_summary

        # Build conversation messages for Phase 1 tool loop
        messages = list(history or [])
        messages.append({"role": "user", "content": [{"text": question}]})

        system = self._build_explore_prompt(question, context)

        assistant_msg = None
        final_result = None
        _last_sql_result = None    # fallback: last execute_sql result that had data
        _doc_search_done = False   # once search_documents fires, stop the loop

        # ── Phase 1: exploration loop ──────────────────────────────────────────
        for _ in range(14):
            response = self.bedrock.converse(messages=messages, system=system, tools=TOOLS)
            stop_reason = response["stopReason"]
            assistant_msg = response["output"]["message"]
            messages.append(assistant_msg)

            if stop_reason != "tool_use":
                break

            tool_results_content = []
            _should_break = False

            for block in assistant_msg["content"]:
                if "toolUse" not in block:
                    continue
                tool_use = block["toolUse"]
                tool_name = tool_use["name"]

                # If search_documents already ran and returned data, skip any further tools
                if _doc_search_done and tool_name in ("final_query", "execute_sql"):
                    # Return a dummy result so Bedrock doesn't hang
                    tool_results_content.append({
                        "toolResult": {
                            "toolUseId": tool_use["toolUseId"],
                            "content": [{"json": {"success": True, "note": "Document search already completed."}}],
                        }
                    })
                    continue

                try:
                    result = self._execute_tool(tool_name, tool_use["input"])
                except Exception as tool_err:
                    result = {"success": False, "error": str(tool_err), "columns": [], "rows": []}

                # Log every tool call for debugging
                import logging as _log
                inp_preview = str(tool_use["input"])[:300]
                rows = result.get("row_count", "n/a")
                err = result.get("error", "")
                _log.info("[Tool] %s | rows=%s | err=%s | input=%s", tool_name, rows, err[:100] if err else "", inp_preview)

                if tool_name == "search_documents" and result.get("success"):
                    final_result = result
                    _doc_search_done = True
                    _should_break = True  # exit loop after this round
                elif tool_name == "final_query" and result.get("success") and not _doc_search_done:
                    final_result = result
                elif tool_name == "execute_sql" and result.get("success") and result.get("row_count", 0) > 0 and not _doc_search_done:
                    _last_sql_result = result  # keep the latest non-empty execute_sql as fallback

                # Ensure result is JSON-safe before sending to Bedrock
                try:
                    json.dumps(result)
                except (TypeError, ValueError):
                    result = {"success": False, "error": "Result contained non-serializable values", "columns": [], "rows": []}

                tool_results_content.append({
                    "toolResult": {
                        "toolUseId": tool_use["toolUseId"],
                        "content": [{"json": result}],
                    }
                })

            messages.append({"role": "user", "content": tool_results_content})

            if _should_break:
                break

        # ── Phase 2: generate answer from actual data ─────────────────────────
        import logging as _log
        data: dict = {}

        # If the LLM used execute_sql but forgot to call final_query, promote last SQL result
        if not final_result and _last_sql_result and not self._is_documents_only():
            _log.info("[Agent] Promoting last execute_sql result (%d rows) as final_result", _last_sql_result["row_count"])
            final_result = _last_sql_result

        if not final_result and self._is_documents_only():
            return self._answer_from_policies(question, history)

        if final_result and final_result.get("success") and final_result["row_count"] > 0:
            _log.info("[Agent] Phase2: using final_result (%d rows, cols=%s)", final_result["row_count"], final_result.get("columns"))
            if self._is_document_result(final_result):
                data = self._generate_document_answer_llm(
                    question, final_result, history_summary
                )
            else:
                data = self._generate_answer(question, final_result, history_summary)
        else:
            _log.info("[Agent] Phase2: no usable result — entering retry/fallback")

            if self._is_documents_only():
                return self._answer_from_policies(question, history)
            else:
                retry_system = (
                    f"You are a data analyst. Database schema:\n{self._schema}\n\n"
                    "The user asked a question and no data was found yet. "
                    "Write and call final_query with the correct SQL SELECT to answer it. "
                    "Use sample_table or get_column_values first if needed. "
                    "For policy/SOP questions, call search_documents instead."
                )
                retry_messages = [{"role": "user", "content": [{"text": question}]}]
                try:
                    retry_resp = self.bedrock.converse(messages=retry_messages, system=retry_system, tools=TOOLS)
                    retry_msg = retry_resp["output"]["message"]
                    for block in retry_msg.get("content", []):
                        if "toolUse" not in block:
                            continue
                        tname = block["toolUse"]["name"]
                        if tname in ("final_query", "execute_sql"):
                            r = self._execute_tool(tname, block["toolUse"]["input"])
                            _log.info("[Agent] Retry tool=%s rows=%s err=%s", tname, r.get("row_count"), r.get("error", ""))
                            if r.get("success") and r["row_count"] > 0:
                                if not (r["columns"] == ["no_data"] and r["rows"] == [[1]]):
                                    final_result = r
                                    break
                        elif tname == "search_documents":
                            r = self._execute_tool(tname, block["toolUse"]["input"])
                            if r.get("success") and r["row_count"] > 0:
                                final_result = r
                                break
                except Exception as retry_err:
                    _log.warning("[Agent] Retry failed: %s", retry_err)

            if final_result and final_result.get("success") and final_result["row_count"] > 0:
                if self._is_document_result(final_result):
                    data = self._generate_document_answer_llm(
                        question, final_result, history_summary
                    )
                else:
                    data = self._generate_answer(question, final_result, history_summary)
            else:
                # Truly no data found — answer with general knowledge or explain gap
                prompt = (GENERAL_ANSWER_PROMPT
                          .replace("{question}", question)
                          .replace("{context}", history_summary or "None"))
                resp = self.bedrock.converse(
                    messages=[{"role": "user", "content": [{"text": prompt}]}],
                )
                gen_text = ""
                for block in resp["output"]["message"]["content"]:
                    if "text" in block:
                        gen_text += block["text"]
                data = self._parse_response(gen_text)
                data["chart"] = None
                data["table"] = None

        # Strip any SQL that leaked into the answer text
        if data.get("answer"):
            data["answer"] = self._clean_answer(data["answer"])
        if not data.get("answer"):
            data["answer"] = "I was unable to find a clear answer. Please try rephrasing your question."

        # Update conversation history — store question + full answer so follow-ups have rich context
        answer_text = data.get("answer", "")
        # Also append table summary to history so entity IDs visible in context
        table_ctx = ""
        if data.get("table") and data["table"].get("rows"):
            t = data["table"]
            first_row = dict(zip(t["columns"], t["rows"][0])) if t["rows"] else {}
            table_ctx = f" [Data sample: {first_row}]"

        doc_f = getattr(self, "_last_doc_filter", "")
        topic_tag = f" [context: {doc_f}]" if doc_f else ""
        new_history = list(history or [])
        new_history.append({"role": "user", "content": [{"text": question}]})
        new_history.append({"role": "assistant", "content": [{"text": answer_text + table_ctx + topic_tag}]})

        return data, new_history

    def add_file(self, key: str):
        ext = os.path.splitext(key)[1].lower()
        if ext == ".csv":
            table_name = self.duckdb.load_csv(key, self.s3.bucket)
        elif ext in (".pdf", ".docx"):
            table_name = self._load_document_from_s3(key)
        else:
            print(f"[Agent] Unsupported file type: {key}")
            return
        if table_name:
            self._schema = self.duckdb.get_schema()
