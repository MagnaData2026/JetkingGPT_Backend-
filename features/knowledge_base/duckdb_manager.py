import datetime
import decimal
import math
import os
import threading
import duckdb

import shared.config  # noqa: F401 — load backend/.env


class DuckDBManager:
    def __init__(self):
        self.conn = duckdb.connect(":memory:")
        self.tables: dict[str, str] = {}  # table_name -> s3_key
        self._lock = threading.Lock()      # DuckDB in-memory conn is NOT thread-safe
        self._setup_s3()

    def _setup_s3(self):
        with self._lock:
            self.conn.execute("INSTALL httpfs; LOAD httpfs;")
            def _strip(v: str) -> str:
                return (v or "").strip().strip('"').strip("'")

            region = _strip(os.getenv("AWS_S3_REGION", "ap-south-1"))
            ak = _strip(os.getenv("AWS_ACCESS_KEY_ID", ""))
            sk = _strip(os.getenv("AWS_SECRET_ACCESS_KEY", ""))
            self.conn.execute(f"SET s3_region='{region}';")
            self.conn.execute(f"SET s3_access_key_id='{ak}';")
            self.conn.execute(f"SET s3_secret_access_key='{sk}';")

    def load_document(self, key: str, pages: list) -> str:
        """
        Load extracted document text into the 'documents' table.
        Each row is one page/chunk: (source, page, content).
        """
        if not pages:
            return None
        filename = os.path.basename(key)
        with self._lock:
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    source  VARCHAR,
                    page    INTEGER,
                    content VARCHAR
                )
            """)
            self.conn.execute("DELETE FROM documents WHERE source = ?", [filename])
            self.conn.executemany(
                "INSERT INTO documents (source, page, content) VALUES (?, ?, ?)",
                [(filename, pg, txt) for pg, txt in pages]
            )
            count = self.conn.execute(
                "SELECT COUNT(*) FROM documents WHERE source = ?", [filename]
            ).fetchone()[0]
        self.tables["documents"] = "documents"
        print(f"[DuckDB] Loaded '{filename}' ({count} sections) into 'documents' table")
        return "documents"

    def load_csv(self, key: str, bucket: str) -> str:
        base = os.path.splitext(os.path.basename(key))[0]
        table_name = "".join(c if c.isalnum() else "_" for c in base).lower()
        s3_path = f"s3://{bucket}/{key}"
        try:
            with self._lock:
                self.conn.execute(
                    f"CREATE OR REPLACE TABLE {table_name} AS "
                    f"SELECT * FROM read_csv_auto('{s3_path}', ignore_errors=true, sample_size=10000);"
                )
                self.tables[table_name] = key
                count = self.conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            print(f"[DuckDB] Loaded {table_name} ({count} rows) from {key}")
            return table_name
        except Exception as e:
            print(f"[DuckDB] Failed to load {key}: {e}")
            return None

    def get_schema(self) -> str:
        """Build a rich schema description with column types, sample values, and table relationships."""
        with self._lock:
            # Collect all column names per table for relationship detection
            table_columns: dict[str, list[str]] = {}
            for tbl in self.tables:
                try:
                    cols = self.conn.execute(f"DESCRIBE {tbl}").fetchall()
                    table_columns[tbl] = [r[0] for r in cols]
                except Exception:
                    table_columns[tbl] = []

            # Auto-detect likely foreign-key relationships (shared column names across tables)
            relationships = []
            tbl_list = list(table_columns.keys())
            for i, t1 in enumerate(tbl_list):
                for t2 in tbl_list[i+1:]:
                    shared = set(table_columns[t1]) & set(table_columns[t2])
                    for col in shared:
                        if any(k in col.upper() for k in ("_ID", "ID_", "KEY")):
                            relationships.append(f"  {t1}.{col} = {t2}.{col}")

            parts = []
            for tbl in self.tables:
                try:
                    cols = self.conn.execute(f"DESCRIBE {tbl}").fetchall()
                    count = self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]

                    # ── Special handling for the documents table ──────────────────
                    # Never show document content in the schema — it bloats the prompt
                    # and causes the LLM to hallucinate answers from schema samples.
                    if tbl == "documents":
                        try:
                            sources = self.conn.execute(
                                "SELECT DISTINCT source FROM documents WHERE source IS NOT NULL ORDER BY 1"
                            ).fetchall()
                            src_list = ", ".join(f"'{r[0]}'" for r in sources)
                        except Exception:
                            src_list = "(unavailable)"
                        parts.append(
                            f"TABLE documents ({count} sections)\n"
                            f"  - source (VARCHAR) [files: {src_list}]\n"
                            f"  - page (INTEGER)\n"
                            f"  - content (VARCHAR)\n"
                            f"  *** NEVER query with SQL. ALWAYS use the search_documents tool. ***"
                        )
                        continue

                    col_lines = []
                    for r in cols:
                        col_name, col_type = r[0], r[1]
                        type_upper = col_type.upper()
                        if any(t in type_upper for t in ("VARCHAR", "TEXT", "CHAR")):
                            try:
                                distinct_count = self.conn.execute(
                                    f"SELECT COUNT(DISTINCT {col_name}) FROM {tbl}"
                                ).fetchone()[0]
                                if distinct_count <= 25:
                                    vals = self.conn.execute(
                                        f"SELECT DISTINCT {col_name} FROM {tbl} "
                                        f"WHERE {col_name} IS NOT NULL ORDER BY 1 LIMIT 25"
                                    ).fetchall()
                                    sample = ", ".join(f"'{v[0]}'" for v in vals)
                                    col_lines.append(f"  - {col_name} ({col_type}) [values: {sample}]")
                                else:
                                    col_lines.append(f"  - {col_name} ({col_type})")
                            except Exception:
                                col_lines.append(f"  - {col_name} ({col_type})")
                        else:
                            try:
                                stats = self.conn.execute(
                                    f"SELECT MIN({col_name}), MAX({col_name}) FROM {tbl}"
                                ).fetchone()
                                mn, mx = self._serialize(stats[0]), self._serialize(stats[1])
                                col_lines.append(f"  - {col_name} ({col_type}) [range: {mn} to {mx}]")
                            except Exception:
                                col_lines.append(f"  - {col_name} ({col_type})")

                    # Sample 2 rows to show the agent what data looks like
                    try:
                        sample_rows = self.conn.execute(f"SELECT * FROM {tbl} LIMIT 2").fetchall()
                        col_names = [r[0] for r in cols]
                        sample_lines = []
                        for row in sample_rows:
                            row_str = ", ".join(f"{col_names[i]}={self._serialize(v)}" for i, v in enumerate(row))
                            sample_lines.append(f"    {{{row_str}}}")
                        sample_block = "\n  Sample rows:\n" + "\n".join(sample_lines)
                    except Exception:
                        sample_block = ""

                    parts.append(
                        f"TABLE {tbl} ({count} rows)\n" + "\n".join(col_lines) + sample_block
                    )
                except Exception as e:
                    parts.append(f"TABLE {tbl} — schema error: {e}")

        schema = "\n\n".join(parts) if parts else "No tables loaded."
        if relationships:
            schema += "\n\nTABLE RELATIONSHIPS (use these for JOINs):\n" + "\n".join(relationships)
        return schema

    @staticmethod
    def _serialize(val):
        if val is None:
            return None
        if isinstance(val, (datetime.datetime, datetime.date, datetime.time)):
            return val.isoformat()
        if isinstance(val, decimal.Decimal):
            v = float(val)
            if not math.isfinite(v):
                return None
            if v == int(v) and abs(v) < 1e15:
                return int(v)
            return v
        if isinstance(val, bytes):
            try:
                return val.decode("utf-8")
            except UnicodeDecodeError:
                return val.decode("cp1252", errors="ignore")
        # DuckDB reads integer CSV columns as DOUBLE — convert back to int
        # Guard against NaN / Inf which crash int()
        if isinstance(val, float):
            if not math.isfinite(val):
                return None
            if val == int(val) and abs(val) < 1e15:
                return int(val)
        return val

    def execute_query(self, sql: str) -> dict:
        try:
            with self._lock:
                rel = self.conn.execute(sql)
                columns = [d[0] for d in rel.description]
                rows = [[self._serialize(v) for v in row] for row in rel.fetchall()]
            return {
                "success": True,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
            }
        except Exception as e:
            return {"success": False, "error": str(e), "columns": [], "rows": []}

    def sample_rows(self, table_name: str, n: int = 200) -> dict:
        return self.execute_query(f"SELECT * FROM {table_name} LIMIT {n}")

