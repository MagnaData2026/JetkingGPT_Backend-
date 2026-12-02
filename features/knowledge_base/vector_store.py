import json
import math
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shared.bedrock_client import BedrockClient

POLICY_CACHE_FILE = "./policy_embeddings_cache.json"
_MIN_CHUNK_CHARS = 30
_MAX_EMBED_CHARS = 8000


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """In-memory policy RAG index (embeddings + cosine search). No Chroma dependency."""

    def __init__(self, bedrock: "BedrockClient"):
        self.bedrock = bedrock
        self._policy_chunks: list[dict] = []
        self._load_policy_cache()
        print(f"[VectorStore] Ready — {self.policy_chunk_count()} policy chunks indexed")

    def _load_policy_cache(self):
        if not os.path.exists(POLICY_CACHE_FILE):
            return
        try:
            with open(POLICY_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            chunks = data.get("chunks") or []
            if chunks:
                self._policy_chunks = chunks
                print(f"[VectorStore] Loaded {len(chunks)} policy chunks from cache")
        except Exception as e:
            print(f"[VectorStore] Policy cache load failed (will re-index): {e}")

    def _save_policy_cache(self):
        try:
            with open(POLICY_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump({"chunks": self._policy_chunks}, f)
            print(f"[VectorStore] Saved {len(self._policy_chunks)} policy chunks to cache")
        except Exception as e:
            print(f"[VectorStore] Policy cache save failed: {e}")

    def policy_chunk_count(self) -> int:
        return len(self._policy_chunks)

    def has_policy_index(self) -> bool:
        return self.policy_chunk_count() > 0

    def is_indexed(self) -> bool:
        return self.has_policy_index()

    def is_source_indexed(self, source: str) -> bool:
        filename = os.path.basename(source)
        return any(c["source"] == filename for c in self._policy_chunks)

    def remove_source(self, source: str, *, persist: bool = True) -> None:
        filename = os.path.basename(source)
        before = len(self._policy_chunks)
        self._policy_chunks = [c for c in self._policy_chunks if c["source"] != filename]
        if persist and len(self._policy_chunks) < before:
            self._save_policy_cache()

    def flush_cache(self) -> None:
        if self._policy_chunks:
            self._save_policy_cache()

    def index_document(self, source: str, pages: list, *, persist: bool = True) -> int:
        """Embed each text chunk from a PDF/DOCX. pages = [(page_num, text), ...]."""
        filename = os.path.basename(source)
        self.remove_source(filename, persist=False)

        added = 0
        for page_num, text in pages:
            chunk = (text or "").strip()
            if len(chunk) < _MIN_CHUNK_CHARS:
                continue
            chunk = chunk[:_MAX_EMBED_CHARS]
            chunk_id = f"policy__{filename}__p{int(page_num)}"
            try:
                emb = self.bedrock.get_embedding(chunk, input_type="passage")
            except Exception as e:
                print(f"[VectorStore] Embed failed {chunk_id}: {e}")
                continue
            self._policy_chunks.append(
                {
                    "id": chunk_id,
                    "source": filename,
                    "page": int(page_num),
                    "text": chunk,
                    "embedding": emb,
                }
            )
            added += 1

        if added:
            print(f"[VectorStore] Indexed {added} chunks for {filename}")
            if persist:
                self._save_policy_cache()
        return added

    def index_all_from_duckdb(self, duckdb) -> int:
        result = duckdb.execute_query(
            "SELECT source, page, content FROM documents ORDER BY source, page"
        )
        if not result.get("success") or not result.get("rows"):
            return 0

        by_source: dict[str, list[tuple[int, str]]] = {}
        for row in result["rows"]:
            src, page, content = str(row[0]), int(row[1]), str(row[2] or "")
            by_source.setdefault(src, []).append((page, content))

        total = 0
        for src, pages in by_source.items():
            if self.is_source_indexed(src):
                continue
            total += self.index_document(src, pages, persist=False)
        if total:
            self.flush_cache()
        return total

    def search_policy(self, query: str, n_results: int = 12) -> list[dict]:
        if not self._policy_chunks:
            return []
        q_emb = self.bedrock.get_embedding(query, input_type="query")
        scored: list[tuple[float, dict]] = []
        for chunk in self._policy_chunks:
            sim = _cosine_similarity(q_emb, chunk["embedding"])
            scored.append((sim, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:n_results]
        return [
            {
                "text": c["text"],
                "metadata": {"source": c["source"], "page": c["page"]},
                "distance": 1.0 - sim,
            }
            for sim, c in top
        ]

    # Legacy stubs (banking table semantic search was never wired)
    def index_table(self, table_name: str, columns: list, rows: list, max_rows: int = 100):
        pass

    def search(self, query: str, n_results: int = 6) -> list[dict]:
        return self.search_policy(query, n_results=n_results)
