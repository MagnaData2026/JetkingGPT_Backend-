"""OKF RAG — retrieve relevant metric/table/mapping concepts for intent routing."""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from features.analytics.assistant.okf.store import OKFConcept, all_okf_concepts

_CACHE_FILE = Path(__file__).resolve().parent / "okf_embeddings_cache.json"
_TOP_K = 6

_RAG_SINGLETON: "OKFRagIndex | None" = None


@dataclass
class OKFHit:
    concept: OKFConcept
    score: float


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def get_okf_rag(bedrock: Any = None) -> "OKFRagIndex":
    """Process-wide singleton — concepts and embed cache loaded once."""
    global _RAG_SINGLETON
    if _RAG_SINGLETON is None:
        _RAG_SINGLETON = OKFRagIndex(bedrock)
    elif bedrock and _RAG_SINGLETON.bedrock is None:
        _RAG_SINGLETON.bedrock = bedrock
    return _RAG_SINGLETON


class OKFRagIndex:
    """In-memory OKF concept index with optional Titan embeddings."""

    def __init__(self, bedrock: Any = None):
        self.bedrock = bedrock
        self._concepts = all_okf_concepts()
        self._vectors: dict[str, list[float]] = {}
        self._load_cache()

    def _load_cache(self):
        if not _CACHE_FILE.exists():
            return
        try:
            with open(_CACHE_FILE, encoding="utf-8") as f:
                self._vectors = json.load(f).get("vectors") or {}
        except Exception as exc:
            logging.warning("OKF embed cache load failed: %s", exc)

    def _embed(self, text: str) -> list[float] | None:
        if not self.bedrock or not hasattr(self.bedrock, "get_embedding"):
            return None
        try:
            return self.bedrock.get_embedding(text[:8000], input_type="passage")
        except Exception as exc:
            logging.debug("OKF embedding failed: %s", exc)
            return None

    def _lexical_score(self, query: str, concept: OKFConcept) -> float:
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        doc = set(re.findall(r"[a-z0-9]+", concept.text.lower()))
        if not q or not doc:
            return 0.0
        return len(q & doc) / max(len(q), 1)

    def search(self, query: str, n_results: int = _TOP_K, *, lexical_only: bool = False) -> list[OKFHit]:
        """One search per question — uses cached vectors only (no on-request concept embedding)."""
        scored: list[OKFHit] = []
        q_vec = None if lexical_only else self._embed(query)

        for concept in self._concepts:
            lex = self._lexical_score(query, concept)
            emb = 0.0
            cid = concept.metric_id or concept.concept_id
            if q_vec and cid in self._vectors:
                emb = _cosine(q_vec, self._vectors[cid])
            combined = emb * 0.55 + lex * 0.45 if q_vec else lex
            if concept.concept_type == "Metric":
                combined += 0.05
            scored.append(OKFHit(concept=concept, score=combined))

        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:n_results]

    @staticmethod
    def hits_to_debug(hits: list[OKFHit]) -> list[dict]:
        return [
            {
                "id": h.concept.metric_id or h.concept.concept_id,
                "type": h.concept.concept_type,
                "score": round(h.score, 3),
                "path": h.concept.path,
            }
            for h in hits
        ]

    def suggest_metric_from_hits(
        self, hits: list[OKFHit], min_score: float = 0.38, query: str = "",
    ) -> tuple[str | None, list[dict]]:
        debug = self.hits_to_debug(hits)
        metric_hits = [
            h for h in hits
            if h.concept.concept_type == "Metric"
            and h.concept.metric_id
            and h.score >= min_score
        ]
        if not metric_hits:
            return None, debug

        from features.analytics.catalog.catalog import get_metric

        def _phrase_rank(mid: str) -> float:
            spec = get_metric(mid)
            if not spec or not query:
                return 0.0
            q = query.lower().strip()
            best = 0.0
            for phrase in spec.phrases:
                p = phrase.lower().strip()
                if p == q:
                    best = max(best, 1.0)
                elif p in q:
                    best = max(best, 0.8)
            return best

        def _metric_priority(mid: str) -> int:
            spec = get_metric(mid)
            return spec.priority if spec else 0

        best_hit = max(
            metric_hits,
            key=lambda h: (
                h.score,
                _phrase_rank(h.concept.metric_id or ""),
                _metric_priority(h.concept.metric_id or ""),
            ),
        )
        return best_hit.concept.metric_id, debug

    def suggest_metric_id(self, query: str, min_score: float = 0.38) -> tuple[str | None, list[dict]]:
        return self.suggest_metric_from_hits(self.search(query), min_score)

    @staticmethod
    def context_from_hits(hits: list[OKFHit], n_results: int = 4) -> str:
        lines = ["OKF knowledge retrieved for this question:"]
        for h in hits[:n_results]:
            cid = h.concept.metric_id or h.concept.concept_id
            lines.append(
                f"- [{h.concept.concept_type}] {cid} (score={h.score:.2f}): "
                f"{h.concept.text[:400].replace(chr(10), ' ')}"
            )
        return "\n".join(lines)

    def context_for_llm(self, query: str, n_results: int = 4) -> str:
        return self.context_from_hits(self.search(query), n_results=n_results)
