#!/usr/bin/env python3
"""
Build/refresh the OKF+catalog embedding cache used for semantic intent routing.

Embeds every OKF bundle + catalog concept's text with the configured embed model
and writes {concept_id: vector} to okf_embeddings_cache.json next to rag.py.
Re-run this whenever catalog.py or an OKF bundle markdown file's content changes,
otherwise new phrases only help lexical scoring, not semantic retrieval.

  cd backend && python scripts/build_okf_embeddings_cache.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from features.analytics.assistant.okf.store import all_okf_concepts  # noqa: E402
from shared.bedrock_client import BedrockClient  # noqa: E402

_CACHE_FILE = (
    _BACKEND / "features" / "analytics" / "assistant" / "okf" / "okf_embeddings_cache.json"
)


def main() -> int:
    client = BedrockClient()
    concepts = all_okf_concepts()
    print(f"Embedding {len(concepts)} OKF/catalog concepts with {client.embed_model_id} ...")

    vectors: dict[str, list[float]] = {}
    failed: list[str] = []
    for i, concept in enumerate(concepts, 1):
        cid = concept.metric_id or concept.concept_id
        try:
            vectors[cid] = client.get_embedding(concept.text, input_type="passage")
            print(f"  [{i}/{len(concepts)}] OK  {cid}")
        except Exception as exc:
            failed.append(cid)
            print(f"  [{i}/{len(concepts)}] FAIL {cid}: {exc}", file=sys.stderr)

    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CACHE_FILE.write_text(
        json.dumps({"model": client.embed_model_id, "vectors": vectors}, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {len(vectors)} vectors to {_CACHE_FILE}")
    if failed:
        print(f"WARNING: {len(failed)} concept(s) failed to embed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
