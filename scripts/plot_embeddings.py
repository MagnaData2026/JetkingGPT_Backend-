#!/usr/bin/env python3
"""
Visualize metric-routing embeddings in 2D to diagnose confusable metrics.

The catalog/OKF router (features/analytics/catalog/router.py,
features/analytics/assistant/okf/rag.py) ranks metrics by blending lexical
score with Titan/NVIDIA embedding cosine similarity computed in full
dimensionality (1024-d). This script projects that same embedding space down
to 2D (PCA) purely so a human can see which metrics cluster too close
together — it does not feed back into routing itself.

Labeled example set (~200-250 texts, each tagged with its metric_id):
  - ALL_ROUTING_QUESTIONS   — golden + extended routing-benchmark questions
  - PRODUCTION_MISROUTES    — real production questions (correct_metric label)
  - MetricSpec.phrases      — catalog example phrases, one metric_id per phrase

Run:
  cd backend && venv\\Scripts\\python.exe scripts/plot_embeddings.py
  cd backend && venv\\Scripts\\python.exe scripts/plot_embeddings.py --max-examples 250 --out scripts/embedding_plot.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import numpy as np

from features.analytics.assistant.intent.arbitration_config import ALL_ROUTING_QUESTIONS
from features.analytics.assistant.intent.production_misroutes import PRODUCTION_MISROUTES
from features.analytics.catalog.catalog import all_metrics
from shared.bedrock_client import BedrockClient

_CACHE_FILE = Path(__file__).resolve().parent / "embedding_plot_cache.json"
_DEFAULT_OUT = Path(__file__).resolve().parent / "embedding_plot.png"
_MIN_EXAMPLES = 200
_MAX_EXAMPLES = 250


def build_examples(max_examples: int = _MAX_EXAMPLES) -> list[tuple[str, str]]:
    """Deduped (text, metric_id) pairs from real routing data + catalog phrases."""
    seen: set[tuple[str, str]] = set()
    examples: list[tuple[str, str]] = []

    def add(text: str, label: str) -> None:
        text = (text or "").strip()
        label = (label or "").strip()
        key = (text.lower(), label)
        if not text or not label or key in seen:
            return
        seen.add(key)
        examples.append((text, label))

    for question, _dashboard, expected in ALL_ROUTING_QUESTIONS:
        add(question, expected)

    for misroute in PRODUCTION_MISROUTES:
        add(misroute.question, misroute.correct_metric)

    for spec in all_metrics():
        for phrase in spec.phrases:
            if len(examples) >= max_examples:
                return examples
            add(phrase, spec.id)

    return examples[:max_examples]


def _load_cache() -> dict[str, list[float]]:
    if not _CACHE_FILE.exists():
        return {}
    try:
        return json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[cache] load failed, re-embedding everything: {exc}")
        return {}


def _save_cache(cache: dict[str, list[float]]) -> None:
    _CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")


def embed_examples(
    bedrock: BedrockClient, examples: list[tuple[str, str]]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Embed each example text (cached on disk so re-runs don't re-call the API)."""
    cache = _load_cache()
    vectors: list[list[float]] = []
    labels: list[str] = []
    texts: list[str] = []
    new_embeds = 0

    for i, (text, label) in enumerate(examples, start=1):
        cache_key = text.lower()
        vec = cache.get(cache_key)
        if vec is None:
            try:
                vec = bedrock.get_embedding(text, input_type="passage")
            except Exception as exc:
                print(f"  [skip] embed failed for {text!r}: {exc}")
                continue
            cache[cache_key] = vec
            new_embeds += 1
        vectors.append(vec)
        labels.append(label)
        texts.append(text)
        if i % 25 == 0 or i == len(examples):
            print(f"  embedded {i}/{len(examples)} ({new_embeds} new API calls so far)")

    if new_embeds:
        _save_cache(cache)
        print(f"[cache] saved {new_embeds} new vectors to {_CACHE_FILE.name}")

    return np.array(vectors, dtype=float), labels, texts


def pca_2d(vectors: np.ndarray) -> np.ndarray:
    """PCA via SVD — no scikit-learn dependency needed."""
    centered = vectors - vectors.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T


def plot(coords: np.ndarray, labels: list[str], out_path: Path, n_examples: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    unique_labels = sorted(set(labels))
    # tab20 alone repeats after 20 colors; chain tab20b/tab20c for up to 60 distinct hues
    # so metrics don't silently share a color in a 40-50 label legend.
    palette = [
        plt.get_cmap(name)(i)
        for name in ("tab20", "tab20b", "tab20c")
        for i in range(20)
    ]
    color_map = {lbl: palette[i % len(palette)] for i, lbl in enumerate(unique_labels)}

    fig, ax = plt.subplots(figsize=(18, 12))
    for lbl in unique_labels:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        ax.scatter(
            coords[idx, 0], coords[idx, 1],
            s=22, alpha=0.75, label=lbl, color=color_map[lbl],
        )

    ax.set_title(
        f"Metric-routing embeddings — PCA 2D projection\n"
        f"{n_examples} examples across {len(unique_labels)} metric_ids"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(
        fontsize=6, ncol=2, loc="upper left",
        bbox_to_anchor=(1.01, 1.0), borderaxespad=0,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-examples", type=int, default=_MAX_EXAMPLES)
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    args = parser.parse_args()

    examples = build_examples(args.max_examples)
    n_metrics = len(set(label for _, label in examples))
    print(f"Built {len(examples)} labeled examples across {n_metrics} metric_ids")
    if len(examples) < _MIN_EXAMPLES:
        print(f"WARNING: only {len(examples)} examples, below the {_MIN_EXAMPLES} target")

    bedrock = BedrockClient()
    print(f"Provider={bedrock.provider}  embed_model={bedrock.embed_model_id}")

    vectors, labels, _texts = embed_examples(bedrock, examples)
    if len(vectors) < 3:
        print("Not enough successful embeddings to plot (need >= 3).")
        return 1

    coords = pca_2d(vectors)
    plot(coords, labels, args.out, len(vectors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
