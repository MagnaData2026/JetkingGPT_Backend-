"""Load OKF bundle + analytics catalog into searchable concept chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_BUNDLE_DIR = Path(__file__).resolve().parent / "bundle"
_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)", re.DOTALL)


@dataclass(frozen=True)
class OKFConcept:
    concept_id: str
    concept_type: str
    database: str
    metric_id: str | None
    title: str
    text: str
    path: str


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    m = _FRONTMATTER.match(raw.strip())
    if not m:
        return {}, raw.strip()
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, m.group(2).strip()


def load_okf_concepts() -> list[OKFConcept]:
    """Load markdown concepts from OKF bundle directory."""
    concepts: list[OKFConcept] = []
    for path in sorted(_BUNDLE_DIR.rglob("*.md")):
        if path.name in ("index.md", "log.md"):
            continue
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        rel = str(path.relative_to(_BUNDLE_DIR)).replace("\\", "/")
        concept_id = meta.get("id") or path.stem
        concepts.append(
            OKFConcept(
                concept_id=concept_id,
                concept_type=meta.get("type", "Concept"),
                database=meta.get("database", ""),
                metric_id=meta.get("metric_id") or meta.get("id"),
                title=meta.get("title") or concept_id,
                text=f"{meta.get('title', concept_id)}\n{body}",
                path=rel,
            )
        )
    return concepts


def load_catalog_concepts() -> list[OKFConcept]:
    """Mirror analytics_catalog metrics as OKF-style concepts for RAG."""
    from features.analytics.catalog.catalog import all_metrics

    out: list[OKFConcept] = []
    for m in all_metrics():
        body = (
            f"# {m.title}\n\n{m.description}\n\n"
            f"Database: {m.db}\n"
            f"Metric id: {m.id}\n"
        )
        if m.phrases:
            body += "\n## Example questions\n" + "\n".join(f"- {p}" for p in m.phrases)
        if m.keywords:
            body += "\n## Keywords\n" + ", ".join(m.keywords)
        if m.not_for:
            body += "\n## Not the same as\n" + "\n".join(f"- {x}" for x in m.not_for)
        out.append(
            OKFConcept(
                concept_id=m.id,
                concept_type="Metric",
                database=m.db,
                metric_id=m.id,
                title=m.title,
                text=body,
                path=f"catalog/{m.id}.md",
            )
        )
    return out


def all_okf_concepts() -> list[OKFConcept]:
    """OKF bundle files + catalog metrics (deduped by metric_id)."""
    seen: set[str] = set()
    merged: list[OKFConcept] = []
    for c in load_okf_concepts() + load_catalog_concepts():
        key = c.metric_id or c.concept_id
        if key in seen and c.concept_type == "Metric":
            continue
        seen.add(key)
        merged.append(c)
    return merged
