"""
Queue for real production failures before they are codified in production_misroutes.py.

Workflow:
  1. User reports wrong answer OR audit trail shows parity_ok=false
  2. python scripts/collect_failed_question.py ...
  3. Fix routing/OKF/catalog; add ProductionMisroute entry
  4. Mark queue item fixed: python scripts/collect_failed_question.py --resolve <id>
  5. python scripts/check_analytics_deploy.py  (must pass before deploy)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

_QUEUE_PATH = Path(__file__).resolve().parent / "failed_questions_queue.json"


@dataclass
class FailedQuestion:
    question: str
    dashboard: str
    wrong_metric: str
    correct_metric: str = ""
    note: str = ""
    parity_ok: bool | None = None
    status: str = "pending"  # pending | fixed
    id: str = field(default_factory=lambda: uuid4().hex[:12])
    reported_at: str = field(default_factory=lambda: date.today().isoformat())

    def to_misroute_snippet(self) -> str:
        """Python snippet to paste into production_misroutes.py."""
        note = self.note or f"Reported {self.reported_at}"
        return (
            "    ProductionMisroute(\n"
            f'        "{self.question}",\n'
            f'        "{self.dashboard}",\n'
            f'        "{self.correct_metric}",\n'
            f'        "{self.wrong_metric}",\n'
            f'        "{note}",\n'
            "    ),"
        )


def _load_raw() -> dict[str, Any]:
    if not _QUEUE_PATH.exists():
        return {"failures": []}
    return json.loads(_QUEUE_PATH.read_text(encoding="utf-8"))


def _save_raw(data: dict[str, Any]) -> None:
    _QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _QUEUE_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_queue() -> list[FailedQuestion]:
    raw = _load_raw()
    out: list[FailedQuestion] = []
    for item in raw.get("failures", []):
        out.append(FailedQuestion(**{k: v for k, v in item.items() if k != "_comment"}))
    return out


def pending_failures() -> list[FailedQuestion]:
    return [f for f in load_queue() if f.status == "pending"]


def add_failure(fq: FailedQuestion) -> FailedQuestion:
    data = _load_raw()
    failures = data.setdefault("failures", [])
    for existing in failures:
        if (
            existing.get("question", "").strip().lower() == fq.question.strip().lower()
            and existing.get("dashboard") == fq.dashboard
            and existing.get("status") == "pending"
        ):
            return FailedQuestion(**existing)
    failures.append(asdict(fq))
    _save_raw(data)
    return fq


def resolve_failure(failure_id: str) -> bool:
    data = _load_raw()
    found = False
    for item in data.get("failures", []):
        if item.get("id") == failure_id:
            item["status"] = "fixed"
            found = True
    if found:
        _save_raw(data)
    return found


def from_debug_payload(debug: dict[str, Any], question: str, dashboard: str) -> FailedQuestion:
    """Build a FailedQuestion from /analytics/chat debug JSON."""
    return FailedQuestion(
        question=question or debug.get("question_asked", ""),
        dashboard=dashboard or debug.get("dashboard", "all"),
        wrong_metric=debug.get("intent") or debug.get("arbitration_winner") or "unknown",
        correct_metric="",
        note=(
            f"parity_ok={debug.get('parity_ok')}; "
            f"note={debug.get('parity_note')}; "
            f"reason={debug.get('arbitration_reason', '')}"
        ),
        parity_ok=debug.get("parity_ok"),
    )
