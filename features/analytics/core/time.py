"""
Time-scope resolution for the analytics assistant.
Merges explicit phrases in the question with UI filter months.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

try:
    IST = ZoneInfo("Asia/Kolkata")
except Exception:
    IST = timezone(timedelta(hours=5, minutes=30))

_MONTH_NAMES = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_MONTH_NAME_PATTERN = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)


def _month_num(name: str) -> int | None:
    return _MONTH_NAMES.get(name[:3].lower(), _MONTH_NAMES.get(name.lower()))


def today_ist() -> date:
    """Business 'today' for Jetking analytics — IST, not the app server OS clock."""
    return datetime.now(IST).date()


def rolling_last_12_iso(today: date | None = None) -> tuple[str, str]:
    """Inclusive start ISO and exclusive end ISO for last 12 months through today (IST)."""
    today = today or today_ist()
    try:
        start_d = today.replace(year=today.year - 1)
    except ValueError:
        start_d = today.replace(year=today.year - 1, day=28)
    start = start_d.strftime("%Y-%m-%d")
    end_excl = (today + timedelta(days=1)).strftime("%Y-%m-%d")
    return start, end_excl


def current_month() -> str:
    today = today_ist()
    return f"{today.year}-{today.month:02d}"


def current_quarter_months() -> tuple[list[str], str]:
    """Calendar months in the current quarter (e.g. Q2 → Apr–Jun)."""
    today = today_ist()
    q = (today.month - 1) // 3 + 1
    start = (q - 1) * 3 + 1
    months = [f"{today.year}-{m:02d}" for m in range(start, start + 3)]
    return months, f"Q{q} {today.year}"


def last_n_months(n: int) -> list[str]:
    today = today_ist()
    out, y, mo = [], today.year, today.month
    for _ in range(n):
        out.append(f"{y}-{mo:02d}")
        mo -= 1
        if mo == 0:
            mo, y = 12, y - 1
    return sorted(out)


def _parse_named_month(q: str) -> list[str] | None:
    """e.g. 'in march 2025', 'for jan 2024'."""
    m = re.search(rf"\b({_MONTH_NAME_PATTERN})\s+(\d{{4}})\b", q)
    if m:
        mo = _month_num(m.group(1))
        if mo:
            return [f"{int(m.group(2))}-{mo:02d}"]
    return None


def _months_between(start_y: int, start_m: int, end_y: int, end_m: int) -> list[str]:
    if (end_y, end_m) < (start_y, start_m):
        start_y, start_m, end_y, end_m = end_y, end_m, start_y, start_m
    out: list[str] = []
    y, m = start_y, start_m
    while (y, m) <= (end_y, end_m) and len(out) < 36:  # same 36-month cap as "last N months"
        out.append(f"{y}-{m:02d}")
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return out


def _parse_month_range(q: str) -> tuple[list[str], str] | None:
    """e.g. 'november 2025 to july 2026', 'from nov 2025 through july 2026'."""
    m = re.search(
        rf"\b({_MONTH_NAME_PATTERN})\s+(\d{{4}})\s*(?:to|through|until|-|–|and)\s*"
        rf"({_MONTH_NAME_PATTERN})\s+(\d{{4}})\b",
        q,
    )
    if not m:
        return None
    start_mo, end_mo = _month_num(m.group(1)), _month_num(m.group(3))
    if not start_mo or not end_mo:
        return None
    months = _months_between(int(m.group(2)), start_mo, int(m.group(4)), end_mo)
    if not months:
        return None
    return months, f"{months[0]} → {months[-1]}"


def resolve_effective_months(
    normalized_question: str,
    ui_months: list[str] | None,
    dashboard: str,
) -> tuple[list[str] | None, str]:
    """
    Returns (months_for_queries, human_period_label).
    None months = all-time (collection) or dashboard default (last 12) inside analytics_db.
    """
    q = normalized_question
    dash = (dashboard or "all").lower()

    if re.search(r"\b(all[- ]time|lifetime|ever|since inception)\b", q):
        return None, "all time"

    if re.search(r"\b(this month|current month|mtd|month[- ]to[- ]date)\b", q):
        return [current_month()], "this month"

    if re.search(r"\bthis quarter\b|\bcurrent quarter\b", q):
        months, label = current_quarter_months()
        return months, label

    if re.search(r"\b(last month|previous month)\b", q):
        today = today_ist()
        mo, y = today.month - 1, today.year
        if mo == 0:
            mo, y = 12, y - 1
        return [f"{y}-{mo:02d}"], "last month"

    m = re.search(r"\blast\s+(\d+)\s+months?\b", q)
    if m:
        n = min(int(m.group(1)), 36)
        return last_n_months(n), f"last {n} months"

    if re.search(r"\blast\s+12\s+months?\b|\bpast\s+year\b|\blast\s+year\b", q):
        return last_n_months(12), "last 12 months"

    ranged = _parse_month_range(q)
    if ranged:
        return ranged

    named = _parse_named_month(q)
    if named:
        return named, named[0]

    if ui_months:
        if len(ui_months) == 1:
            return ui_months, ui_months[0]
        return ui_months, f"{ui_months[0]} → {ui_months[-1]}"

    if dash == "collection":
        return None, "all time"

    return None, "last 12 months"


class EffectiveFilters:
    """UI filters with question-derived month override."""

    def __init__(self, branches: list[int], months: list[str] | None, period_label: str):
        self.branches = branches
        self.months = months
        self.period_label = period_label

    @classmethod
    def from_request(cls, filters, normalized: str, dashboard: str) -> EffectiveFilters:
        branches = [int(b) for b in (filters.branches or []) if b]
        ui_months = [m.strip() for m in (filters.months or []) if m.strip()] or None
        months, label = resolve_effective_months(normalized, ui_months, dashboard)
        return cls(branches, months, label)

    def as_filter_obj(self):
        from types import SimpleNamespace
        return SimpleNamespace(
            branches=self.branches,
            months=self.months,
            period_label=self.period_label,
            _effective_months=True,
        )
