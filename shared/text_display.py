"""ASCII-safe display text for UI and chat responses."""
from __future__ import annotations

import re

_MOJIBAKE = (
    ("â€”", " - "),
    ("â€“", " - "),
    ("â€¦", "..."),
    ("â‚¹", "Rs "),
    ("Ã—", "x"),
    ("Ã¢â‚¬â€", " - "),
)

_UNICODE = (
    ("\u2014", " - "),  # em dash
    ("\u2013", " - "),  # en dash
    ("\u2026", "..."),   # ellipsis
    ("\u20b9", "Rs "),   # rupee
    ("\ufffd", ""),      # replacement character
)


def ascii_safe_display(text: str | None) -> str:
    """Strip mojibake and non-ASCII punctuation from user-visible strings."""
    if not text:
        return text or ""
    out = str(text)
    for src, dst in _MOJIBAKE:
        out = out.replace(src, dst)
    for src, dst in _UNICODE:
        out = out.replace(src, dst)
    out = re.sub(r"[\x80-\x9f]", "-", out)
    return out
