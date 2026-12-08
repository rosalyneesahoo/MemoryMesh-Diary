"""Tiny date finder: ISO, '10 June 2025', 'June 10, 2025', 'June 2025'."""
from __future__ import annotations

import re
from datetime import date

_M = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"

_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MON},?\s+(\d{{4}})\b", re.I)
_MDY = re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)
_MY = re.compile(rf"\b{_MON}\s+(\d{{4}})\b", re.I)


def _safe(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def to_date(value) -> date | None:
    """Accept date / ISO string / None."""
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def find_dates(text: str) -> list[tuple[int, int, date]]:
    """Return (start, end, date) for every date in text, left to right, no overlaps."""
    found: list[tuple[int, int, date]] = []
    for pat, build in (
        (_ISO, lambda g: _safe(int(g[0]), int(g[1]), int(g[2]))),
        (_DMY, lambda g: _safe(int(g[2]), _M[g[1][:3].lower()], int(g[0]))),
        (_MDY, lambda g: _safe(int(g[2]), _M[g[0][:3].lower()], int(g[1]))),
        (_MY, lambda g: _safe(int(g[1]), _M[g[0][:3].lower()], 1)),
    ):
        for m in pat.finditer(text):
            d = build(m.groups())
            if d and not any(m.start() < e and s < m.end() for s, e, _ in found):
                found.append((m.start(), m.end(), d))
    return sorted(found)
