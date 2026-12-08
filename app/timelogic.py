"""Step 6: the clock. Plain deterministic rules - no ML.

Intervals are half-open: a card is true on day X when  valid_from <= X < valid_to.
valid_from = None means "start unknown" (treated as -infinity);
valid_to   = None means "still true"    (treated as +infinity).
"""
from __future__ import annotations

from datetime import date
from typing import Iterable

from .models import MemoryCard, Status

_LIVE = (Status.CURRENT, Status.HISTORICAL)


def valid_at(valid_from: date | None, valid_to: date | None, day: date) -> bool:
    return (valid_from is None or valid_from <= day) and (valid_to is None or day < valid_to)


def overlaps(a_from: date | None, a_to: date | None, b_from: date | None, b_to: date | None) -> bool:
    a_start_before_b_end = b_to is None or a_from is None or a_from < b_to
    b_start_before_a_end = a_to is None or b_from is None or b_from < a_to
    return a_start_before_b_end and b_start_before_a_end


def as_of(cards: Iterable[MemoryCard], day: date) -> list[MemoryCard]:
    """'What was true on day X?'  Rejected / pending cards are never 'true'."""
    return [c for c in cards if c.status in _LIVE and valid_at(c.valid_from, c.valid_to, day)]


def compare_start(new_from: date | None, old_from: date | None) -> str:
    """Is the new fact's real-world start newer / older / the same as the old one's?"""
    if new_from is None:
        return "unknown"
    if old_from is None:
        return "newer"      # old fact has been true "since forever"; a dated claim is later
    if new_from > old_from:
        return "newer"
    if new_from < old_from:
        return "older"
    return "same"


def history_interval(new_from: date | None, new_to: date | None,
                     current_from: date | None) -> tuple[date | None, date | None]:
    """Where does a late-arriving *older* fact sit on the timeline?  It must end where the
    current fact begins, unless the report itself says when it ended."""
    end = new_to
    if end is None:
        end = current_from
    elif current_from is not None and end > current_from:
        end = current_from
    if new_from is not None and end is not None and end < new_from:
        end = new_from
    return new_from, end


def close_interval(valid_from: date | None, new_end: date) -> date:
    """Clamp a closing date so valid_to is never before valid_from."""
    if valid_from is not None and new_end < valid_from:
        return valid_from
    return new_end
