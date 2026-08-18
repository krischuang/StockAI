"""
Shared Australia/Sydney time utilities.

Every timestamp generated anywhere in the platform (quant_platform and
live_trader) should go through this module rather than calling
datetime.utcnow()/datetime.now()/date.today() directly, so the whole
platform — API responses, scheduler firing, daily reports, logs, and audit
trails — agrees on a single clock: Australia/Sydney.
"""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

SYDNEY_TZ = ZoneInfo("Australia/Sydney")
UTC_TZ = ZoneInfo("UTC")


def now_syd() -> datetime:
    """Timezone-aware current time in Australia/Sydney."""
    return datetime.now(SYDNEY_TZ)


def now_syd_iso() -> str:
    """Current Sydney time as an ISO8601 string with UTC offset, e.g. '...+10:00'."""
    return now_syd().isoformat()


def today_syd() -> date:
    """Current calendar date in Australia/Sydney."""
    return now_syd().date()


def parse_syd(value: str) -> datetime:
    """
    Parse a stored ISO timestamp into a timezone-aware Australia/Sydney datetime.

    Rows written before the Sydney-time migration are naive strings that were
    actually UTC; a naive parse result is assumed to be legacy UTC and
    converted, so old and new rows can both be safely diffed against
    now_syd() without raising.
    """
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC_TZ)
    return dt.astimezone(SYDNEY_TZ)
