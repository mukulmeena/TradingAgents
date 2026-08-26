"""Prop weekend session policy — no Friday→Sunday hold (ops overlay).

FundedNext Stellar 2-Step *allows* weekend holding; this module enforces a
stricter bot policy: flatten at Friday UTC cutoff and block new opens until
Sunday reopen. See ``PROP_FLAT_WEEKEND`` in live config.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from tradingagents.live.config import (
    PROP_FLAT_WEEKEND,
    PROP_FRIDAY_FLAT_UTC_HOUR,
    PROP_FRIDAY_FLAT_UTC_MINUTE,
    PROP_SUNDAY_REOPEN_UTC_HOUR,
    PROP_SUNDAY_REOPEN_UTC_MINUTE,
)


def _as_utc(when: datetime | None) -> datetime:
    if when is None:
        return datetime.now(timezone.utc)
    if getattr(when, "tzinfo", None) is None:
        return when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def _parse_when(when: Any | None) -> datetime:
    if when is None:
        return datetime.now(timezone.utc)
    if isinstance(when, datetime):
        return _as_utc(when)
    try:
        raw = str(when).replace("Z", "+00:00")
        return _as_utc(datetime.fromisoformat(raw))
    except ValueError:
        return datetime.now(timezone.utc)


def in_weekend_flat_window(
    when: Any | None = None,
    *,
    enabled: bool | None = None,
) -> bool:
    """True from Friday flat cutoff through Sunday reopen (UTC)."""
    if not (PROP_FLAT_WEEKEND if enabled is None else bool(enabled)):
        return False
    utc = _parse_when(when)
    wd = int(utc.weekday())  # Mon=0 … Fri=4 Sat=5 Sun=6
    hm = (int(utc.hour), int(utc.minute))
    fri = (int(PROP_FRIDAY_FLAT_UTC_HOUR), int(PROP_FRIDAY_FLAT_UTC_MINUTE))
    sun = (int(PROP_SUNDAY_REOPEN_UTC_HOUR), int(PROP_SUNDAY_REOPEN_UTC_MINUTE))
    if wd == 4:
        return hm >= fri
    if wd == 5:
        return True
    if wd == 6:
        return hm < sun
    return False


def block_new_entries_for_weekend(
    when: Any | None = None,
    *,
    enabled: bool | None = None,
) -> bool:
    """Same window as flatten — no new risk into the weekend gap."""
    return in_weekend_flat_window(when, enabled=enabled)
