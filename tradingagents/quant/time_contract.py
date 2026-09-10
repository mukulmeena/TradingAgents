"""UTC timestamp contract for bars, ledger stamps, and server-day math.

OHLCV ``Date`` columns are stored as timezone-naive UTC (epoch interpreted as
UTC, tz stripped after an aware parse). Convert to ``Europe/Athens`` only for
FundedNext server-day and session decisions. Ledger / journal strings always use
``iso_utc`` (``...Z``).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

UTC = timezone.utc
DEFAULT_SERVER_TZ = "Europe/Athens"


def to_utc(ts: Any) -> pd.Timestamp | None:
    """Parse any stamp as timezone-aware UTC. Naive values are treated as UTC."""
    if ts is None:
        return None
    if isinstance(ts, datetime) and not isinstance(ts, pd.Timestamp):
        if ts.tzinfo is None:
            t = pd.Timestamp(ts, tz="UTC")
        else:
            t = pd.Timestamp(ts).tz_convert("UTC")
        return t
    t = pd.Timestamp(ts)
    if pd.isna(t):
        return None
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def to_naive_utc(ts: Any) -> pd.Timestamp | None:
    """UTC-aware parse then strip tz for OHLCV storage / naive comparisons."""
    t = to_utc(ts)
    if t is None:
        return None
    return t.tz_convert(None)


def series_to_naive_utc(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.tz_convert(None)


def to_server_tz(ts: Any, tz_name: str = DEFAULT_SERVER_TZ) -> pd.Timestamp | None:
    """UTC-aware parse, then convert to the broker/server timezone (Athens)."""
    t = to_utc(ts)
    if t is None:
        return None
    return t.tz_convert(ZoneInfo(tz_name))


def server_date(ts: Any, tz_name: str = DEFAULT_SERVER_TZ) -> date | None:
    loc = to_server_tz(ts, tz_name)
    if loc is None:
        return None
    return loc.date()


def iso_utc(ts: Any | None = None) -> str:
    """Ledger/journal stamp: always UTC with a ``Z`` suffix."""
    if ts is None:
        t = datetime.now(UTC)
        return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    t = to_utc(ts)
    if t is None:
        return ""
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def holding_seconds(entry_ts: Any, exit_ts: Any) -> float | None:
    """Signed hold in seconds. Negative means exit precedes entry."""
    a = to_utc(entry_ts)
    b = to_utc(exit_ts)
    if a is None or b is None:
        return None
    return float((b - a).total_seconds())
