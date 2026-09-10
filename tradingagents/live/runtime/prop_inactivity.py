"""FundedNext 30-day inactivity warning (not a trade block).

Blocking new trades would make inactivity worse. This module reports age since
the last EXECUTED fill so ops can place a compliant trade before day 30.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from tradingagents.quant.time_contract import to_utc

WARN_DAYS = 25
CRITICAL_DAYS = 30


def days_since(ts: Any, *, now: datetime | None = None) -> float | None:
    t = to_utc(ts)
    if t is None:
        return None
    now_utc = to_utc(now if now is not None else datetime.now(timezone.utc))
    if now_utc is None:
        return None
    return float((now_utc - t).total_seconds()) / 86400.0


def last_executed_ts(ledger_index: Any | None) -> str | None:
    if ledger_index is None:
        return None
    by_id = getattr(ledger_index, "_by_id", None)
    if isinstance(by_id, dict):
        rows: Any = list(by_id.values())
    else:
        rows = getattr(ledger_index, "rows", None)
        if not rows:
            getter = getattr(ledger_index, "all_rows", None)
            if callable(getter):
                rows = getter()
            else:
                return None
    best: str | None = None
    best_t = None
    for row in rows:
        if isinstance(row, dict):
            dec = str(row.get("decision") or "")
            ts = row.get("ts") or row.get("entry_ts") or row.get("opened_at")
        else:
            dec = str(getattr(row, "decision", "") or "")
            ts = getattr(row, "ts", None)
        if dec.upper() != "EXECUTED":
            continue
        t = to_utc(ts)
        if t is None:
            continue
        if best_t is None or t > best_t:
            best_t = t
            best = str(ts)
    return best


def inactivity_status(
    ledger_index: Any | None,
    *,
    now: datetime | None = None,
    warn_days: float = WARN_DAYS,
    critical_days: float = CRITICAL_DAYS,
) -> dict[str, Any]:
    last = last_executed_ts(ledger_index)
    age = days_since(last, now=now) if last else None
    level = "ok"
    if age is None:
        level = "unknown"
    elif age >= float(critical_days):
        level = "critical"
    elif age >= float(warn_days):
        level = "warning"
    return {
        "last_executed_ts": last,
        "days_since_last_trade": None if age is None else round(age, 3),
        "level": level,
        "warn_days": float(warn_days),
        "critical_days": float(critical_days),
    }
