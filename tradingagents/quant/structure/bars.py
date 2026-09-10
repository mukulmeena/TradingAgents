"""OHLC row helpers for LS detectors — no pandas in the live path."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from tradingagents.quant.time_contract import iso_utc, to_utc

# (iso_utc, open, high, low, close, volume)
Bar = tuple[str, float, float, float, float, float]


def epoch_utc(ts: Any) -> float:
    t = to_utc(ts)
    if t is None:
        return 0.0
    return float(t.timestamp())


def bar_time(ts: Any) -> str:
    return iso_utc(ts) if ts is not None else ""


def floor_epoch(epoch_s: float, minutes: int) -> int:
    span = max(1, int(minutes)) * 60
    return (int(epoch_s) // span) * span


def from_mapping(row: Any) -> Bar:
    if isinstance(row, dict):
        ts = row.get("Date")
        return (
            bar_time(ts),
            float(row["Open"]),
            float(row["High"]),
            float(row["Low"]),
            float(row["Close"]),
            float(row.get("Volume") or 0.0),
        )
    ts = row["Date"] if "Date" in row.index else getattr(row, "Date", None)
    vol = float(row["Volume"]) if "Volume" in row.index else 0.0
    return (
        bar_time(ts),
        float(row["Open"]),
        float(row["High"]),
        float(row["Low"]),
        float(row["Close"]),
        vol,
    )


def highs(bars: Sequence[Bar]) -> list[float]:
    return [b[2] for b in bars]


def lows(bars: Sequence[Bar]) -> list[float]:
    return [b[3] for b in bars]


def closes(bars: Sequence[Bar]) -> list[float]:
    return [b[4] for b in bars]


def opens(bars: Sequence[Bar]) -> list[float]:
    return [b[1] for b in bars]


def times(bars: Sequence[Bar]) -> list[str]:
    return [b[0] for b in bars]


def last_bar(bars: Sequence[Bar]) -> Bar | None:
    return bars[-1] if bars else None


def parse_iso_to_utc(ts: str) -> datetime | None:
    if not ts:
        return None
    t = to_utc(ts)
    if t is None:
        return None
    return t.to_pydatetime()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)
