"""Fetch + cache Binance 5m bars for sandbox backtests.

Cache lives under ``KLINES_CACHE_DIR`` (shared across run_ids). Fetch only
when the symbol×days parquet is missing (or unreadable / too short).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from tradingagents.live.config import KLINES_CACHE_DIR
from tradingagents.live.runtime.binance_feed import BINANCE_REST, OHLCV_COLS, to_binance_symbol

logger = logging.getLogger(__name__)

# Canonical lookback buckets (days) for shared cache filenames.
_CACHE_BUCKETS: tuple[int, ...] = (90, 180, 365, 730)


def klines_cache_days(months: float) -> int:
    """Map a months lookback to the nearest canonical cache bucket days."""
    days = max(1, int(round(float(months) * 30.4375)))
    for b in _CACHE_BUCKETS:
        if days <= b:
            return b
    return _CACHE_BUCKETS[-1]


def _cache_filename(symbol: str, days: int) -> str:
    sym = symbol.upper().replace("/", "-")
    return f"klines_{sym}_5m_{int(days)}d.parquet"


def _read_cache(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if len(df) >= 200:
            logger.info("cache hit %s rows=%d", path.name, len(df))
            return df
        logger.warning("cache too short %s rows=%d — refetch", path.name, len(df))
    except Exception:  # noqa: BLE001
        logger.exception("cache read failed %s", path)
    return None


def _slice_last_days(df: pd.DataFrame, days: int) -> pd.DataFrame:
    if df.empty or "Date" not in df.columns:
        return df
    end = pd.to_datetime(df["Date"]).max()
    start = end - pd.Timedelta(days=int(days))
    out = df[pd.to_datetime(df["Date"]) >= start].copy()
    return out.reset_index(drop=True)


def fetch_klines_5m(
    symbol: str,
    *,
    days: int,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Page Binance 5m klines; use shared parquet cache when present.

    Lookup order:
      1. Exact ``klines_{SYM}_5m_{days}d.parquet``
      2. Longer canonical bucket (90/180/365), sliced to ``days``
      3. Network fetch → write exact-days parquet under cache_dir
    """
    root = Path(cache_dir) if cache_dir is not None else KLINES_CACHE_DIR
    root.mkdir(parents=True, exist_ok=True)
    days = max(1, int(days))
    exact_path = root / _cache_filename(symbol, days)

    hit = _read_cache(exact_path)
    if hit is not None:
        return hit

    # Prefer a longer shared bucket over re-fetching (e.g. 12m covers 3m/6m).
    for bucket in sorted(_CACHE_BUCKETS, reverse=True):
        if bucket < days:
            continue
        longer = _read_cache(root / _cache_filename(symbol, bucket))
        if longer is None:
            continue
        sliced = _slice_last_days(longer, days)
        if len(sliced) >= 200:
            logger.info(
                "cache slice %s from %dd → %dd rows=%d",
                symbol,
                bucket,
                days,
                len(sliced),
            )
            return sliced

    binance_sym = to_binance_symbol(symbol)
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - int(days * 86400 * 1000)
    url = f"{BINANCE_REST}/api/v3/klines"
    records: list[dict[str, Any]] = []
    cursor = start_ms
    page_limit = 1000
    logger.info("cache miss %s — fetching %dd from Binance", symbol, days)
    while cursor < end_ms:
        resp = requests.get(
            url,
            params={
                "symbol": binance_sym,
                "interval": "5m",
                "startTime": cursor,
                "endTime": end_ms,
                "limit": page_limit,
            },
            timeout=30,
        )
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            break
        for k in rows:
            close_time_ms = int(k[6])
            if close_time_ms > end_ms:
                continue
            records.append(
                {
                    "Date": pd.to_datetime(int(k[0]), unit="ms", utc=True).tz_localize(None),
                    "Open": float(k[1]),
                    "High": float(k[2]),
                    "Low": float(k[3]),
                    "Close": float(k[4]),
                    "Volume": float(k[5]),
                }
            )
        last_open = int(rows[-1][0])
        next_cursor = last_open + 5 * 60 * 1000
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(rows) < page_limit:
            break
        time.sleep(0.05)

    if not records:
        return pd.DataFrame(columns=["Date", *OHLCV_COLS])
    df = pd.DataFrame.from_records(records)
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if not df.empty and df["Date"].iloc[-1] + pd.Timedelta(minutes=5) > now:
        df = df.iloc[:-1].reset_index(drop=True)

    if not df.empty:
        try:
            df.to_parquet(exact_path, index=False)
            logger.info("cache write %s rows=%d", exact_path.name, len(df))
        except Exception:  # noqa: BLE001
            logger.exception("cache write failed %s", exact_path)
    return df
