"""5m OHLCV fetch + higher-timeframe aggregation.

Hard rule: the vendor is queried for **5m bars only**. ``15m``, ``1h``,
``4h``, and ``1d`` are derived by resampling closed 5m candles.
"""

from __future__ import annotations

import logging
import os
from datetime import timedelta

import pandas as pd
import yfinance as yf

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.stockstats_utils import (
    _assert_ohlcv_not_stale,
    _clean_dataframe,
    _ensure_date_column,
    yf_retry,
)
from tradingagents.dataflows.symbol_utils import NoMarketDataError, normalize_symbol
from tradingagents.dataflows.utils import safe_ticker_component
from tradingagents.quant.types import DERIVED_TIMEFRAMES, TF_MINUTES, Timeframe

logger = logging.getLogger(__name__)

# yfinance 5m history is capped (~60 days). Request a generous window and let
# the cache keep the latest successful download.
_DEFAULT_5M_LOOKBACK_DAYS = 59

_RESAMPLE_RULE: dict[Timeframe, str] = {
    Timeframe.M15: "15min",
    Timeframe.H1: "1h",
    Timeframe.H4: "4h",
    Timeframe.D1: "1D",
}

OHLCV_COLS = ("Open", "High", "Low", "Close", "Volume")


def _to_naive_utc(series: pd.Series) -> pd.Series:
    """Normalize timestamps to tz-naive UTC so comparisons with date cutoffs work.

    yfinance 5m bars are often ``datetime64[s, UTC]``; cached CSVs may reload as
    tz-aware or tz-naive. Mixing either with a naive cutoff raises TypeError.
    """
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.tz_localize(None)


def _drop_incomplete_bar(
    df: pd.DataFrame,
    rule_minutes: int,
    *,
    last_5m_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Keep only fully closed HTF bars relative to the last closed 5m open time.

    A HTF bar starting at ``Date`` is closed when ``Date + rule_minutes`` is at
    or before the end of the last 5m candle (``last_5m_ts + 5m``).
    """
    if df.empty:
        return df
    last_5m_end = pd.Timestamp(last_5m_ts) + pd.Timedelta(minutes=5)
    closed_mask = df["Date"] + pd.Timedelta(minutes=rule_minutes) <= last_5m_end
    return df.loc[closed_mask].copy()


def aggregate_ohlcv(base_5m: pd.DataFrame, timeframe: Timeframe) -> pd.DataFrame:
    """Aggregate 5m OHLCV into a higher timeframe using only closed bars.

    Parameters
    ----------
    base_5m:
        Cleaned 5m frame with Date/Open/High/Low/Close/Volume.
    timeframe:
        Target TF. ``Timeframe.M5`` returns a copy of the input.
    """
    if timeframe == Timeframe.M5:
        return base_5m.copy()

    if timeframe not in _RESAMPLE_RULE:
        raise ValueError(f"Unsupported aggregation target: {timeframe}")

    if base_5m is None or base_5m.empty:
        return pd.DataFrame(columns=["Date", *OHLCV_COLS])

    df = base_5m.copy()
    df["Date"] = _to_naive_utc(df["Date"])
    df = df.dropna(subset=["Date"]).sort_values("Date")
    last_5m_ts = df["Date"].iloc[-1]
    df = df.set_index("Date")

    rule = _RESAMPLE_RULE[timeframe]
    agg = (
        df.resample(rule, label="left", closed="left")
        .agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
            }
        )
        .dropna(subset=["Open", "Close"])
    )
    out = agg.reset_index()
    out = _drop_incomplete_bar(
        out, TF_MINUTES[timeframe], last_5m_ts=last_5m_ts
    )
    return out.reset_index(drop=True)


def load_base_ohlcv_5m(
    symbol: str,
    curr_date: str,
    *,
    lookback_days: int = _DEFAULT_5M_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Fetch and cache **5m** OHLCV only. Higher TFs must use ``aggregate_ohlcv``."""
    canonical = normalize_symbol(symbol)
    safe_symbol = safe_ticker_component(canonical)
    config = get_config()
    curr_date_dt = pd.to_datetime(curr_date)

    # Include the full curr_date day; filter look-ahead below.
    end_dt = curr_date_dt.normalize() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=max(1, int(lookback_days)))
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    os.makedirs(config["data_cache_dir"], exist_ok=True)
    data_file = os.path.join(
        config["data_cache_dir"],
        f"{safe_symbol}-YFin-5m-{start_str}-{end_str}.csv",
    )

    data: pd.DataFrame | None = None
    if os.path.exists(data_file):
        cached = pd.read_csv(data_file, on_bad_lines="skip", encoding="utf-8")
        if not cached.empty and "Close" in cached.columns:
            data = cached

    if data is None:
        logger.info("Fetching 5m OHLCV for %s (%s → %s)", canonical, start_str, end_str)
        downloaded = yf_retry(
            lambda: yf.download(
                canonical,
                start=start_str,
                end=end_str,
                interval="5m",
                multi_level_index=False,
                progress=False,
                auto_adjust=True,
            )
        )
        downloaded = _ensure_date_column(downloaded.reset_index())
        if downloaded.empty or "Close" not in downloaded.columns:
            raise NoMarketDataError(
                symbol, canonical, "Yahoo Finance returned no 5m rows"
            )
        downloaded.to_csv(data_file, index=False, encoding="utf-8")
        data = downloaded

    data = _clean_dataframe(data)
    data["Date"] = _to_naive_utc(data["Date"])
    data = data.dropna(subset=["Date"])
    # No look-ahead: keep bars whose timestamp is on/before end of curr_date.
    # Cutoff is tz-naive (calendar date in UTC), matching stripped bar times.
    cutoff = curr_date_dt.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    data = data[data["Date"] <= cutoff]

    # Intraday stale guard: allow up to lookback window; reuse daily stale check
    # with a wider allowance for weekends/holidays.
    _assert_ohlcv_not_stale(
        data, curr_date, symbol, canonical, max_stale_days=max(10, lookback_days)
    )
    if data.empty:
        raise NoMarketDataError(symbol, canonical, "No 5m rows on/before curr_date")
    return data.reset_index(drop=True)


def load_mtf_ohlcv(
    symbol: str,
    curr_date: str,
    *,
    lookback_days: int = _DEFAULT_5M_LOOKBACK_DAYS,
) -> dict[Timeframe, pd.DataFrame]:
    """Load 5m once, then derive 15m / 1h / 4h / 1d. Never fetches higher TFs."""
    base = load_base_ohlcv_5m(symbol, curr_date, lookback_days=lookback_days)
    frames: dict[Timeframe, pd.DataFrame] = {Timeframe.M5: base}
    for tf in DERIVED_TIMEFRAMES:
        frames[tf] = aggregate_ohlcv(base, tf)
    return frames


def last_candle_time(df: pd.DataFrame) -> str | None:
    if df is None or df.empty or "Date" not in df.columns:
        return None
    ts = pd.to_datetime(df["Date"].iloc[-1], errors="coerce")
    if pd.isna(ts):
        return None
    return ts.isoformat()
