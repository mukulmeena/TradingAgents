"""MT5 closed-M5 poll feed for FundedNext prop / XAUUSD soak.

Polls ``MT5ExchangeAdapter.fetch_klines_5m`` on an interval, drops the
forming bar, and emits the same ``CandleCloseEvent`` contract as the Binance
WebSocket path. Not for use inside the candle decision hot path beyond the
poll thread — adapters may block on terminal I/O.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

import pandas as pd

from tradingagents.exchange.mt5 import MT5ExchangeAdapter, to_mt5_symbol
from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.bus import EventBus
from tradingagents.live.runtime.console import console
from tradingagents.live.runtime.events import CandleCloseEvent
from tradingagents.live.runtime.market_data_service import (
    _MAX_BARS_5M,
    _bar_just_closed,
)
from tradingagents.quant.data import aggregate_ohlcv, last_candle_time
from tradingagents.quant.types import DERIVED_TIMEFRAMES, Timeframe

logger = logging.getLogger(__name__)

DEFAULT_MT5_POLL_SECONDS = 20.0


def _normalize_dates_naive_utc(bars: pd.DataFrame) -> pd.DataFrame:
    """Match Binance feed: Date is timezone-naive UTC."""
    if bars.empty or "Date" not in bars.columns:
        return bars
    out = bars.copy()
    dates = pd.to_datetime(out["Date"], utc=True)
    out["Date"] = dates.dt.tz_localize(None)
    return out


def drop_incomplete_m5(bars: pd.DataFrame) -> pd.DataFrame:
    """Drop the last bar when it has not closed yet (MT5 includes forming)."""
    if bars is None or bars.empty:
        return bars
    df = bars.sort_values("Date").reset_index(drop=True)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    last = pd.to_datetime(df["Date"].iloc[-1])
    if getattr(last, "tzinfo", None) is not None:
        last = last.tz_convert("UTC").tz_localize(None)
    if last + pd.Timedelta(minutes=5) > now:
        return df.iloc[:-1].reset_index(drop=True)
    return df


class Mt5MarketDataService:
    """Poll closed MT5 M5 bars; emit 5m + derived TF closes."""

    def __init__(
        self,
        assets: dict[str, AssetRuntime],
        bus: EventBus,
        *,
        adapter: MT5ExchangeAdapter | None = None,
        poll_seconds: float = DEFAULT_MT5_POLL_SECONDS,
        history_limit: int = 1000,
        trade_date_fn: Callable[[], str] | None = None,
        own_adapter: bool | None = None,
    ):
        self.assets = assets
        self.bus = bus
        self.poll_seconds = float(poll_seconds)
        self.history_limit = int(history_limit)
        self.trade_date_fn = trade_date_fn
        self.adapter = adapter or MT5ExchangeAdapter(mock=False)
        self._owns_adapter = (
            bool(own_adapter) if own_adapter is not None else adapter is None
        )
        self._symbol_map: dict[str, str] = {
            runtime.asset: to_mt5_symbol(runtime.asset)
            for runtime in assets.values()
        }
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        if not self.adapter.connect():
            raise RuntimeError(
                "MT5 connect failed — open the FundedNext terminal "
                "(FNmarketsMU-Server) and confirm login before starting the bot"
            )
        self.bootstrap_history(emit_events=False)
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="mt5-m5-feed",
            daemon=True,
        )
        self._thread.start()
        self._started = True
        logger.debug("Mt5MarketDataService started symbols=%s", self._symbol_map)
        console(
            f"MT5 M5 poll feed started ({self.poll_seconds:.0f}s) "
            f"symbols={self._symbol_map}"
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(5.0, self.poll_seconds + 2.0))
        self._thread = None
        self._started = False
        if self._owns_adapter:
            shutdown = getattr(self.adapter, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:  # noqa: BLE001
                    logger.exception("MT5 adapter shutdown failed")
        logger.info("Mt5MarketDataService stopped")

    def bootstrap_history(self, *, emit_events: bool = False) -> None:
        for asset, runtime in list(self.assets.items()):
            try:
                bars = self._fetch_closed(runtime.asset)
            except Exception:  # noqa: BLE001
                logger.exception("MT5 bootstrap failed for %s", asset)
                continue
            if bars.empty:
                logger.warning(
                    "No MT5 5m history for %s (%s)",
                    runtime.asset,
                    self._symbol_map.get(runtime.asset),
                )
                continue
            with runtime.lock:
                runtime.bars_5m = bars
                runtime.last_candle_times[Timeframe.M5.value] = (
                    last_candle_time(bars) or ""
                )
                for tf in DERIVED_TIMEFRAMES:
                    agg = aggregate_ohlcv(bars, tf)
                    runtime.last_candle_times[tf.value] = last_candle_time(agg) or ""
            console(
                f"Ready {runtime.asset}: {len(bars)} historical MT5 5m bars "
                f"({self._symbol_map.get(runtime.asset)})"
            )
            if emit_events:
                self._emit_closes_from_bars(runtime, bars)

    def poll_once(self) -> list[CandleCloseEvent]:
        """One REST/terminal refresh; emit only if last closed M5 advanced."""
        emitted: list[CandleCloseEvent] = []
        for asset, runtime in list(self.assets.items()):
            try:
                bars = self._fetch_closed(runtime.asset)
                if bars.empty:
                    continue
                with runtime.lock:
                    prev = runtime.last_candle_times.get(Timeframe.M5.value)
                    new_ts = last_candle_time(bars)
                    runtime.bars_5m = bars
                    if not _bar_just_closed(prev, new_ts):
                        if not prev:
                            runtime.last_candle_times[Timeframe.M5.value] = new_ts or ""
                            for tf in DERIVED_TIMEFRAMES:
                                agg = aggregate_ohlcv(bars, tf)
                                runtime.last_candle_times[tf.value] = (
                                    last_candle_time(agg) or ""
                                )
                        continue
                events = self._emit_closes_from_bars(runtime, bars)
                emitted.extend(events)
                if events:
                    last = bars.iloc[-1]
                    console(
                        f"CLOSED {runtime.asset} 5m @ {last['Date']} "
                        f"C={float(last['Close']):.2f} "
                        f"events={[e.timeframe.value for e in events]}"
                    )
            except Exception:  # noqa: BLE001
                logger.exception("MT5 poll_once failed for %s", asset)
        return emitted

    def _fetch_closed(self, symbol: str) -> pd.DataFrame:
        raw = self.adapter.fetch_klines_5m(symbol, limit=self.history_limit)
        if raw is None or raw.empty:
            return raw if raw is not None else pd.DataFrame()
        bars = _normalize_dates_naive_utc(raw)
        bars = drop_incomplete_m5(bars)
        if len(bars) > _MAX_BARS_5M:
            bars = bars.iloc[-_MAX_BARS_5M:].reset_index(drop=True)
        return bars

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            try:
                self.poll_once()
            except Exception:  # noqa: BLE001
                logger.exception("MT5 poll loop error")

    def _emit_closes_from_bars(
        self,
        runtime: AssetRuntime,
        bars: pd.DataFrame,
    ) -> list[CandleCloseEvent]:
        with runtime.lock:
            new_5m_ts = last_candle_time(bars)
            prev_5m_ts = runtime.last_candle_times.get(Timeframe.M5.value)
            events: list[CandleCloseEvent] = []

            if not _bar_just_closed(prev_5m_ts, new_5m_ts):
                return []

            close_price = float(bars["Close"].iloc[-1])
            runtime.last_candle_times[Timeframe.M5.value] = new_5m_ts or ""

            ev_5m = CandleCloseEvent(
                asset=runtime.asset,
                timeframe=Timeframe.M5,
                candle_time=new_5m_ts or "",
                close_price=close_price,
            )
            events.append(ev_5m)
            self.bus.publish(ev_5m)

            for tf in DERIVED_TIMEFRAMES:
                agg = aggregate_ohlcv(bars, tf)
                new_ts = last_candle_time(agg)
                prev_ts = runtime.last_candle_times.get(tf.value)
                if not _bar_just_closed(prev_ts, new_ts):
                    continue
                runtime.last_candle_times[tf.value] = new_ts or ""
                close_tf = float(agg["Close"].iloc[-1]) if not agg.empty else close_price
                ev = CandleCloseEvent(
                    asset=runtime.asset,
                    timeframe=tf,
                    candle_time=new_ts or "",
                    close_price=close_tf,
                )
                events.append(ev)
                self.bus.publish(ev)

            logger.debug(
                "MT5 candle closes for %s: %s",
                runtime.asset,
                [e.timeframe.value for e in events],
            )
            return events
