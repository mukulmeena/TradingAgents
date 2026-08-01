"""Market Data Service — Binance 5m WebSocket closes → same HTF event logic.

Flow:
1. Bootstrap closed 5m history via Binance REST (no events).
2. Subscribe to ``@kline_5m`` WebSocket.
3. On closed 5m candle only: append bar, emit 5m + derived TF closes
   (15m / 1h / 4h / 1d) using the same aggregation rules as before.

Yahoo CSV cache is not used on the live path.
"""

from __future__ import annotations

import logging
from typing import Callable

import pandas as pd

from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.binance_feed import (
    BinanceKlineWebSocket,
    fetch_klines_5m,
    to_binance_symbol,
)
from tradingagents.live.runtime.bus import EventBus
from tradingagents.live.runtime.console import console
from tradingagents.live.runtime.events import CandleCloseEvent
from tradingagents.quant.data import aggregate_ohlcv, last_candle_time
from tradingagents.quant.types import DERIVED_TIMEFRAMES, TF_MINUTES, Timeframe

logger = logging.getLogger(__name__)

_MAX_BARS_5M = 3000


def _bar_just_closed(
    prev_ts: str | None,
    new_ts: str | None,
) -> bool:
    return bool(new_ts) and new_ts != prev_ts


def _derived_closed_on_5m(candle_time: pd.Timestamp, timeframe: Timeframe) -> bool:
    """True when this 5m bar is the last bar of a higher-TF candle."""
    minutes = TF_MINUTES[timeframe]
    total_mins = candle_time.hour * 60 + candle_time.minute + 5
    return total_mins % minutes == 0


class MarketDataService:
    """Live 5m feed from Binance WebSocket; HTFs derived from 5m only."""

    def __init__(
        self,
        assets: dict[str, AssetRuntime],
        bus: EventBus,
        *,
        poll_seconds: float = 15.0,
        lookback_days: int = 59,
        trade_date_fn: Callable[[], str] | None = None,
        history_limit: int = 1000,
    ):
        self.assets = assets
        self.bus = bus
        # Kept for CLI/engine compatibility; WS is event-driven (no poll loop).
        self.poll_seconds = poll_seconds
        self.lookback_days = lookback_days
        self.history_limit = history_limit
        self.trade_date_fn = trade_date_fn
        self._ws: BinanceKlineWebSocket | None = None
        self._symbol_map: dict[str, str] = {}

        for asset, runtime in assets.items():
            try:
                self._symbol_map[runtime.asset] = to_binance_symbol(runtime.asset)
            except ValueError as exc:
                raise ValueError(
                    f"Live Binance feed cannot trade {asset}: {exc}"
                ) from exc

    def start(self) -> None:
        if self._ws is not None:
            return
        self.bootstrap_history(emit_events=False)
        self._ws = BinanceKlineWebSocket(
            self._symbol_map,
            on_closed_bar=self._on_closed_5m_bar,
        )
        self._ws.start()
        logger.debug("MarketDataService started symbols=%s", self._symbol_map)

    def stop(self) -> None:
        if self._ws is not None:
            self._ws.stop()
            self._ws = None
        logger.info("MarketDataService stopped")

    def bootstrap_history(self, *, emit_events: bool = False) -> None:
        """Seed ``runtime.bars_5m`` from Binance REST. Default: no candle events."""
        for asset, runtime in list(self.assets.items()):
            try:
                bars = fetch_klines_5m(runtime.asset, limit=self.history_limit)
            except Exception:  # noqa: BLE001
                logger.exception("Binance REST bootstrap failed for %s", asset)
                continue
            if bars.empty:
                logger.warning("No Binance 5m history for %s", asset)
                continue
            with runtime.lock:
                runtime.bars_5m = bars
                # Mark current last bars as already seen so startup does not
                # burst-fire every TF as "new closes".
                runtime.last_candle_times[Timeframe.M5.value] = (
                    last_candle_time(bars) or ""
                )
                for tf in DERIVED_TIMEFRAMES:
                    agg = aggregate_ohlcv(bars, tf)
                    runtime.last_candle_times[tf.value] = last_candle_time(agg) or ""
            logger.debug(
                "Bootstrapped %s with %d Binance 5m bars (last=%s)",
                runtime.asset,
                len(bars),
                runtime.last_candle_times.get(Timeframe.M5.value),
            )
            console(
                f"Ready {runtime.asset}: {len(bars)} historical 5m bars"
            )
            if emit_events:
                self._emit_closes_from_bars(runtime, bars)

    def poll_once(self) -> list[CandleCloseEvent]:
        """Debug/sync: REST refresh; emit only if the last 5m bar advanced."""
        emitted: list[CandleCloseEvent] = []
        for asset, runtime in list(self.assets.items()):
            try:
                bars = fetch_klines_5m(runtime.asset, limit=self.history_limit)
                if bars.empty:
                    continue
                with runtime.lock:
                    prev = runtime.last_candle_times.get(Timeframe.M5.value)
                    new_ts = last_candle_time(bars)
                    runtime.bars_5m = bars
                    if not _bar_just_closed(prev, new_ts):
                        # First seed without prior state
                        if not prev:
                            runtime.last_candle_times[Timeframe.M5.value] = new_ts or ""
                            for tf in DERIVED_TIMEFRAMES:
                                agg = aggregate_ohlcv(bars, tf)
                                runtime.last_candle_times[tf.value] = (
                                    last_candle_time(agg) or ""
                                )
                        continue
                emitted.extend(self._emit_closes_from_bars(runtime, bars))
            except Exception:  # noqa: BLE001
                logger.exception("Binance REST poll_once failed for %s", asset)
        return emitted

    def _on_closed_5m_bar(self, asset: str, row: pd.Series) -> None:
        runtime = self.assets.get(asset.upper()) or self.assets.get(asset)
        if runtime is None:
            # Try match by runtime.asset
            for key, rt in self.assets.items():
                if rt.asset.upper() == asset.upper():
                    runtime = rt
                    break
        if runtime is None:
            logger.warning("Closed bar for unknown asset %s", asset)
            return

        with runtime.lock:
            bars = runtime.bars_5m
            if bars is None or bars.empty:
                bars = pd.DataFrame([row])
            else:
                # Replace same open-time bar if present; else append
                mask = bars["Date"] == row["Date"]
                if mask.any():
                    bars = bars.loc[~mask].copy()
                bars = pd.concat([bars, pd.DataFrame([row])], ignore_index=True)
                bars = bars.sort_values("Date").reset_index(drop=True)
                if len(bars) > _MAX_BARS_5M:
                    bars = bars.iloc[-_MAX_BARS_5M:].reset_index(drop=True)
            runtime.bars_5m = bars
            bars_copy = bars.copy()

        events = self._emit_closes_from_bars(runtime, bars_copy)
        if events:
            console(
                f"CLOSED {runtime.asset} 5m @ {row['Date']} "
                f"C={float(row['Close']):.2f} events={[e.timeframe.value for e in events]}"
            )

    def _emit_closes_from_bars(
        self,
        runtime: AssetRuntime,
        bars: pd.DataFrame,
    ) -> list[CandleCloseEvent]:
        """Same emit logic as the previous poll path (5m + derived TFs)."""
        with runtime.lock:
            new_5m_ts = last_candle_time(bars)
            prev_5m_ts = runtime.last_candle_times.get(Timeframe.M5.value)
            events: list[CandleCloseEvent] = []

            if not _bar_just_closed(prev_5m_ts, new_5m_ts):
                return []

            close_price = float(bars["Close"].iloc[-1])
            candle_ts = pd.to_datetime(bars["Date"].iloc[-1])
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
                # Aggregation already drops incomplete HTF bars. When the last
                # closed HTF timestamp advances, emit — do not require the
                # 5m-boundary helper (that check previously swallowed late
                # detections caused by incomplete-bar bugs).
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
                "Candle closes for %s: %s",
                runtime.asset,
                [e.timeframe.value for e in events],
            )
            return events
