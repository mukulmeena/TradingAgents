"""Position Management Service — every 5m close; never generates setups."""

from __future__ import annotations

import logging
from typing import Any

from tradingagents.live.config import (
    MAX_HOLD_BARS_5M,
    PARTIAL_EXIT_FRACTION,
    PARTIAL_EXIT_RR,
    TRAIL_ATR_MULTIPLIER,
)
from tradingagents.live.runtime.asset_state import AssetRuntime, OpenPosition
from tradingagents.live.runtime.console import console
from tradingagents.live.runtime.events import CandleCloseEvent
from tradingagents.quant.features.engine import FeatureEngine
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.types import Timeframe

logger = logging.getLogger(__name__)


class PositionManagementService:
    def __init__(
        self,
        assets: dict[str, AssetRuntime],
        *,
        params: ParameterManager | None = None,
        feature_engine: FeatureEngine | None = None,
        trail_atr_mult: float = TRAIL_ATR_MULTIPLIER,
        partial_rr: float = PARTIAL_EXIT_RR,
        partial_fraction: float = PARTIAL_EXIT_FRACTION,
        max_hold_bars: int = MAX_HOLD_BARS_5M,
    ):
        self.assets = assets
        self.params = params or ParameterManager()
        self.features = feature_engine or FeatureEngine()
        self.trail_atr_mult = trail_atr_mult
        self.partial_rr = partial_rr
        self.partial_fraction = partial_fraction
        self.max_hold_bars = max_hold_bars

    def on_candle_close(self, event: CandleCloseEvent) -> None:
        if event.timeframe != Timeframe.M5:
            return
        runtime = self.assets.get(event.asset.upper())
        if runtime is None:
            return
        self.manage(runtime, event.close_price)

    def manage(self, runtime: AssetRuntime, price: float) -> list[dict[str, Any]]:
        """Update stops / exits for open positions. Returns close events."""
        closed_events: list[dict[str, Any]] = []
        with runtime.lock:
            if not runtime.positions:
                return closed_events

            params = self.params.load(runtime.asset_class)
            atr = 0.0
            feat = runtime.get_features(Timeframe.M5)
            if feat is None and runtime.bars_5m is not None:
                feat = self.features.compute(runtime.bars_5m, Timeframe.M5, params)
                runtime.set_features(Timeframe.M5, feat)
            if feat is not None:
                atr = feat.get("atr")

            still_open: list[OpenPosition] = []
            for pos in runtime.positions:
                pos.bars_held_5m += 1
                action = self._evaluate(pos, price, atr)
                if action is None:
                    still_open.append(pos)
                    continue
                kind, exit_price, pnl = action
                runtime.stats.record(pnl)
                row = {
                    "event": kind,
                    "position_id": pos.position_id,
                    "exit": exit_price,
                    "pnl": pnl,
                    "bars_held": pos.bars_held_5m,
                }
                runtime.journal.append(row)
                closed_events.append(row)
                console(
                    f"Position {kind.upper()} {runtime.asset} "
                    f"id={pos.position_id} pnl={pnl:.4f}"
                )
                if kind == "partial_exit":
                    pos.size *= 1.0 - self.partial_fraction
                    pos.partial_taken = True
                    still_open.append(pos)
            runtime.positions = still_open
        return closed_events

    def _evaluate(
        self, pos: OpenPosition, price: float, atr: float
    ) -> tuple[str, float, float] | None:
        long = pos.direction.lower() == "long"

        # Trailing stop update (does not close by itself unless hit next)
        if atr > 0:
            if long:
                trail = price - self.trail_atr_mult * atr
                if pos.trailing_stop is None or trail > pos.trailing_stop:
                    pos.trailing_stop = trail
                effective_stop = max(pos.stop_loss, pos.trailing_stop or pos.stop_loss)
            else:
                trail = price + self.trail_atr_mult * atr
                if pos.trailing_stop is None or trail < pos.trailing_stop:
                    pos.trailing_stop = trail
                effective_stop = min(pos.stop_loss, pos.trailing_stop or pos.stop_loss)
        else:
            effective_stop = pos.stop_loss

        # Stop / trail hit
        if long and price <= effective_stop:
            pnl = (effective_stop - pos.entry) * pos.size
            return ("stop_hit", effective_stop, pnl)
        if not long and price >= effective_stop:
            pnl = (pos.entry - effective_stop) * pos.size
            return ("stop_hit", effective_stop, pnl)

        # Take profit
        if long and price >= pos.take_profit:
            pnl = (pos.take_profit - pos.entry) * pos.size
            return ("take_profit", pos.take_profit, pnl)
        if not long and price <= pos.take_profit:
            pnl = (pos.entry - pos.take_profit) * pos.size
            return ("take_profit", pos.take_profit, pnl)

        # Partial exit at RR threshold
        risk = abs(pos.entry - pos.stop_loss) or 1e-9
        reward = (price - pos.entry) if long else (pos.entry - price)
        rr = reward / risk
        if not pos.partial_taken and rr >= self.partial_rr:
            partial_size = pos.size * self.partial_fraction
            pnl = reward * partial_size
            return ("partial_exit", price, pnl)

        # Time-based exit
        if pos.bars_held_5m >= self.max_hold_bars:
            pnl = ((price - pos.entry) if long else (pos.entry - price)) * pos.size
            return ("time_exit", price, pnl)

        return None
