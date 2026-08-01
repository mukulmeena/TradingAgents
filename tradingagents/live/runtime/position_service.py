"""Position Management Service — every 5m close; never generates setups."""

from __future__ import annotations

import logging
from typing import Any

from tradingagents.ledger.schema import pnl_in_r, utc_now_iso
from tradingagents.ledger.writer import TradeLedger
from tradingagents.live.config import (
    BREAKEVEN_MFE_R,
    MAX_HOLD_BARS_5M,
    PARTIAL_EXIT_FRACTION,
    PARTIAL_EXIT_RR,
    TRAIL_ACTIVATE_MFE_R,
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
        trail_activate_mfe_r: float = TRAIL_ACTIVATE_MFE_R,
        breakeven_mfe_r: float = BREAKEVEN_MFE_R,
        ledger: TradeLedger | None = None,
        ledger_index: Any | None = None,
        breakers: Any | None = None,
        equity_account: Any | None = None,
        fee_model: Any | None = None,
    ):
        self.assets = assets
        self.params = params or ParameterManager()
        self.features = feature_engine or FeatureEngine()
        self.trail_atr_mult = trail_atr_mult
        self.partial_rr = partial_rr
        self.partial_fraction = partial_fraction
        self.max_hold_bars = max_hold_bars
        self.trail_activate_mfe_r = float(trail_activate_mfe_r)
        self.breakeven_mfe_r = float(breakeven_mfe_r)
        self.ledger = ledger
        self.ledger_index = ledger_index
        self.breakers = breakers
        # Optional object with .equity_usd (e.g. SignalGenerationService)
        self.equity_account = equity_account
        # Optional FeeModel — exit fills get slippage; fees deducted from pnl
        self.fee_model = fee_model
        # Optional ExecutionService — mirrors closes to a real venue (testnet)
        self.execution: Any | None = None

    def on_candle_close(self, event: CandleCloseEvent) -> None:
        if event.timeframe != Timeframe.M5:
            return
        runtime = self.assets.get(event.asset.upper())
        if runtime is None:
            return
        self.manage(runtime, event.close_price)

    def manage(
        self,
        runtime: AssetRuntime,
        price: float,
        *,
        as_of: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Update stops / exits for open positions. Returns close events."""
        closed_events: list[dict[str, Any]] = []
        with runtime.lock:
            if not runtime.positions:
                return closed_events

            params = self.params.load(runtime.asset_class, symbol=runtime.asset)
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
                long = pos.direction.lower() == "long"
                # Incremental MAE / MFE in R units (using close)
                r_now = pnl_in_r(pos.entry, pos.stop_loss, price, long=long)
                if r_now < 0:
                    pos.mae_r = max(pos.mae_r, abs(r_now))
                else:
                    pos.mfe_r = max(pos.mfe_r, r_now)

                action = self._evaluate(pos, price, atr)
                if action is None:
                    still_open.append(pos)
                    continue
                kind, exit_price, pnl = action
                exit_price, pnl, fees_usd = self._apply_costs(
                    pos, kind, exit_price, pnl, long=long
                )
                runtime.stats.record(pnl)
                row = {
                    "event": kind,
                    "position_id": pos.position_id,
                    "signal_id": pos.extras.get("signal_id"),
                    "exit": exit_price,
                    "pnl": pnl,
                    "pnl_r": pnl_in_r(pos.entry, pos.stop_loss, exit_price, long=long),
                    "mae_r": pos.mae_r,
                    "mfe_r": pos.mfe_r,
                    "bars_held": pos.bars_held_5m,
                    "equity_before": pos.extras.get("equity_before"),
                    "base_risk_pct": pos.extras.get("base_risk_pct"),
                    "size": float(pos.size),
                    "entry": float(pos.entry),
                    "stop_loss": float(pos.stop_loss),
                    "effective_risk_dollars": pos.extras.get("effective_risk_dollars"),
                    "fees_usd": fees_usd,
                }
                runtime.journal.append(row)
                closed_events.append(row)
                if self.execution is not None:
                    closed_size = (
                        pos.size * self.partial_fraction
                        if kind == "partial_exit"
                        else pos.size
                    )
                    try:
                        self.execution.submit_close(pos, exit_price, closed_size)
                    except Exception:  # noqa: BLE001 — mirror never blocks
                        logger.exception("execution submit_close failed")
                console(
                    f"Position {kind.upper()} {runtime.asset} "
                    f"id={pos.position_id} pnl={pnl:.4f} pnl_r={row['pnl_r']:.3f}"
                )
                if kind == "partial_exit":
                    pos.size *= 1.0 - self.partial_fraction
                    pos.partial_taken = True
                    still_open.append(pos)
                    if self.equity_account is not None:
                        self._apply_equity_pnl(float(pnl))
                else:
                    if self.equity_account is not None:
                        self._apply_equity_pnl(float(pnl))
                    self._write_ledger_outcome(
                        pos, kind, exit_price, long=long, as_of=as_of
                    )
            runtime.positions = still_open
        return closed_events

    def _apply_costs(
        self,
        pos: OpenPosition,
        kind: str,
        exit_price: float,
        gross_pnl: float,
        *,
        long: bool,
    ) -> tuple[float, float, float]:
        """Apply exit slippage + round-trip taker fees to one close event.

        Returns (fill_exit_price, net_pnl_usd, fees_usd). No-op when no
        fee_model is configured (frictionless backtests stay bit-identical).
        """
        if self.fee_model is None:
            return float(exit_price), float(gross_pnl), 0.0
        fill_exit = self.fee_model.fill_price(
            exit_price, side=pos.direction, is_entry=False
        )
        closed_size = (
            pos.size * self.partial_fraction if kind == "partial_exit" else pos.size
        )
        gross = ((fill_exit - pos.entry) if long else (pos.entry - fill_exit)) * closed_size
        fees = self.fee_model.round_trip_fee_usd(
            pos.entry * closed_size, fill_exit * closed_size
        )
        return float(fill_exit), float(gross - fees), float(fees)

    def _apply_equity_pnl(self, pnl_usd: float) -> None:
        acct = self.equity_account
        if acct is None:
            return
        try:
            current = float(getattr(acct, "equity_usd", 0.0))
            setattr(acct, "equity_usd", max(0.0, current + float(pnl_usd)))
        except Exception:  # noqa: BLE001
            logger.exception("equity_account update failed")

    def _write_ledger_outcome(
        self,
        pos: OpenPosition,
        kind: str,
        exit_price: float,
        *,
        long: bool,
        as_of: Any | None = None,
    ) -> None:
        if self.ledger is None:
            return
        signal_id = pos.extras.get("signal_id")
        if not signal_id:
            return
        outcome_map = {
            "stop_hit": "SL",
            "take_profit": "TP",
            "time_exit": "TIMEOUT",
            "partial_exit": "PARTIAL",
        }
        # Trailing stop hits arrive as stop_hit; distinguish if trail was active
        outcome = outcome_map.get(kind, kind.upper())
        if kind == "stop_hit" and pos.trailing_stop is not None:
            if long and exit_price > pos.stop_loss:
                outcome = "TRAIL"
            if not long and exit_price < pos.stop_loss:
                outcome = "TRAIL"
        exit_ts = (
            as_of.isoformat()
            if as_of is not None and hasattr(as_of, "isoformat")
            else utc_now_iso()
        )
        try:
            self.ledger.update_outcome(
                str(signal_id),
                symbol=pos.asset,
                outcome=outcome,
                pnl_r=pnl_in_r(pos.entry, pos.stop_loss, exit_price, long=long),
                mae_r=pos.mae_r,
                mfe_r=pos.mfe_r,
                bars_held=pos.bars_held_5m,
                exit_ts=exit_ts,
                ts_hint=pos.opened_at or None,
            )
            pnl_r_val = pnl_in_r(pos.entry, pos.stop_loss, exit_price, long=long)
            if self.ledger_index is not None:
                try:
                    self.ledger_index.resolve_outcome(
                        str(signal_id), outcome=outcome, pnl_r=pnl_r_val
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("position index resolve failed")
            if self.breakers is not None:
                try:
                    self.breakers.record_outcome(
                        symbol=pos.asset,
                        strategy=pos.strategy_name,
                        regime=str(pos.extras.get("regime") or ""),
                        pnl_r=pnl_r_val,
                        when=as_of,
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("position breaker record failed")
        except Exception:  # noqa: BLE001
            logger.exception("ledger outcome update failed id=%s", signal_id)

    def _evaluate(
        self, pos: OpenPosition, price: float, atr: float
    ) -> tuple[str, float, float] | None:
        long = pos.direction.lower() == "long"

        # Trailing stop: only activate after MFE reaches threshold so winners
        # are not clipped in the first noise bars (Step C exit engineering).
        if atr > 0 and pos.mfe_r >= self.trail_activate_mfe_r:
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
            if pos.trailing_stop is not None:
                # Keep previously activated trail if MFE later dips
                if long:
                    effective_stop = max(pos.stop_loss, pos.trailing_stop)
                else:
                    effective_stop = min(pos.stop_loss, pos.trailing_stop)

        # Breakeven lock: once MFE clears threshold, never give back below entry.
        if self.breakeven_mfe_r > 0 and pos.mfe_r >= self.breakeven_mfe_r:
            if long:
                effective_stop = max(effective_stop, pos.entry)
            else:
                effective_stop = min(effective_stop, pos.entry)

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
