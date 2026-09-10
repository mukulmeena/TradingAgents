"""Position Management Service — M5 OHLC walk + optional tick trail; never generates setups."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from tradingagents.ledger.schema import pnl_in_r, utc_now_iso
from tradingagents.ledger.writer import TradeLedger
from tradingagents.live.config import (
    BREAKEVEN_MFE_R,
    MAX_HOLD_BARS_5M,
    PARTIAL_EXIT_FRACTION,
    PARTIAL_EXIT_RR,
    PROP_BREAKEVEN_MFE_R,
    PROP_TRAIL_ACTIVATE_MFE_R,
    PROP_TRAIL_ATR_MULTIPLIER,
    TRAIL_ACTIVATE_MFE_R,
    TRAIL_ATR_MULTIPLIER,
)
from tradingagents.live.runtime.asset_state import AssetRuntime, OpenPosition
from tradingagents.live.runtime.console import console
from tradingagents.live.runtime.events import CandleCloseEvent
from tradingagents.live.runtime.execution_service import _is_broker_already_flat
from tradingagents.quant.features.engine import FeatureEngine
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.types import Timeframe

logger = logging.getLogger(__name__)

# Callback: (pos, new_sl) when broker-facing stop ratchets favorably.
StopUpdateHook = Callable[[OpenPosition, float], None]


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
        self.equity_account = equity_account
        self.fee_model = fee_model
        self.execution: Any | None = None
        self.prop_risk_gate: Any | None = None
        self.prop_news_gate: Any | None = None
        self.on_stop_updated: StopUpdateHook | None = None
        # When True, M5 close walks manage_bar_ohlc (experimental). Default
        # False = close-only (authority BT parity). TrailTickService leaves this
        # False and samples ticks between closes instead.
        self.ohlc_on_m5_close: bool = False

    def _prop_exits_active(self) -> bool:
        gate = self.prop_risk_gate
        return gate is not None and bool(getattr(gate, "enabled", False))

    def _bar_close(self, runtime: AssetRuntime) -> float | None:
        bars = getattr(runtime, "bars_5m", None)
        if bars is None or getattr(bars, "empty", True):
            return None
        try:
            if "Close" in bars.columns:
                return float(bars["Close"].iloc[-1])
            return float(bars["close"].iloc[-1])
        except Exception:  # noqa: BLE001
            return None

    def _prop_mark_breach(self, as_of: Any | None) -> bool:
        gate = self.prop_risk_gate
        if gate is None or not bool(getattr(gate, "enabled", False)):
            return False
        marks: dict[str, float] = {}
        for key, rt in self.assets.items():
            px = self._bar_close(rt)
            if px is not None:
                marks[str(key).upper()] = px
        equity = float(getattr(self.equity_account, "equity_usd", 0.0) or 0.0)
        opens: list[Any] = []
        for rt in self.assets.values():
            opens.extend(list(rt.positions))
        try:
            result = gate.mark_equity_breach(
                equity_usd=equity,
                open_positions=opens,
                mark_prices=marks,
                when=as_of,
            )
        except Exception:  # noqa: BLE001
            logger.exception("prop mark-equity check failed")
            return False
        if result.action == "veto":
            console(f"PROP MARK BREACH {result.summary}")
            return True
        return False

    def _trail_activate_mfe(self) -> float:
        if self._prop_exits_active():
            return float(PROP_TRAIL_ACTIVATE_MFE_R)
        return float(self.trail_activate_mfe_r)

    def _trail_atr_mult(self) -> float:
        if self._prop_exits_active():
            return float(PROP_TRAIL_ATR_MULTIPLIER)
        return float(self.trail_atr_mult)

    def _breakeven_mfe(self) -> float:
        if self._prop_exits_active():
            return float(PROP_BREAKEVEN_MFE_R)
        return float(self.breakeven_mfe_r)

    def on_candle_close(self, event: CandleCloseEvent) -> None:
        if event.timeframe != Timeframe.M5:
            return
        runtime = self.assets.get(event.asset.upper())
        if runtime is None:
            return
        as_of = event.candle_time or None
        if self.ohlc_on_m5_close:
            bars = runtime.bars_5m
            if bars is not None and not bars.empty:
                row = bars.iloc[-1]
                try:
                    self.manage_bar_ohlc(
                        runtime,
                        open_=float(row["Open"]),
                        high=float(row["High"]),
                        low=float(row["Low"]),
                        close=float(row["Close"]),
                        as_of=as_of,
                    )
                    return
                except (KeyError, TypeError, ValueError):
                    logger.debug("OHLC walk fallback to close for %s", runtime.asset)
        self.manage(runtime, event.close_price, count_bar=True, as_of=as_of)

    def manage_bar_ohlc(
        self,
        runtime: AssetRuntime,
        open_: float,
        high: float,
        low: float,
        close: float,
        *,
        as_of: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Shared Live/BT path: intrabar SL/TP on O+extremes; trail/BE only on Close.

        Adverse-first extrema (long: L then H; short: H then L) so same-bar
        stop vs target prefers the stop. Trail/breakeven ratchets only on the
        Close sample — wick highs must not arm BE then stop out on the low.
        """
        closed: list[dict[str, Any]] = []
        positions = list(runtime.positions)
        if not positions:
            return closed
        all_short = all(p.direction.lower() == "short" for p in positions)
        if all_short:
            extremes = (open_, high, low)
        else:
            extremes = (open_, low, high)
        for px in extremes:
            closed.extend(
                self.manage(
                    runtime,
                    float(px),
                    as_of=as_of,
                    count_bar=False,
                    allow_trail_update=False,
                )
            )
            if not runtime.positions:
                return closed
        closed.extend(
            self.manage(
                runtime,
                float(close),
                as_of=as_of,
                count_bar=True,
                allow_trail_update=True,
            )
        )
        return closed

    def manage(
        self,
        runtime: AssetRuntime,
        price: float,
        *,
        as_of: Any | None = None,
        count_bar: bool = False,
        allow_trail_update: bool = True,
    ) -> list[dict[str, Any]]:
        """Update stops / exits. ``count_bar`` increments bars_held only on M5 close.

        ``allow_trail_update``: when False, evaluate SL/TP/time against price
        but do not ratchet trailing_stop / breakeven from this sample (used for
        intrabar wick checks in ``manage_bar_ohlc``).
        """
        closed_events: list[dict[str, Any]] = []
        with runtime.lock:
            if not runtime.positions:
                return closed_events

            weekend_flat = self._weekend_flat_active(as_of)
            prop_equity_flat = self._prop_mark_breach(as_of)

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
                if count_bar:
                    pos.bars_held_5m += 1
                long = pos.direction.lower() == "long"
                prev_sl = self._effective_broker_stop(pos)

                r_now = pnl_in_r(pos.entry, pos.stop_loss, price, long=long)
                if r_now < 0:
                    pos.mae_r = max(pos.mae_r, abs(r_now))
                elif allow_trail_update:
                    # Wick highs must not inflate MFE used to arm BE/trail.
                    pos.mfe_r = max(pos.mfe_r, r_now)

                broker_gone = False
                if (
                    not weekend_flat
                    and self.execution is not None
                ):
                    alive_fn = getattr(self.execution, "broker_position_alive", None)
                    if alive_fn is not None and callable(alive_fn):
                        alive = alive_fn(pos)
                        broker_gone = alive is False

                if weekend_flat:
                    pnl = ((price - pos.entry) if long else (pos.entry - price)) * pos.size
                    action = ("weekend_flat", float(price), float(pnl))
                elif prop_equity_flat:
                    pnl = ((price - pos.entry) if long else (pos.entry - price)) * pos.size
                    action = ("prop_equity_flat", float(price), float(pnl))
                elif broker_gone:
                    pnl = ((price - pos.entry) if long else (pos.entry - price)) * pos.size
                    action = ("broker_ghost_flat", float(price), float(pnl))
                else:
                    action = self._evaluate(
                        pos, price, atr, allow_trail_update=allow_trail_update
                    )
                new_sl = self._effective_broker_stop(pos)
                if (
                    action is None
                    and allow_trail_update
                    and self.on_stop_updated is not None
                    and self._stop_improved(pos, prev_sl, new_sl)
                ):
                    try:
                        self.on_stop_updated(pos, new_sl)
                    except Exception:  # noqa: BLE001
                        logger.exception("on_stop_updated failed")

                if action is None:
                    still_open.append(pos)
                    continue
                kind, exit_price, pnl = action
                exit_price, pnl, fees_usd = self._apply_costs(
                    pos, kind, exit_price, pnl, long=long
                )
                closed_size = (
                    pos.size * self.partial_fraction
                    if kind == "partial_exit"
                    else pos.size
                )
                # Broker first: never drop paper book on a failed flatten —
                # except "already flat" (broker SL/TP hit before our close).
                broker_already_flat = False
                if broker_gone:
                    broker_already_flat = True
                    drop = getattr(self.execution, "drop_ticket", None)
                    if drop is not None and callable(drop):
                        try:
                            drop(pos.position_id)
                        except Exception:  # noqa: BLE001
                            logger.exception("drop_ticket failed")
                    runtime.journal.append(
                        {
                            "event": "broker_already_flat",
                            "position_id": pos.position_id,
                            "signal_id": pos.extras.get("signal_id"),
                            "intended_exit": kind,
                            "exit": exit_price,
                            "error": "ghost: ticket not on MT5",
                            "mt5_ticket": pos.extras.get("mt5_ticket"),
                        }
                    )
                    console(
                        f"BROKER GHOST FLAT {runtime.asset} "
                        f"id={pos.position_id} — committing paper exit"
                    )
                elif self.execution is not None:
                    try:
                        closer = getattr(self.execution, "close_and_wait", None)
                        if closer is not None and callable(closer):
                            result = closer(pos, exit_price, closed_size)
                        else:
                            self.execution.submit_close(pos, exit_price, closed_size)
                            result = None
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("execution close failed")
                        result = type("R", (), {"ok": False, "error": str(exc)})()
                    if result is not None and not bool(getattr(result, "ok", False)):
                        err = str(getattr(result, "error", "") or "broker_close_failed")
                        if _is_broker_already_flat(err):
                            broker_already_flat = True
                            runtime.journal.append(
                                {
                                    "event": "broker_already_flat",
                                    "position_id": pos.position_id,
                                    "signal_id": pos.extras.get("signal_id"),
                                    "intended_exit": kind,
                                    "exit": exit_price,
                                    "error": err,
                                    "mt5_ticket": pos.extras.get("mt5_ticket"),
                                }
                            )
                            console(
                                f"BROKER ALREADY FLAT {runtime.asset} "
                                f"id={pos.position_id} kind={kind} — "
                                f"committing paper exit ({err})"
                            )
                            # Partial against a gone ticket → full sync close.
                            if kind == "partial_exit":
                                kind = "stop_hit"
                        else:
                            runtime.journal.append(
                                {
                                    "event": "broker_close_failed",
                                    "position_id": pos.position_id,
                                    "signal_id": pos.extras.get("signal_id"),
                                    "intended_exit": kind,
                                    "exit": exit_price,
                                    "error": err,
                                    "mt5_ticket": pos.extras.get("mt5_ticket"),
                                }
                            )
                            console(
                                f"BROKER CLOSE FAILED {runtime.asset} "
                                f"id={pos.position_id} kind={kind} err={err} "
                                f"— keeping paper position"
                            )
                            still_open.append(pos)
                            continue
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
                    "mt5_ticket": pos.extras.get("mt5_ticket"),
                    "broker_already_flat": broker_already_flat or None,
                }
                runtime.journal.append(row)
                closed_events.append(row)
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

    def reconcile_broker_ghosts(self) -> int:
        """Boot/live: flatten paper positions whose MT5 ticket is already gone."""
        if self.execution is None:
            return 0
        alive_fn = getattr(self.execution, "broker_position_alive", None)
        if alive_fn is None or not callable(alive_fn):
            return 0
        n = 0
        for runtime in self.assets.values():
            if not runtime.positions:
                continue
            price = None
            bars = runtime.bars_5m
            if bars is not None and not bars.empty:
                try:
                    price = float(bars.iloc[-1]["Close"])
                except (KeyError, TypeError, ValueError):
                    price = None
            if price is None or price <= 0:
                console(
                    f"MT5 reconcile skip {runtime.asset}: no mark price"
                )
                continue
            closed = self.manage(runtime, float(price), count_bar=False)
            n += sum(1 for e in closed if e.get("event") == "broker_ghost_flat")
        return n

    def _effective_broker_stop(self, pos: OpenPosition) -> float:
        """Broker SL after trail/breakeven (same rules as _evaluate)."""
        long = pos.direction.lower() == "long"
        effective = float(pos.stop_loss)
        if pos.trailing_stop is not None:
            if long:
                effective = max(effective, float(pos.trailing_stop))
            else:
                effective = min(effective, float(pos.trailing_stop))
        be = self._breakeven_mfe()
        if be > 0 and pos.mfe_r >= be:
            if long:
                effective = max(effective, float(pos.entry))
            else:
                effective = min(effective, float(pos.entry))
        return effective

    @staticmethod
    def _stop_improved(pos: OpenPosition, prev: float, new: float) -> bool:
        long = pos.direction.lower() == "long"
        if long:
            return new > prev + 1e-12
        return new < prev - 1e-12

    def _apply_costs(
        self,
        pos: OpenPosition,
        kind: str,
        exit_price: float,
        gross_pnl: float,
        *,
        long: bool,
    ) -> tuple[float, float, float]:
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
            "weekend_flat": "WEEKEND_FLAT",
            "prop_equity_flat": "PROP_EQUITY",
            "broker_ghost_flat": "BROKER_FLAT",
        }
        outcome = outcome_map.get(kind, kind.upper())
        if kind == "stop_hit" and pos.trailing_stop is not None:
            if long and exit_price > pos.stop_loss:
                outcome = "TRAIL"
            if not long and exit_price < pos.stop_loss:
                outcome = "TRAIL"
        from tradingagents.quant.time_contract import iso_utc

        exit_ts = iso_utc(as_of) if as_of is not None else utc_now_iso()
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
        self,
        pos: OpenPosition,
        price: float,
        atr: float,
        *,
        allow_trail_update: bool = True,
    ) -> tuple[str, float, float] | None:
        long = pos.direction.lower() == "long"

        activate = self._trail_activate_mfe()
        atr_mult = self._trail_atr_mult()
        if allow_trail_update and atr > 0 and pos.mfe_r >= activate:
            if long:
                trail = price - atr_mult * atr
                if pos.trailing_stop is None or trail > pos.trailing_stop:
                    pos.trailing_stop = trail
                effective_stop = max(pos.stop_loss, pos.trailing_stop or pos.stop_loss)
            else:
                trail = price + atr_mult * atr
                if pos.trailing_stop is None or trail < pos.trailing_stop:
                    pos.trailing_stop = trail
                effective_stop = min(pos.stop_loss, pos.trailing_stop or pos.stop_loss)
        else:
            effective_stop = pos.stop_loss
            if pos.trailing_stop is not None:
                if long:
                    effective_stop = max(pos.stop_loss, pos.trailing_stop)
                else:
                    effective_stop = min(pos.stop_loss, pos.trailing_stop)

        be = self._breakeven_mfe()
        if allow_trail_update and be > 0 and pos.mfe_r >= be:
            if long:
                effective_stop = max(effective_stop, pos.entry)
            else:
                effective_stop = min(effective_stop, pos.entry)
        elif be > 0 and pos.mfe_r >= be:
            # Already locked BE on a prior close sample — keep it.
            if long:
                effective_stop = max(effective_stop, pos.entry)
            else:
                effective_stop = min(effective_stop, pos.entry)

        if long and price <= effective_stop:
            pnl = (effective_stop - pos.entry) * pos.size
            return ("stop_hit", effective_stop, pnl)
        if not long and price >= effective_stop:
            pnl = (pos.entry - effective_stop) * pos.size
            return ("stop_hit", effective_stop, pnl)

        if long and price >= pos.take_profit:
            pnl = (pos.take_profit - pos.entry) * pos.size
            return ("take_profit", pos.take_profit, pnl)
        if not long and price <= pos.take_profit:
            pnl = (pos.entry - pos.take_profit) * pos.size
            return ("take_profit", pos.take_profit, pnl)

        risk = abs(pos.entry - pos.stop_loss) or 1e-9
        reward = (price - pos.entry) if long else (pos.entry - price)
        rr = reward / risk
        if not pos.partial_taken and rr >= self.partial_rr:
            if self._prop_allows_discretionary_close(pos):
                partial_size = pos.size * self.partial_fraction
                pnl = reward * partial_size
                return ("partial_exit", price, pnl)

        if pos.bars_held_5m >= self.max_hold_bars:
            if self._prop_allows_discretionary_close(pos):
                pnl = ((price - pos.entry) if long else (pos.entry - price)) * pos.size
                return ("time_exit", price, pnl)

        return None

    def _weekend_flat_active(self, when: Any | None) -> bool:
        """Prop ops: flatten Fri cutoff → Sun reopen (skips min-hold / news).

        Live path uses wall-clock UTC (candle ``as_of`` can be broker-server
        time mislabeled as UTC and flattened ~3h early). Historical ``as_of``
        (backtest bars more than 12h old) must use bar time — otherwise a
        Saturday/Sunday wall clock flattens the entire replay as WEEKEND_FLAT.
        """
        if not self._prop_exits_active():
            return False
        try:
            from datetime import datetime, timedelta, timezone

            from tradingagents.ledger.prop_weekend import in_weekend_flat_window

            check_when: Any | None = None
            if when is not None:
                ts = when
                if isinstance(ts, str):
                    ts = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                if getattr(ts, "tzinfo", None) is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                else:
                    ts = ts.astimezone(timezone.utc)
                age = datetime.now(timezone.utc) - ts
                if age > timedelta(hours=12):
                    check_when = ts
            return bool(in_weekend_flat_window(check_when))
        except Exception:  # noqa: BLE001
            logger.exception("weekend flat window check failed")
            return False

    def _prop_allows_discretionary_close(self, pos: OpenPosition) -> bool:
        gate = self.prop_risk_gate
        news = self.prop_news_gate
        if news is not None and gate is not None:
            try:
                from tradingagents.live.config import PROP_PHASE

                ok, reasons, summary = news.evaluate(
                    symbol=pos.asset,
                    phase=str(getattr(gate, "phase", PROP_PHASE)),
                )
                if not ok:
                    console(f"Position {pos.asset}: PROP news block close {summary}")
                    return False
            except Exception:  # noqa: BLE001
                logger.exception("prop news close check failed — block discretionary")
                return False
        if gate is None:
            return True
        try:
            result = gate.allow_early_close(opened_at=pos.opened_at, force=False)
            if result.hard_veto:
                console(f"Position {pos.asset}: PROP hold {result.summary}")
                return False
            return True
        except Exception:  # noqa: BLE001
            logger.exception("prop early-close check failed — block discretionary exit")
            return False
