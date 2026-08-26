"""Shadow-track vetoed signals with triple-barrier virtual outcomes."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tradingagents.ledger.schema import pnl_in_r, utc_now_iso
from tradingagents.quant.types import Timeframe

if TYPE_CHECKING:
    from tradingagents.ledger.breakers import CircuitBreakers
    from tradingagents.ledger.index import LedgerIndex
    from tradingagents.ledger.writer import TradeLedger
    from tradingagents.live.runtime.events import CandleCloseEvent

logger = logging.getLogger(__name__)


@dataclass
class ShadowPosition:
    signal_id: str
    symbol: str
    direction: str  # Long / Short
    entry: float
    stop_loss: float
    take_profit: float
    opened_at: str
    max_hold_bars: int
    bars_held: int = 0
    mae_r: float = 0.0
    mfe_r: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)


class ShadowTracker:
    """Registers vetoed candidates; resolves via SL / TP / timeout on 5m closes.

    Uses the same stop / take-profit / time-exit rules as live positions, without
    trailing stops or partials (pure triple-barrier for learning labels).
    """

    def __init__(
        self,
        ledger: "TradeLedger",
        *,
        max_hold_bars: int = 96,
        ledger_index: "LedgerIndex | None" = None,
        breakers: "CircuitBreakers | None" = None,
    ) -> None:
        self.ledger = ledger
        self.max_hold_bars = max_hold_bars
        self.ledger_index = ledger_index
        self.breakers = breakers
        self._open: dict[str, list[ShadowPosition]] = {}

    def register(
        self,
        *,
        signal_id: str,
        symbol: str,
        direction: str,
        entry: float,
        stop_loss: float,
        take_profit: float,
        opened_at: str = "",
        extras: dict[str, Any] | None = None,
    ) -> None:
        key = symbol.upper()
        pos = ShadowPosition(
            signal_id=signal_id,
            symbol=key,
            direction=direction,
            entry=float(entry),
            stop_loss=float(stop_loss),
            take_profit=float(take_profit),
            opened_at=opened_at,
            max_hold_bars=self.max_hold_bars,
            extras=dict(extras or {}),
        )
        self._open.setdefault(key, []).append(pos)

    def on_candle_close(self, event: "CandleCloseEvent") -> None:
        if event.timeframe != Timeframe.M5:
            return
        self.tick(event.asset, event.close_price, count_bar=True)

    def tick_ohlc(
        self,
        symbol: str,
        open_: float,
        high: float,
        low: float,
        close: float,
        *,
        as_of: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Shared BT path: O → adverse → favorable → C; one bar credit on Close."""
        closed: list[dict[str, Any]] = []
        open_list = self._open.get(symbol.upper()) or []
        if not open_list:
            return closed
        all_short = all(p.direction.lower() == "short" for p in open_list)
        path = (open_, high, low, close) if all_short else (open_, low, high, close)
        for i, px in enumerate(path):
            closed.extend(
                self.tick(symbol, float(px), as_of=as_of, count_bar=(i == 3))
            )
            if not (self._open.get(symbol.upper()) or []):
                break
        return closed

    def tick(
        self,
        symbol: str,
        price: float,
        *,
        as_of: Any | None = None,
        count_bar: bool = True,
    ) -> list[dict[str, Any]]:
        key = symbol.upper()
        open_list = self._open.get(key) or []
        if not open_list:
            return []

        still: list[ShadowPosition] = []
        closed: list[dict[str, Any]] = []
        for pos in open_list:
            if count_bar:
                pos.bars_held += 1
            long = pos.direction.lower() == "long"
            r_now = pnl_in_r(pos.entry, pos.stop_loss, price, long=long)
            if r_now < 0:
                pos.mae_r = max(pos.mae_r, abs(r_now))
            else:
                pos.mfe_r = max(pos.mfe_r, r_now)

            outcome = self._evaluate(pos, price)
            if outcome is None:
                still.append(pos)
                continue
            kind, exit_price = outcome
            pnl_r = pnl_in_r(pos.entry, pos.stop_loss, exit_price, long=long)
            exit_ts = (
                as_of.isoformat()
                if as_of is not None and hasattr(as_of, "isoformat")
                else utc_now_iso()
            )
            try:
                self.ledger.update_outcome(
                    pos.signal_id,
                    symbol=pos.symbol,
                    outcome=kind,
                    pnl_r=pnl_r,
                    mae_r=pos.mae_r,
                    mfe_r=pos.mfe_r,
                    bars_held=pos.bars_held,
                    exit_ts=exit_ts,
                    ts_hint=pos.opened_at or None,
                )
            except Exception:  # noqa: BLE001
                logger.exception("shadow outcome write failed id=%s", pos.signal_id)
            if self.ledger_index is not None:
                try:
                    self.ledger_index.resolve_outcome(
                        pos.signal_id, outcome=kind, pnl_r=pnl_r
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("shadow index resolve failed")
            if self.breakers is not None:
                try:
                    self.breakers.record_outcome(
                        symbol=pos.symbol,
                        strategy=str(pos.extras.get("strategy") or ""),
                        regime=str(pos.extras.get("regime") or ""),
                        pnl_r=pnl_r,
                        when=as_of,
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("shadow breaker record failed")
            closed.append(
                {
                    "event": "shadow_resolved",
                    "signal_id": pos.signal_id,
                    "outcome": kind,
                    "exit": exit_price,
                    "pnl_r": pnl_r,
                    "bars_held": pos.bars_held,
                }
            )
            logger.debug(
                "Shadow %s %s → %s pnl_r=%.3f",
                pos.symbol,
                pos.signal_id[:8],
                kind,
                pnl_r,
            )
        self._open[key] = still
        return closed

    @staticmethod
    def _evaluate(pos: ShadowPosition, price: float) -> tuple[str, float] | None:
        long = pos.direction.lower() == "long"
        if long and price <= pos.stop_loss:
            return ("SL", pos.stop_loss)
        if not long and price >= pos.stop_loss:
            return ("SL", pos.stop_loss)
        if long and price >= pos.take_profit:
            return ("TP", pos.take_profit)
        if not long and price <= pos.take_profit:
            return ("TP", pos.take_profit)
        if pos.bars_held >= pos.max_hold_bars:
            return ("TIMEOUT", price)
        return None
