"""Execution Service — mirrors paper positions to a real venue (Phase 5).

Strictly separated from signal/ML logic: it receives already-decided
open/close intents and submits orders asynchronously on a worker thread.
The paper book stays the source of truth for PnL; this service exists to
measure real order lifecycle (latency, fills, realized slippage) on
Binance testnet before any real-money venue.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any

from tradingagents.ledger.schema import utc_now_iso
from tradingagents.live.config import LIVE_ROOT
from tradingagents.live.runtime.console import console

logger = logging.getLogger(__name__)

EXECUTION_LOG = LIVE_ROOT / "execution_log.jsonl"


@dataclass(frozen=True)
class OrderIntent:
    kind: str  # open | close
    symbol: str
    side: str  # BUY | SELL
    quantity: float
    ref_price: float  # paper fill price for slippage comparison
    position_id: str = ""
    signal_id: str = ""


def _order_side(direction: str, *, closing: bool) -> str:
    is_long = direction.strip().lower() == "long"
    if closing:
        return "SELL" if is_long else "BUY"
    return "BUY" if is_long else "SELL"


class ExecutionService:
    """Async, non-blocking order mirror. Never runs in the candle loop."""

    def __init__(self, adapter: Any, *, log_path: Any = EXECUTION_LOG) -> None:
        self.adapter = adapter
        self.log_path = log_path
        self._queue: queue.Queue[OrderIntent | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._worker, name="execution-service", daemon=True
        )
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._thread.start()
            self._started = True

    def stop(self) -> None:
        if self._started:
            self._queue.put(None)
            self._thread.join(timeout=10.0)

    # --------------------------------------------------------------- intents
    def submit_open(self, pos: Any) -> None:
        self._submit(
            OrderIntent(
                kind="open",
                symbol=str(pos.asset),
                side=_order_side(str(pos.direction), closing=False),
                quantity=float(pos.size),
                ref_price=float(pos.entry),
                position_id=str(pos.position_id),
                signal_id=str(pos.extras.get("signal_id") or ""),
            )
        )

    def submit_close(self, pos: Any, exit_price: float, closed_size: float) -> None:
        self._submit(
            OrderIntent(
                kind="close",
                symbol=str(pos.asset),
                side=_order_side(str(pos.direction), closing=True),
                quantity=float(closed_size),
                ref_price=float(exit_price),
                position_id=str(pos.position_id),
                signal_id=str(pos.extras.get("signal_id") or ""),
            )
        )

    def _submit(self, intent: OrderIntent) -> None:
        if not self._started:
            self.start()
        self._queue.put(intent)

    # ---------------------------------------------------------------- worker
    def _worker(self) -> None:
        while True:
            intent = self._queue.get()
            if intent is None:
                return
            try:
                self._execute(intent)
            except Exception:  # noqa: BLE001 — mirror must never crash the bot
                logger.exception("execution intent failed: %s", intent)

    def _execute(self, intent: OrderIntent) -> None:
        result = self.adapter.place_order(
            intent.symbol,
            side=intent.side,
            quantity=intent.quantity,
            order_type="MARKET",
        )
        realized_slippage_bps = None
        if result.ok and result.avg_price > 0 and intent.ref_price > 0:
            realized_slippage_bps = (
                (result.avg_price - intent.ref_price)
                / intent.ref_price
                * 10_000.0
            )
        record = {
            "ts": utc_now_iso(),
            "venue": getattr(self.adapter, "name", "?"),
            "kind": intent.kind,
            "symbol": intent.symbol,
            "side": intent.side,
            "quantity": intent.quantity,
            "ref_price": intent.ref_price,
            "position_id": intent.position_id,
            "signal_id": intent.signal_id,
            "ok": result.ok,
            "status": result.status,
            "order_id": result.order_id,
            "filled_qty": result.filled_qty,
            "avg_price": result.avg_price,
            "latency_ms": round(result.latency_ms, 2),
            "retries": result.retries,
            "realized_slippage_bps": (
                round(realized_slippage_bps, 3)
                if realized_slippage_bps is not None
                else None
            ),
            "error": result.error,
        }
        try:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            logger.exception("execution log write failed")
        console(
            f"Exec {intent.kind.upper()} {intent.symbol} {intent.side} "
            f"qty={intent.quantity:.6f} status={result.status or 'ERR'} "
            f"latency={result.latency_ms:.0f}ms"
            + (
                f" slip={realized_slippage_bps:+.1f}bps"
                if realized_slippage_bps is not None
                else ""
            )
        )
