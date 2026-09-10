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
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tradingagents.exchange.base import OrderResult
from tradingagents.ledger.schema import utc_now_iso
from tradingagents.live.config import LIVE_ROOT
from tradingagents.live.runtime.console import console

logger = logging.getLogger(__name__)

EXECUTION_LOG = LIVE_ROOT / "execution_log.jsonl"
TICKETS_PATH = LIVE_ROOT / "mt5_tickets.json"

OpenFillHook = Callable[[str, str], None]  # position_id, ticket
OpenRejectHook = Callable[[str, str, str], None]  # position_id, status, error


def _is_broker_already_flat(error: str) -> bool:
    """True when venue reports the ticket/symbol is already closed (e.g. SL)."""
    msg = (error or "").strip().lower()
    if not msg:
        return False
    needles = (
        "no position",
        "position not found",
        "position_not_found",
        "does not exist",
        "unknown position",
        "invalid ticket",
        "ticket not found",
    )
    return any(n in msg for n in needles)


@dataclass(frozen=True)
class OrderIntent:
    kind: str  # open | close | modify_sl
    symbol: str
    side: str  # BUY | SELL | "" for modify
    quantity: float
    ref_price: float  # paper fill price for slippage comparison
    position_id: str = ""
    signal_id: str = ""
    stop_loss: float | None = None
    take_profit: float | None = None
    ticket: str = ""


def _order_side(direction: str, *, closing: bool) -> str:
    is_long = direction.strip().lower() == "long"
    if closing:
        return "SELL" if is_long else "BUY"
    return "BUY" if is_long else "SELL"


class ExecutionService:
    """Async, non-blocking order mirror. Never runs in the candle loop.

    Closes that must stay in sync with the paper book use ``close_and_wait``
    (blocking on the caller thread) so a failed broker flatten cannot leave
    an orphan MT5 ticket while the journal thinks flat.
    """

    def __init__(
        self,
        adapter: Any,
        *,
        log_path: Any = EXECUTION_LOG,
        tickets_path: Any = TICKETS_PATH,
        on_open_filled: OpenFillHook | None = None,
        on_open_rejected: OpenRejectHook | None = None,
    ) -> None:
        self.adapter = adapter
        self.log_path = Path(log_path)
        self.tickets_path = Path(tickets_path)
        self.on_open_filled = on_open_filled
        self.on_open_rejected = on_open_rejected
        self._queue: queue.Queue[OrderIntent | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._worker, name="execution-service", daemon=True
        )
        self._started = False
        # position_id → MT5 position ticket (from open fill)
        self._tickets: dict[str, str] = {}
        self._tickets_lock = threading.Lock()
        self._broker_tickets: set[str] | None = None
        self._broker_tickets_ts = 0.0
        self._load_tickets()

    def start(self) -> None:
        if not self._started:
            self._thread.start()
            self._started = True

    def stop(self) -> None:
        if self._started:
            self._queue.put(None)
            self._thread.join(timeout=10.0)

    def ticket_for(self, position_id: str, *, extras: dict[str, Any] | None = None) -> str:
        """Resolve broker ticket: position extras → memory → disk map."""
        if extras:
            raw = extras.get("mt5_ticket")
            if raw is not None and str(raw).strip():
                return str(raw).strip()
        with self._tickets_lock:
            return str(self._tickets.get(str(position_id), "") or "")

    def drop_ticket(self, position_id: str) -> None:
        """Forget a broker ticket (paper already flat or ghost)."""
        with self._tickets_lock:
            gone = self._tickets.pop(str(position_id), None)
        if gone is not None:
            self._save_tickets()
            self._broker_tickets = None

    def purge_orphan_tickets(self, live_position_ids: set[str]) -> list[str]:
        """Drop map entries that are not live paper ids (stale ghosts)."""
        live = {str(i) for i in live_position_ids}
        with self._tickets_lock:
            stale = [k for k in self._tickets if k not in live]
            for key in stale:
                self._tickets.pop(key, None)
        if stale:
            self._save_tickets()
            logger.info("purged orphan mt5 tickets: %s", ",".join(stale))
        return stale

    def snapshot_broker_tickets(self, *, force: bool = False) -> set[str] | None:
        """Open MT5 tickets, cached ~2s. None = venue unknown (do not flatten)."""
        if getattr(self.adapter, "mock", False):
            return None
        if getattr(self.adapter, "name", "") != "mt5-cfd":
            return None
        getter = getattr(self.adapter, "get_positions", None)
        if getter is None or not callable(getter):
            return None
        now = time.monotonic()
        if (
            not force
            and self._broker_tickets is not None
            and (now - self._broker_tickets_ts) < 2.0
        ):
            return self._broker_tickets
        try:
            rows = getter() or []
        except Exception:  # noqa: BLE001
            logger.exception("get_positions failed")
            return None
        tickets = {str(r.get("ticket")) for r in rows if r.get("ticket") is not None}
        self._broker_tickets = tickets
        self._broker_tickets_ts = now
        return tickets

    def broker_position_alive(self, pos: Any) -> bool | None:
        """True if ticket is open at MT5. False if confirmed gone. None if unknown."""
        tickets = self.snapshot_broker_tickets()
        if tickets is None:
            return None
        pid = str(getattr(pos, "position_id", "") or "")
        extras = getattr(pos, "extras", None) or {}
        tid = self.ticket_for(pid, extras=extras)
        if not tid:
            return None  # fill not bound yet — do not treat as ghost
        return tid in tickets

    # --------------------------------------------------------------- intents
    def submit_open(self, pos: Any) -> None:
        sl = getattr(pos, "stop_loss", None)
        tp = getattr(pos, "take_profit", None)
        try:
            sl_f = float(sl) if sl is not None else None
        except (TypeError, ValueError):
            sl_f = None
        try:
            tp_f = float(tp) if tp is not None else None
        except (TypeError, ValueError):
            tp_f = None
        self._submit(
            OrderIntent(
                kind="open",
                symbol=str(pos.asset),
                side=_order_side(str(pos.direction), closing=False),
                quantity=float(pos.size),
                ref_price=float(pos.entry),
                position_id=str(pos.position_id),
                signal_id=str(pos.extras.get("signal_id") or ""),
                stop_loss=sl_f,
                take_profit=tp_f,
            )
        )

    def submit_close(self, pos: Any, exit_price: float, closed_size: float) -> None:
        """Queue an async close (fire-and-forget). Prefer ``close_and_wait``."""
        self._submit(self._close_intent(pos, exit_price, closed_size))

    def close_and_wait(
        self, pos: Any, exit_price: float, closed_size: float
    ) -> OrderResult:
        """Close on the caller thread and return the venue result.

        Used by position management so paper exits only commit after broker OK.
        """
        intent = self._close_intent(pos, exit_price, closed_size)
        try:
            result = self._execute_close(intent)
        except Exception as exc:  # noqa: BLE001
            logger.exception("close_and_wait failed: %s", intent)
            result = OrderResult(ok=False, error=str(exc))
        return self._finalize_intent(intent, result)

    def submit_modify_sl(self, pos: Any, new_sl: float) -> None:
        """Mirror trail/breakeven ratchet to broker SL (async)."""
        tp = getattr(pos, "take_profit", None)
        try:
            tp_f = float(tp) if tp is not None else None
        except (TypeError, ValueError):
            tp_f = None
        pid = str(pos.position_id)
        ticket = self.ticket_for(pid, extras=getattr(pos, "extras", None) or {})
        self._submit(
            OrderIntent(
                kind="modify_sl",
                symbol=str(pos.asset),
                side="",
                quantity=0.0,
                ref_price=float(new_sl),
                position_id=pid,
                signal_id=str(pos.extras.get("signal_id") or ""),
                stop_loss=float(new_sl),
                take_profit=tp_f,
                ticket=ticket,
            )
        )

    def _close_intent(
        self, pos: Any, exit_price: float, closed_size: float
    ) -> OrderIntent:
        pid = str(pos.position_id)
        ticket = self.ticket_for(pid, extras=getattr(pos, "extras", None) or {})
        return OrderIntent(
            kind="close",
            symbol=str(pos.asset),
            side=_order_side(str(pos.direction), closing=True),
            quantity=float(closed_size),
            ref_price=float(exit_price),
            position_id=pid,
            signal_id=str(pos.extras.get("signal_id") or ""),
            ticket=ticket,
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
        if intent.kind == "modify_sl":
            self._execute_modify_sl(intent)
            return
        if intent.kind == "close":
            result = self._execute_close(intent)
        else:
            kwargs: dict[str, Any] = {
                "side": intent.side,
                "quantity": intent.quantity,
                "order_type": "MARKET",
            }
            # MT5 / prop adapters require SL+TP on open; Binance ignores extras.
            if intent.stop_loss is not None:
                kwargs["stop_loss"] = intent.stop_loss
            if intent.take_profit is not None:
                kwargs["take_profit"] = intent.take_profit
            try:
                result = self.adapter.place_order(intent.symbol, **kwargs)
            except TypeError:
                # Older adapters without SL kwargs.
                result = self.adapter.place_order(
                    intent.symbol,
                    side=intent.side,
                    quantity=intent.quantity,
                    order_type="MARKET",
                )
        self._finalize_intent(intent, result)

    def _finalize_intent(self, intent: OrderIntent, result: Any) -> Any:
        realized_slippage_bps = None
        if (
            getattr(result, "ok", False)
            and float(getattr(result, "avg_price", 0) or 0) > 0
            and intent.ref_price > 0
        ):
            realized_slippage_bps = (
                (float(result.avg_price) - intent.ref_price)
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
            "ok": bool(getattr(result, "ok", False)),
            "status": getattr(result, "status", ""),
            "order_id": getattr(result, "order_id", ""),
            "filled_qty": getattr(result, "filled_qty", 0.0),
            "avg_price": getattr(result, "avg_price", 0.0),
            "latency_ms": round(float(getattr(result, "latency_ms", 0.0) or 0.0), 2),
            "retries": getattr(result, "retries", 0),
            "realized_slippage_bps": (
                round(realized_slippage_bps, 3)
                if realized_slippage_bps is not None
                else None
            ),
            "error": getattr(result, "error", "") or "",
            "stop_loss": intent.stop_loss,
            "take_profit": intent.take_profit,
            "ticket": intent.ticket or None,
        }
        raw = getattr(result, "raw", None) or {}
        if isinstance(raw, dict):
            for key in (
                "requested_units",
                "broker_lots",
                "contract_size",
                "post_round_risk",
                "approved_risk",
            ):
                if key in raw:
                    record[key] = raw[key]
        if intent.kind == "open" and result.ok and result.order_id:
            ticket = str(result.order_id)
            with self._tickets_lock:
                self._tickets[intent.position_id] = ticket
            self._save_tickets()
            if self.on_open_filled is not None:
                try:
                    self.on_open_filled(intent.position_id, ticket)
                except Exception:  # noqa: BLE001
                    logger.exception("on_open_filled failed")
        elif intent.kind == "open" and not bool(getattr(result, "ok", False)):
            if self.on_open_rejected is not None:
                try:
                    self.on_open_rejected(
                        str(intent.position_id or ""),
                        str(getattr(result, "status", "") or ""),
                        str(getattr(result, "error", "") or ""),
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("on_open_rejected failed")
        # Drop ticket on successful close OR broker already flat (SL/TP hit).
        if intent.kind == "close" and (
            bool(getattr(result, "ok", False))
            or _is_broker_already_flat(str(getattr(result, "error", "") or ""))
        ):
            with self._tickets_lock:
                self._tickets.pop(intent.position_id, None)
            self._save_tickets()
            if not getattr(result, "ok", False):
                record["already_flat"] = True
                record["ok"] = True
                record["status"] = record.get("status") or "ALREADY_FLAT"
                result = OrderResult(
                    ok=True,
                    order_id=str(getattr(result, "order_id", "") or ""),
                    status="ALREADY_FLAT",
                    filled_qty=float(getattr(result, "filled_qty", 0.0) or 0.0),
                    avg_price=float(getattr(result, "avg_price", 0.0) or 0.0),
                    latency_ms=float(getattr(result, "latency_ms", 0.0) or 0.0),
                    error=str(getattr(result, "error", "") or ""),
                    raw=dict(getattr(result, "raw", None) or {}),
                )
                self._broker_tickets = None
        try:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            logger.exception("execution log write failed")
        console(
            f"Exec {intent.kind.upper()} {intent.symbol} {intent.side} "
            f"qty={intent.quantity:.6f} status={record.get('status') or 'ERR'} "
            f"latency={float(getattr(result, 'latency_ms', 0) or 0):.0f}ms"
            + (
                f" slip={realized_slippage_bps:+.1f}bps"
                if realized_slippage_bps is not None
                else ""
            )
            + (
                " already_flat"
                if record.get("already_flat")
                else (
                    f" err={result.error}"
                    if not record.get("ok") and getattr(result, "error", "")
                    else ""
                )
            )
        )
        return result

    def _execute_close(self, intent: OrderIntent) -> Any:
        """Prefer ticket close (MT5); fall back to opposite market without SL."""
        ticket = intent.ticket or self.ticket_for(intent.position_id)
        closer = getattr(self.adapter, "close_position", None)
        if closer is not None and callable(closer):
            try:
                return closer(
                    intent.symbol,
                    quantity=intent.quantity,
                    side=intent.side,
                    ticket=ticket or None,
                )
            except TypeError:
                return closer(intent.symbol, quantity=intent.quantity)
        kwargs: dict[str, Any] = {
            "side": intent.side,
            "quantity": intent.quantity,
            "order_type": "MARKET",
            "closing": True,
        }
        try:
            return self.adapter.place_order(intent.symbol, **kwargs)
        except TypeError:
            return self.adapter.place_order(
                intent.symbol,
                side=intent.side,
                quantity=intent.quantity,
                order_type="MARKET",
            )

    def _execute_modify_sl(self, intent: OrderIntent) -> None:
        modify = getattr(self.adapter, "modify_position_sl_tp", None)
        if modify is None or not callable(modify):
            logger.debug("adapter has no modify_position_sl_tp — skip")
            return
        try:
            result = modify(
                intent.symbol,
                stop_loss=float(intent.stop_loss or 0.0),
                take_profit=intent.take_profit,
                ticket=intent.ticket or None,
            )
        except Exception:  # noqa: BLE001
            logger.exception("modify_position_sl_tp failed")
            return
        record = {
            "ts": utc_now_iso(),
            "venue": getattr(self.adapter, "name", "?"),
            "kind": "modify_sl",
            "symbol": intent.symbol,
            "side": "",
            "quantity": 0.0,
            "ref_price": intent.ref_price,
            "position_id": intent.position_id,
            "signal_id": intent.signal_id,
            "ok": result.ok,
            "status": result.status,
            "order_id": result.order_id,
            "filled_qty": 0.0,
            "avg_price": 0.0,
            "latency_ms": round(result.latency_ms, 2),
            "retries": getattr(result, "retries", 0),
            "realized_slippage_bps": None,
            "error": result.error,
            "stop_loss": intent.stop_loss,
            "take_profit": intent.take_profit,
            "ticket": intent.ticket or None,
        }
        if not result.ok and _is_broker_already_flat(str(result.error or "")):
            record["already_flat"] = True
            record["ok"] = True
            record["status"] = "ALREADY_FLAT"
            self.drop_ticket(intent.position_id)
            self._broker_tickets = None
        try:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            logger.exception("execution log write failed")
        console(
            f"Exec MODIFY_SL {intent.symbol} sl={intent.stop_loss} "
            f"status={record.get('status') or result.status or 'ERR'} "
            f"latency={result.latency_ms:.0f}ms"
            + (" already_flat" if record.get("already_flat") else "")
        )

    def _load_tickets(self) -> None:
        path = self.tickets_path
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                with self._tickets_lock:
                    self._tickets = {
                        str(k): str(v) for k, v in raw.items() if k and v
                    }
        except Exception:  # noqa: BLE001
            logger.exception("mt5 ticket map load failed: %s", path)

    def _save_tickets(self) -> None:
        try:
            self.tickets_path.parent.mkdir(parents=True, exist_ok=True)
            with self._tickets_lock:
                payload = dict(self._tickets)
            self.tickets_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
            )
        except OSError:
            logger.exception("mt5 ticket map save failed: %s", self.tickets_path)
