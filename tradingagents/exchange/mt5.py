"""MetaTrader5 exchange adapter (FundedNext CFD path).

Requires the ``MetaTrader5`` package + a running terminal on Windows for live
use. When the package or terminal is unavailable, the adapter stays in
``mock`` mode so imports/CI do not crash — no orders are sent.

Prop rule: market opens must carry hard SL + TP (``stop_loss`` / ``take_profit``).
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.exchange.base import FeeModel, OrderResult, fee_model_for_profile
from tradingagents.quant.time_contract import series_to_naive_utc

logger = logging.getLogger(__name__)

try:
    import MetaTrader5 as mt5  # type: ignore

    _MT5_IMPORT_OK = True
except Exception:  # noqa: BLE001
    mt5 = None  # type: ignore
    _MT5_IMPORT_OK = False

# Broker/research symbols → MT5 names.
# FundedNext (FNmarketsMU-Server) uses ``*.std`` suffixes (e.g. XAUUSD.std).
_SYMBOL_MAP: dict[str, str] = {
    "XAUUSD": "XAUUSD.std",
    "XAU-USD": "XAUUSD.std",
    "XAUUSDT": "XAUUSD.std",
    "GC=F": "XAUUSD.std",
    "EURUSD": "EURUSD.std",
    "GBPUSD": "GBPUSD.std",
    "USDJPY": "USDJPY.std",
}

_OHLCV = ["Date", "Open", "High", "Low", "Close", "Volume"]


def to_mt5_symbol(symbol: str) -> str:
    key = symbol.strip().upper().replace("/", "-")
    compact = key.replace("-", "").replace("_", "")
    if key in _SYMBOL_MAP:
        return _SYMBOL_MAP[key]
    if compact in _SYMBOL_MAP:
        return _SYMBOL_MAP[compact]
    return compact


def to_cache_symbol(symbol: str) -> str:
    """Research cache key (no broker suffix). XAUUSD.std → XAUUSD."""
    key = symbol.strip().upper().replace("/", "-").replace("_", "")
    compact = key.replace("-", "")
    # Strip FundedNext / broker suffixes.
    for suf in (".STD", ".RAW", ".PRO", ".M"):
        if compact.endswith(suf):
            compact = compact[: -len(suf)]
            break
    # If input was research name already mapped, keep canonical research id.
    if compact in _SYMBOL_MAP or key in _SYMBOL_MAP:
        broker = _SYMBOL_MAP.get(key) or _SYMBOL_MAP.get(compact, compact)
        return broker.split(".")[0]
    return compact.split(".")[0]


def _lookup_mt5_position(sym: str, *, ticket: int | str | None):
    """Resolve a live MT5 position.

    A *specified* ticket that is gone is already-flat — do **not** fall back
    to another ticket on the same symbol (that closes the wrong trade).
    Empty ticket may match the first symbol position (legacy opens).
    """
    assert mt5 is not None
    if ticket is not None and str(ticket).strip():
        try:
            tid = int(ticket)
        except (TypeError, ValueError):
            return None
        found = mt5.positions_get(ticket=tid)
        return found[0] if found else None
    found = mt5.positions_get(symbol=sym)
    return found[0] if found else None


class MT5ExchangeAdapter:
    """MT5 adapter implementing ExchangeAdapter + SL-required opens."""

    name = "mt5-cfd"

    def __init__(
        self,
        *,
        terminal_path: str | None = None,
        login: int | None = None,
        password: str | None = None,
        server: str | None = None,
        fee_model: FeeModel | None = None,
        require_sl: bool = True,
        mock: bool | None = None,
    ) -> None:
        self.terminal_path = terminal_path or os.getenv("MT5_TERMINAL_PATH", "") or None
        login_env = os.getenv("MT5_LOGIN", "")
        self.login = login if login is not None else (int(login_env) if login_env.strip().isdigit() else None)
        self.password = password if password is not None else os.getenv("MT5_PASSWORD", "") or None
        self.server = server if server is not None else os.getenv("MT5_SERVER", "") or None
        self.fee_model = fee_model or fee_model_for_profile("mt5-cfd")
        self.require_sl = bool(require_sl)
        self._connected = False
        if mock is None:
            mock = not _MT5_IMPORT_OK
        self.mock = bool(mock)
        if self.mock:
            logger.info("MT5ExchangeAdapter mock mode (no terminal / package)")

    @property
    def configured(self) -> bool:
        if self.mock:
            return True
        return _MT5_IMPORT_OK

    def connect(self) -> bool:
        """Initialize terminal. Safe to call repeatedly."""
        if self.mock:
            self._connected = True
            return True
        assert mt5 is not None
        kwargs: dict[str, Any] = {}
        if self.terminal_path:
            kwargs["path"] = self.terminal_path
        if not mt5.initialize(**kwargs):
            err = mt5.last_error()
            logger.error("MT5 initialize failed: %s", err)
            self._connected = False
            return False
        if self.login and self.password and self.server:
            if not mt5.login(self.login, password=self.password, server=self.server):
                logger.error("MT5 login failed: %s", mt5.last_error())
                self._connected = False
                return False
        self._connected = True
        return True

    def shutdown(self) -> None:
        if self.mock:
            self._connected = False
            return
        if _MT5_IMPORT_OK and mt5 is not None:
            mt5.shutdown()
        self._connected = False

    def _ensure(self) -> bool:
        if self._connected:
            return True
        return self.connect()

    def autotrading_enabled(self) -> bool | None:
        """True if the terminal Algo Trading button is on.

        ``None`` if disconnected / unknown. Mock adapters report True.
        ``trade_allowed`` is the client AutoTrading toggle (retcode 10027 when off).
        """
        if self.mock:
            return True
        if not _MT5_IMPORT_OK or mt5 is None:
            return None
        if not self._ensure():
            return None
        info = mt5.terminal_info()
        if info is None:
            return None
        allowed = bool(getattr(info, "trade_allowed", False))
        api_off = bool(getattr(info, "tradeapi_disabled", False))
        return bool(allowed) and not api_off

    def _client_trade_block_reason(self) -> str | None:
        """Error string if the terminal will locally refuse ``order_send``."""
        enabled = self.autotrading_enabled()
        if enabled is not False:
            return None
        return "autotrading_disabled: AutoTrading disabled by client"

    def fetch_klines_5m(self, symbol: str, *, limit: int = 1000) -> pd.DataFrame:
        """Recent closed M5 bars as OHLCV frame (Date/Open/High/Low/Close/Volume)."""
        if not self._ensure():
            return pd.DataFrame(columns=_OHLCV)
        if self.mock:
            # Deterministic empty — callers should use export script + cache.
            return pd.DataFrame(columns=_OHLCV)

        assert mt5 is not None
        sym = to_mt5_symbol(symbol)
        if not mt5.symbol_select(sym, True):
            logger.error("MT5 symbol_select failed %s: %s", sym, mt5.last_error())
            return pd.DataFrame(columns=_OHLCV)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, int(limit))
        if rates is None:
            logger.error("MT5 copy_rates failed %s: %s", sym, mt5.last_error())
            return pd.DataFrame(columns=_OHLCV)
        return _rates_to_df(rates)

    def copy_rates_range(
        self,
        symbol: str,
        *,
        start: datetime,
        end: datetime | None = None,
        timeframe: str = "M5",
    ) -> pd.DataFrame:
        """History pull for research cache (not for live loop)."""
        if not self._ensure():
            return pd.DataFrame(columns=_OHLCV)
        if self.mock:
            return pd.DataFrame(columns=_OHLCV)
        assert mt5 is not None
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "H1": mt5.TIMEFRAME_H1,
            "D1": mt5.TIMEFRAME_D1,
        }
        tf = tf_map.get(timeframe.upper(), mt5.TIMEFRAME_M5)
        sym = to_mt5_symbol(symbol)
        mt5.symbol_select(sym, True)
        end = end or datetime.now(timezone.utc)
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        # Terminal maxbars is often 100_000; M5×365d ≈ 105k → Invalid params.
        # Pull in ~90d chunks and concat.
        chunk = timedelta(days=90)
        frames: list[pd.DataFrame] = []
        cursor = start
        while cursor < end:
            chunk_end = min(cursor + chunk, end)
            rates = mt5.copy_rates_range(sym, tf, cursor, chunk_end)
            if rates is None:
                logger.error(
                    "MT5 copy_rates_range failed %s %s→%s: %s",
                    sym,
                    cursor,
                    chunk_end,
                    mt5.last_error(),
                )
            else:
                part = _rates_to_df(rates)
                if not part.empty:
                    frames.append(part)
            cursor = chunk_end
        if not frames:
            return pd.DataFrame(columns=_OHLCV)
        out = pd.concat(frames, ignore_index=True)
        out = out.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        return out

    def place_order(
        self,
        symbol: str,
        *,
        side: str,
        quantity: float,
        order_type: str = "MARKET",
        stop_loss: float | None = None,
        take_profit: float | None = None,
        closing: bool = False,
    ) -> OrderResult:
        t0 = time.perf_counter()
        side_u = side.strip().upper()
        if side_u not in ("BUY", "SELL"):
            return OrderResult(ok=False, error=f"bad side {side!r}", latency_ms=0.0)

        try:
            sl = float(stop_loss) if stop_loss is not None else 0.0
        except (TypeError, ValueError):
            sl = 0.0
        try:
            tp = float(take_profit) if take_profit is not None else 0.0
        except (TypeError, ValueError):
            tp = 0.0
        # Protective stops are open-only. Closes must use close_position (or
        # place_order with closing=True) — never require SL/TP on flatten.
        if not closing:
            if self.require_sl and sl <= 0:
                return OrderResult(
                    ok=False,
                    error="prop_no_sl: MT5 opens require stop_loss",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if self.require_sl and tp <= 0:
                return OrderResult(
                    ok=False,
                    error="prop_no_tp: MT5 opens require take_profit",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if self.mock:
            return OrderResult(
                ok=True,
                order_id=f"mock-{int(time.time() * 1000)}",
                status="FILLED",
                filled_qty=float(quantity),
                avg_price=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw={"mock": True, "stop_loss": sl, "take_profit": tp},
            )

        if not self._ensure():
            return OrderResult(
                ok=False,
                error="mt5 not connected",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        blocked = self._client_trade_block_reason()
        if blocked:
            return OrderResult(
                ok=False,
                status="autotrading_disabled",
                error=blocked,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        assert mt5 is not None
        sym = to_mt5_symbol(symbol)
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        if info is None:
            return OrderResult(
                ok=False,
                error=f"unknown symbol {sym}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            return OrderResult(
                ok=False,
                error="no tick",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        # Paper/prop sizer returns risk units (e.g. ounces); MT5 wants lots.
        volume = _units_to_lots(float(quantity), info)
        contract = float(getattr(info, "trade_contract_size", 0.0) or 1.0)
        if contract <= 1.0:
            contract = 1.0
        order_side = mt5.ORDER_TYPE_BUY if side_u == "BUY" else mt5.ORDER_TYPE_SELL
        price = float(tick.ask if side_u == "BUY" else tick.bid)
        size_meta = {
            "requested_units": float(quantity),
            "broker_lots": float(volume),
            "contract_size": contract,
            "post_round_risk": None,
        }
        if volume <= 0:
            return OrderResult(
                ok=False,
                error=f"volume_rounded_to_zero qty={quantity}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw=size_meta,
            )
        if not closing and sl > 0:
            from tradingagents.live.config import PROP_MAX_RISK_DOLLARS_HARD

            approved = abs(float(quantity) * (float(price) - float(sl)))
            post = _broker_risk_usd(
                lots=volume, contract=contract, entry=price, stop=sl
            )
            size_meta["post_round_risk"] = round(post, 4)
            size_meta["approved_risk"] = round(approved, 4)
            cap = min(approved, float(PROP_MAX_RISK_DOLLARS_HARD))
            if post > cap + 0.01:
                return OrderResult(
                    ok=False,
                    error=(
                        f"broker_risk_exceeds_budget post={post:.2f} "
                        f"approved={approved:.2f} cap={cap:.2f}"
                    ),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    raw=size_meta,
                )
        request: dict[str, Any] = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": float(volume),
            "type": order_side,
            "price": price,
            "deviation": 20,
            "magic": 260803,
            "comment": "TradingAgents",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        if not closing:
            request["sl"] = float(sl)
            request["tp"] = float(tp)
        if order_type.upper() != "MARKET":
            return OrderResult(
                ok=False,
                error=f"unsupported order_type {order_type}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        result = mt5.order_send(request)
        latency = (time.perf_counter() - t0) * 1000.0
        if result is None:
            return OrderResult(ok=False, error=str(mt5.last_error()), latency_ms=latency)
        ok = result.retcode == mt5.TRADE_RETCODE_DONE
        # Prefer position ticket for later SLTP modify (order ticket ≠ position).
        ticket = str(result.order)
        if ok:
            pos_list = mt5.positions_get(symbol=sym)
            if pos_list:
                ticket = str(pos_list[-1].ticket)
        return OrderResult(
            ok=ok,
            order_id=ticket,
            status="FILLED" if ok else f"retcode={result.retcode}",
            filled_qty=float(result.volume) if ok else 0.0,
            avg_price=float(result.price) if ok else 0.0,
            latency_ms=latency,
            error="" if ok else str(result.comment),
            raw={
                "retcode": result.retcode,
                "comment": result.comment,
                "order": result.order,
                **size_meta,
            },
        )

    def close_position(
        self,
        symbol: str,
        *,
        quantity: float,
        side: str = "",
        ticket: int | str | None = None,
    ) -> OrderResult:
        """Close an open MT5 position by ticket (no SL/TP required).

        Prefers ``position`` ticket so hedging accounts flatten the right
        trade instead of opening an opposite hedge.
        """
        t0 = time.perf_counter()
        if self.mock:
            return OrderResult(
                ok=True,
                order_id=str(ticket or f"mock-close-{int(time.time() * 1000)}"),
                status="FILLED",
                filled_qty=float(quantity),
                avg_price=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw={"mock": True, "close": True},
            )
        if not self._ensure():
            return OrderResult(
                ok=False,
                error="mt5 not connected",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        blocked = self._client_trade_block_reason()
        if blocked:
            return OrderResult(
                ok=False,
                status="autotrading_disabled",
                error=blocked,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        assert mt5 is not None
        sym = to_mt5_symbol(symbol)
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        if info is None:
            return OrderResult(
                ok=False,
                error=f"unknown symbol {sym}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        pos = _lookup_mt5_position(sym, ticket=ticket)
        if pos is None:
            return OrderResult(
                ok=False,
                error=f"no position for {sym}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Prefer broker volume for full close; fall back to units→lots mapping.
        volume = float(pos.volume)
        mapped = _units_to_lots(float(quantity), info)
        if mapped > 0 and mapped < volume:
            volume = mapped
        if volume <= 0:
            return OrderResult(
                ok=False,
                error=f"volume_rounded_to_zero qty={quantity}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # POSITION_TYPE_BUY → close with SELL; SELL → close with BUY.
        if int(pos.type) == mt5.POSITION_TYPE_BUY:
            order_side = mt5.ORDER_TYPE_SELL
            side_u = "SELL"
        else:
            order_side = mt5.ORDER_TYPE_BUY
            side_u = "BUY"
        if side and side.strip().upper() in ("BUY", "SELL"):
            side_u = side.strip().upper()
            order_side = (
                mt5.ORDER_TYPE_BUY if side_u == "BUY" else mt5.ORDER_TYPE_SELL
            )

        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            return OrderResult(
                ok=False,
                error="no tick",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        price = float(tick.ask if side_u == "BUY" else tick.bid)
        request: dict[str, Any] = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": float(volume),
            "type": order_side,
            "position": int(pos.ticket),
            "price": price,
            "deviation": 20,
            "magic": 260803,
            "comment": "TradingAgents close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        latency = (time.perf_counter() - t0) * 1000.0
        if result is None:
            return OrderResult(ok=False, error=str(mt5.last_error()), latency_ms=latency)
        ok = result.retcode == mt5.TRADE_RETCODE_DONE
        return OrderResult(
            ok=ok,
            order_id=str(pos.ticket),
            status="FILLED" if ok else f"retcode={result.retcode}",
            filled_qty=float(result.volume) if ok else 0.0,
            avg_price=float(result.price) if ok else 0.0,
            latency_ms=latency,
            error="" if ok else str(result.comment),
            raw={
                "retcode": result.retcode,
                "comment": result.comment,
                "order": result.order,
                "position": int(pos.ticket),
            },
        )

    def fetch_tick_mid(self, symbol: str) -> float | None:
        """Latest mid (bid+ask)/2 for trail ticks. None if unavailable."""
        if self.mock:
            return None
        if not self._ensure():
            return None
        assert mt5 is not None
        sym = to_mt5_symbol(symbol)
        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            return None
        bid = float(tick.bid)
        ask = float(tick.ask)
        if bid <= 0 and ask <= 0:
            return None
        if bid <= 0:
            return ask
        if ask <= 0:
            return bid
        return (bid + ask) * 0.5

    def modify_position_sl_tp(
        self,
        symbol: str,
        *,
        stop_loss: float,
        take_profit: float | None = None,
        ticket: int | str | None = None,
    ) -> OrderResult:
        """Ratchet broker SL (and optional TP) via TRADE_ACTION_SLTP."""
        t0 = time.perf_counter()
        try:
            sl = float(stop_loss)
        except (TypeError, ValueError):
            return OrderResult(ok=False, error="bad stop_loss", latency_ms=0.0)
        if sl <= 0:
            return OrderResult(ok=False, error="stop_loss must be > 0", latency_ms=0.0)

        if self.mock:
            return OrderResult(
                ok=True,
                order_id=str(ticket or "mock-sltp"),
                status="MODIFIED",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw={"mock": True, "stop_loss": sl, "take_profit": take_profit},
            )
        if not self._ensure():
            return OrderResult(
                ok=False,
                error="mt5 not connected",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        blocked = self._client_trade_block_reason()
        if blocked:
            return OrderResult(
                ok=False,
                status="autotrading_disabled",
                error=blocked,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        assert mt5 is not None
        sym = to_mt5_symbol(symbol)
        pos = _lookup_mt5_position(sym, ticket=ticket)
        if pos is None:
            return OrderResult(
                ok=False,
                error=f"no position for {sym}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        tp_val = float(pos.tp)
        if take_profit is not None:
            try:
                tp_val = float(take_profit)
            except (TypeError, ValueError):
                pass
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": sym,
            "position": int(pos.ticket),
            "sl": float(sl),
            "tp": float(tp_val),
        }
        result = mt5.order_send(request)
        latency = (time.perf_counter() - t0) * 1000.0
        if result is None:
            return OrderResult(ok=False, error=str(mt5.last_error()), latency_ms=latency)
        ok = result.retcode == mt5.TRADE_RETCODE_DONE
        return OrderResult(
            ok=ok,
            order_id=str(pos.ticket),
            status="MODIFIED" if ok else f"retcode={result.retcode}",
            latency_ms=latency,
            error="" if ok else str(result.comment),
            raw={"retcode": result.retcode, "comment": result.comment, "sl": sl, "tp": tp_val},
        )

    def cancel_order(self, symbol: str, order_id: str) -> OrderResult:
        t0 = time.perf_counter()
        if self.mock:
            return OrderResult(
                ok=True,
                order_id=str(order_id),
                status="CANCELED",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw={"mock": True},
            )
        if not self._ensure():
            return OrderResult(ok=False, error="mt5 not connected")
        blocked = self._client_trade_block_reason()
        if blocked:
            return OrderResult(
                ok=False,
                status="autotrading_disabled",
                error=blocked,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        assert mt5 is not None
        request = {
            "action": mt5.TRADE_ACTION_REMOVE,
            "order": int(order_id),
            "symbol": to_mt5_symbol(symbol),
        }
        result = mt5.order_send(request)
        latency = (time.perf_counter() - t0) * 1000.0
        if result is None:
            return OrderResult(ok=False, error=str(mt5.last_error()), latency_ms=latency)
        ok = result.retcode == mt5.TRADE_RETCODE_DONE
        return OrderResult(
            ok=ok,
            order_id=str(order_id),
            status="CANCELED" if ok else f"retcode={result.retcode}",
            latency_ms=latency,
            error="" if ok else str(result.comment),
        )

    def get_balance(self) -> dict[str, float]:
        if self.mock or not self._ensure():
            return {"equity": 0.0, "balance": 0.0, "margin": 0.0}
        assert mt5 is not None
        acc = mt5.account_info()
        if acc is None:
            return {"equity": 0.0, "balance": 0.0, "margin": 0.0}
        return {
            "equity": float(acc.equity),
            "balance": float(acc.balance),
            "margin": float(acc.margin),
        }

    def get_positions(self) -> list[dict[str, Any]]:
        if self.mock or not self._ensure():
            return []
        assert mt5 is not None
        positions = mt5.positions_get()
        if not positions:
            return []
        out: list[dict[str, Any]] = []
        for p in positions:
            out.append(
                {
                    "symbol": p.symbol,
                    "side": "long" if p.type == mt5.POSITION_TYPE_BUY else "short",
                    "volume": float(p.volume),
                    "price_open": float(p.price_open),
                    "sl": float(p.sl),
                    "tp": float(p.tp),
                    "profit": float(p.profit),
                    "ticket": int(p.ticket),
                }
            )
        return out


def _units_to_lots(quantity: float, info: Any) -> float:
    """Map risk-model units → broker lots via ``trade_contract_size``.

    Conservative floor to ``volume_step`` so broker size cannot exceed the
    approved unit budget. Never round up to ``volume_min``.
    """
    import math

    qty = abs(float(quantity))
    if qty <= 0:
        return 0.0
    contract = float(getattr(info, "trade_contract_size", 0.0) or 0.0)
    vmin = float(getattr(info, "volume_min", 0.01) or 0.01)
    vmax = float(getattr(info, "volume_max", 100.0) or 100.0)
    step = float(getattr(info, "volume_step", 0.01) or 0.01)
    lots = qty / contract if contract > 1.0 else qty
    if step > 0:
        lots = math.floor((lots / step) + 1e-12) * step
    if lots <= 0 or lots < vmin:
        return 0.0
    if lots > vmax:
        lots = vmax
    return float(f"{lots:.8f}")


def _broker_risk_usd(*, lots: float, contract: float, entry: float, stop: float) -> float:
    return abs(float(lots) * float(contract) * (float(entry) - float(stop)))


def _rates_to_df(rates: Any) -> pd.DataFrame:
    df = pd.DataFrame(rates)
    if df.empty:
        return pd.DataFrame(columns=_OHLCV)
    df["Date"] = series_to_naive_utc(pd.to_datetime(df["time"], unit="s", utc=True))
    df = df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "tick_volume": "Volume",
        }
    )
    if "Volume" not in df.columns and "real_volume" in df.columns:
        df["Volume"] = df["real_volume"]
    out = df[_OHLCV].copy()
    return out.reset_index(drop=True)


def _span_meta(df: pd.DataFrame) -> dict[str, Any]:
    """Actual calendar span of an OHLCV frame (honest vs requested days)."""
    if df.empty or "Date" not in df.columns:
        return {
            "rows": 0,
            "first_bar": None,
            "last_bar": None,
            "span_days": 0.0,
        }
    dates = pd.to_datetime(df["Date"], utc=True)
    first = dates.min()
    last = dates.max()
    span = float((last - first).total_seconds() / 86400.0)
    return {
        "rows": int(len(df)),
        "first_bar": first.isoformat(),
        "last_bar": last.isoformat(),
        "span_days": round(span, 2),
    }


def _nearest_cache_bucket(span_days: float) -> int:
    """Map observed span to nearest canonical cache bucket (90/180/365/730)."""
    buckets = (90, 180, 365, 730)
    d = max(1.0, float(span_days))
    for b in buckets:
        if d <= b + 15:  # small slack for weekends / session gaps
            return b
    return buckets[-1]


def probe_history_depth(
    symbol: str,
    *,
    lookback_days: int = 730,
    adapter: MT5ExchangeAdapter | None = None,
) -> list[dict[str, Any]]:
    """Report available history depth per TF (M5/M15/H1/D1). Research only."""
    ad = adapter or MT5ExchangeAdapter()
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=max(1, int(lookback_days)))
    rows: list[dict[str, Any]] = []
    for tf in ("M5", "M15", "H1", "D1"):
        df = ad.copy_rates_range(symbol, start=start, end=end, timeframe=tf)
        meta = _span_meta(df)
        rows.append(
            {
                "timeframe": tf,
                "broker_symbol": to_mt5_symbol(symbol),
                **meta,
            }
        )
    return rows


def export_mt5_klines_to_cache(
    symbol: str,
    *,
    days: int,
    cache_dir: Path,
    adapter: MT5ExchangeAdapter | None = None,
) -> Path:
    """Pull MT5 M5 history and write honest-span cache + sidecar metadata.

    FundedNext currently hard-caps ``XAUUSD.std`` M5 near ~6 months (from
    ~2026-02-02). Requested ``days`` may exceed what the server returns; we
    always record *actual* first/last/span and also write the nearest bucket
    filename so ``--months 6`` resolves cleanly.
    """
    import json

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    days = max(1, int(days))
    ad = adapter or MT5ExchangeAdapter()
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    df = ad.copy_rates_range(symbol, start=start, end=end, timeframe="M5")
    if df.empty:
        raise RuntimeError(
            f"No MT5 bars for {symbol}. Connect terminal or use mock=False with history."
        )
    df = df.copy()
    df.attrs["source"] = "mt5"
    meta = _span_meta(df)
    research = to_cache_symbol(symbol)
    broker = to_mt5_symbol(symbol)
    actual_bucket = _nearest_cache_bucket(float(meta["span_days"]))
    shortfall = days - float(meta["span_days"])

    def _write(path: Path) -> None:
        df.to_parquet(path, index=False)
        sidecar = {
            "source": "mt5",
            "symbol": research,
            "broker_symbol": broker,
            "requested_days": days,
            "actual_bucket_days": actual_bucket,
            **meta,
            "hard_capped": bool(shortfall > 30),
            "note": (
                "FundedNext M5 history hard-capped (~2026-02-02); "
                "use actual span_days for research windows."
                if shortfall > 30
                else "span matches request"
            ),
        }
        path.with_suffix(".source.json").write_text(
            json.dumps(sidecar, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info(
            "wrote MT5 cache %s rows=%d span_days=%.1f first=%s",
            path.name,
            meta["rows"],
            meta["span_days"],
            meta["first_bar"],
        )

    # Always write requested-days name (backward compatible) + honest bucket.
    out = cache_dir / f"klines_{research}_mt5_5m_{days}d.parquet"
    _write(out)
    if actual_bucket != days:
        honest = cache_dir / f"klines_{research}_mt5_5m_{actual_bucket}d.parquet"
        _write(honest)
        logger.warning(
            "MT5 history shortfall: requested %dd, got span≈%.1fd — also wrote %s",
            days,
            meta["span_days"],
            honest.name,
        )
    return out
