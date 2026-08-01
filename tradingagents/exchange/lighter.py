"""Lighter exchange scaffold — future live venue (zero fees, low latency).

WebSocket reference: https://apidocs.lighter.xyz/docs/websocket-reference

Implemented now (Phase 5 scaffold):
- Candlestick channel subscribe/parse for 5m bars.
- Keepalive ping handling (server pings every ~15s; reply or be disconnected).

NOT implemented (requires Lighter SDK signing of L2 transactions):
- Order placement / cancellation (`jsonapi/sendtx` with signed tx payloads).
These raise NotImplementedError until we go live on Lighter.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from typing import Any, Callable

import pandas as pd

from tradingagents.exchange.base import FeeModel, OrderResult, fee_model_for_profile

logger = logging.getLogger(__name__)

WS_URL = "wss://mainnet.zklighter.elliot.ai/stream"

# Lighter identifies markets by integer id, not symbol string.
# Fill in verified ids before going live (0 = ETH, 1 = BTC per docs examples).
LIGHTER_MARKET_IDS: dict[str, int] = {
    "ETH-USDT": 0,
    "BTC-USDT": 1,
}

# Candlestick channel resolution strings per docs.
_RESOLUTION_5M = "5m"


def parse_candle(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize one Lighter candlestick message into an OHLCV dict.

    Returns None for non-candle or forming-candle payloads.
    """
    candle = payload.get("candlestick") or payload.get("data")
    if not isinstance(candle, dict):
        return None
    try:
        return {
            "Date": pd.Timestamp(int(candle["start_timestamp"]), unit="ms"),
            "Open": float(candle["open"]),
            "High": float(candle["high"]),
            "Low": float(candle["low"]),
            "Close": float(candle["close"]),
            "Volume": float(candle.get("volume0", candle.get("volume", 0.0))),
        }
    except (KeyError, TypeError, ValueError):
        logger.debug("unparseable lighter candle payload: %s", payload)
        return None


class LighterAdapter:
    """Candle streaming scaffold + stubbed order management for Lighter."""

    name = "lighter"

    def __init__(
        self,
        *,
        fee_model: FeeModel | None = None,
        on_candle: Callable[[str, dict[str, Any]], None] | None = None,
        max_buffer: int = 2_000,
    ) -> None:
        self.fee_model = fee_model or fee_model_for_profile("lighter")
        self.on_candle = on_candle
        self._buffers: dict[str, deque[dict[str, Any]]] = {}
        self._max_buffer = max_buffer
        self._ws: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._subscribed: set[str] = set()

    # ------------------------------------------------------------- streaming
    def subscribe_candles_5m(self, symbol: str) -> None:
        """Queue a candlestick subscription (sent on connect/reconnect)."""
        if symbol not in LIGHTER_MARKET_IDS:
            raise ValueError(
                f"No Lighter market id mapped for {symbol!r}; "
                f"update LIGHTER_MARKET_IDS before going live."
            )
        self._subscribed.add(symbol)
        self._buffers.setdefault(symbol, deque(maxlen=self._max_buffer))
        if self._ws is not None:
            self._send_subscribe(symbol)

    def _send_subscribe(self, symbol: str) -> None:
        market_id = LIGHTER_MARKET_IDS[symbol]
        msg = {
            "type": "subscribe",
            "channel": f"candlestick/{market_id}/{_RESOLUTION_5M}",
        }
        self._ws.send(json.dumps(msg))
        logger.info("lighter subscribed %s (market %d)", symbol, market_id)

    def start(self) -> None:
        """Run the websocket client on a daemon thread with auto-reconnect."""
        try:
            import websocket  # websocket-client
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "websocket-client is required for LighterAdapter streaming; "
                "pip install websocket-client"
            ) from exc

        def _on_message(ws: Any, raw: str) -> None:
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                return
            if payload.get("type") == "ping":
                ws.send(json.dumps({"type": "pong"}))
                return
            channel = str(payload.get("channel", ""))
            if not channel.startswith("candlestick"):
                return
            candle = parse_candle(payload)
            if candle is None:
                return
            symbol = self._symbol_for_channel(channel)
            if symbol is None:
                return
            self._buffers[symbol].append(candle)
            if self.on_candle is not None:
                self.on_candle(symbol, candle)

        def _on_open(ws: Any) -> None:
            logger.info("lighter ws connected")
            for symbol in self._subscribed:
                self._send_subscribe(symbol)

        def _run() -> None:
            while not self._stop.is_set():
                self._ws = websocket.WebSocketApp(
                    WS_URL,
                    on_open=_on_open,
                    on_message=_on_message,
                    on_error=lambda _ws, err: logger.warning("lighter ws error: %s", err),
                )
                self._ws.run_forever(ping_interval=10)
                if not self._stop.is_set():
                    logger.info("lighter ws reconnecting in 3s")
                    time.sleep(3)

        self._stop.clear()
        self._thread = threading.Thread(target=_run, name="lighter-ws", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:  # noqa: BLE001
                pass

    def _symbol_for_channel(self, channel: str) -> str | None:
        # channel format: candlestick:<market_id>:<resolution> (or / separated)
        parts = channel.replace("/", ":").split(":")
        if len(parts) < 2:
            return None
        try:
            market_id = int(parts[1])
        except ValueError:
            return None
        for symbol, mid in LIGHTER_MARKET_IDS.items():
            if mid == market_id:
                return symbol
        return None

    def fetch_klines_5m(self, symbol: str, *, limit: int = 1000) -> pd.DataFrame:
        """Return buffered stream candles (Lighter has no public REST klines here)."""
        buf = self._buffers.get(symbol)
        if not buf:
            return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
        return pd.DataFrame(list(buf)[-limit:])

    # -------------------------------------------------------------- execution
    def place_order(
        self,
        symbol: str,
        *,
        side: str,
        quantity: float,
        order_type: str = "MARKET",
    ) -> OrderResult:
        raise NotImplementedError(
            "Lighter order placement requires signed L2 transactions via the "
            "Lighter SDK (jsonapi/sendtx). Wire this before live trading."
        )

    def cancel_order(self, symbol: str, order_id: str) -> OrderResult:
        raise NotImplementedError("Lighter cancel not wired yet (needs signed tx).")

    def get_balance(self) -> dict[str, float]:
        raise NotImplementedError("Lighter account channel not wired yet.")

    def get_positions(self) -> list[dict[str, Any]]:
        raise NotImplementedError("Lighter account channel not wired yet.")
