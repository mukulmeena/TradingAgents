"""Binance spot symbol helpers and REST/WebSocket 5m kline feed."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Callable

import pandas as pd
import requests

from tradingagents.live.runtime.console import console

logger = logging.getLogger(__name__)

BINANCE_REST = "https://api.binance.com"
BINANCE_WS = "wss://stream.binance.com:9443"

OHLCV_COLS = ("Open", "High", "Low", "Close", "Volume")

# Common Yahoo / broker aliases → Binance spot.
_ALIAS_TO_BINANCE: dict[str, str] = {
    "BTC-USD": "BTCUSDT",
    "BTCUSD": "BTCUSDT",
    "BTC/USDT": "BTCUSDT",
    "BTC/USD": "BTCUSDT",
    "ETH-USD": "ETHUSDT",
    "ETHUSD": "ETHUSDT",
    "ETH/USDT": "ETHUSDT",
    "ETH/USD": "ETHUSDT",
    "BNB-USD": "BNBUSDT",
    "SOL-USD": "SOLUSDT",
    "XRP-USD": "XRPUSDT",
    "ADA-USD": "ADAUSDT",
    "DOGE-USD": "DOGEUSDT",
}


def to_binance_symbol(ticker: str) -> str:
    """Map app ticker (e.g. BTC-USD) to Binance spot symbol (BTCUSDT).

    Raises ValueError if the ticker cannot be mapped to a Binance spot pair.
    """
    raw = ticker.strip().upper().replace(" ", "")
    if raw in _ALIAS_TO_BINANCE:
        return _ALIAS_TO_BINANCE[raw]
    # Already Binance-style
    if re.fullmatch(r"[A-Z0-9]{5,20}", raw) and raw.endswith(
        ("USDT", "USDC", "BTC", "ETH", "BNB", "FDUSD")
    ):
        return raw
    # BASE-QUOTE / BASE/QUOTE
    for sep in ("-", "/", "_"):
        if sep in raw:
            base, quote = raw.split(sep, 1)
            quote = "USDT" if quote in {"USD", "USDT"} else quote
            return f"{base}{quote}"
    raise ValueError(
        f"Cannot map {ticker!r} to a Binance spot symbol. "
        "Live WebSocket feed supports Binance pairs only (e.g. BTC-USD → BTCUSDT)."
    )


def fetch_klines_5m(
    symbol: str,
    *,
    limit: int = 1000,
    drop_incomplete: bool = True,
) -> pd.DataFrame:
    """REST bootstrap of 5m klines. By default drops the still-open last bar."""
    binance_sym = to_binance_symbol(symbol)
    url = f"{BINANCE_REST}/api/v3/klines"
    resp = requests.get(
        url,
        params={"symbol": binance_sym, "interval": "5m", "limit": min(1000, max(1, limit))},
        timeout=30,
    )
    resp.raise_for_status()
    rows = resp.json()
    if not rows:
        return pd.DataFrame(columns=["Date", *OHLCV_COLS])

    now_ms = int(time.time() * 1000)
    records = []
    for k in rows:
        close_time_ms = int(k[6])
        if drop_incomplete and close_time_ms > now_ms:
            continue  # forming candle — wait for WebSocket close event
        records.append(
            {
                "Date": pd.to_datetime(int(k[0]), unit="ms", utc=True).tz_localize(None),
                "Open": float(k[1]),
                "High": float(k[2]),
                "Low": float(k[3]),
                "Close": float(k[4]),
                "Volume": float(k[5]),
            }
        )
    if not records:
        return pd.DataFrame(columns=["Date", *OHLCV_COLS])
    df = pd.DataFrame.from_records(records)
    return df.sort_values("Date").reset_index(drop=True)


def kline_message_to_row(payload: dict[str, Any]) -> tuple[pd.Series, bool] | None:
    """Parse a Binance kline WS payload → (OHLCV row, is_closed)."""
    data = payload.get("data", payload)
    k = data.get("k") if isinstance(data, dict) else None
    if not k:
        return None
    row = pd.Series(
        {
            "Date": pd.to_datetime(int(k["t"]), unit="ms", utc=True).tz_localize(None),
            "Open": float(k["o"]),
            "High": float(k["h"]),
            "Low": float(k["l"]),
            "Close": float(k["c"]),
            "Volume": float(k["v"]),
        }
    )
    return row, bool(k.get("x"))


OnClosedBar = Callable[[str, pd.Series], None]
OnTickBar = Callable[[str, pd.Series, bool], None]  # asset, row, is_closed


class BinanceKlineWebSocket:
    """Combined-stream WebSocket for ``@kline_5m`` (ticks + closed candles)."""

    def __init__(
        self,
        symbol_map: dict[str, str],
        on_closed_bar: OnClosedBar,
        *,
        on_tick: OnTickBar | None = None,
        reconnect_seconds: float = 5.0,
        tick_log_seconds: float = 15.0,
    ):
        """
        Parameters
        ----------
        symbol_map:
            app_asset_key (e.g. BTC-USD) → binance symbol (BTCUSDT)
        on_closed_bar:
            callback(app_asset_key, ohlcv_row) when a 5m candle closes
        on_tick:
            optional callback on every kline update (forming or closed)
        tick_log_seconds:
            throttle for INFO logs of forming-candle reads
        """
        self.symbol_map = {k.upper(): v.upper() for k, v in symbol_map.items()}
        self._binance_to_asset = {v: k for k, v in self.symbol_map.items()}
        self.on_closed_bar = on_closed_bar
        self.on_tick = on_tick
        self.reconnect_seconds = reconnect_seconds
        self.tick_log_seconds = tick_log_seconds  # unused for forming ticks; kept for API compat
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ws = None
        self._msg_count = 0
        self._closed_count = 0
        self.last_prices: dict[str, float] = {}
        self.last_tick_at: dict[str, float] = {}
        self.connected = False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_forever, name="binance-kline-ws", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass
        if self._thread:
            self._thread.join(timeout=5)
        logger.info(
            "BinanceKlineWebSocket stopped (msgs=%d closes=%d)",
            self._msg_count,
            self._closed_count,
        )

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "messages": self._msg_count,
            "closes": self._closed_count,
            "last_prices": dict(self.last_prices),
            "last_tick_at": dict(self.last_tick_at),
        }

    def _stream_url(self) -> str:
        streams = "/".join(
            f"{sym.lower()}@kline_5m" for sym in sorted(set(self.symbol_map.values()))
        )
        return f"{BINANCE_WS}/stream?streams={streams}"

    def _run_forever(self) -> None:
        try:
            import websocket
        except ImportError as exc:
            raise ImportError(
                "websocket-client is required for the Binance live feed. "
                "Install with: pip install websocket-client"
            ) from exc

        while not self._stop.is_set():
            url = self._stream_url()
            logger.debug("Connecting Binance kline WS: %s", url)

            def on_message(_ws, message: str) -> None:
                try:
                    payload = json.loads(message)
                    parsed = kline_message_to_row(payload)
                    if parsed is None:
                        return
                    row, is_closed = parsed
                    data = payload.get("data", payload)
                    k = data.get("k") or {}
                    binance_sym = str(k.get("s", "")).upper()
                    asset = self._binance_to_asset.get(binance_sym)
                    if asset is None:
                        return

                    self._msg_count += 1
                    price = float(row["Close"])
                    self.last_prices[asset] = price
                    self.last_tick_at[asset] = time.time()

                    if self.on_tick is not None:
                        self.on_tick(asset, row, is_closed)

                    if not is_closed:
                        return
                    self._closed_count += 1
                    self.on_closed_bar(asset, row)
                except Exception:  # noqa: BLE001
                    logger.exception("Failed handling Binance kline message")

            def on_error(_ws, error: Any) -> None:
                self.connected = False
                console(f"Binance WS error: {error}")
                logger.warning("Binance WS error: %s", error)

            def on_close(_ws, status: Any, msg: Any) -> None:
                self.connected = False
                logger.debug("Binance WS closed status=%s msg=%s", status, msg)

            def on_open(_ws) -> None:
                self.connected = True
                console(
                    f"Binance WS connected: {list(self.symbol_map.values())}"
                )

            self._ws = websocket.WebSocketApp(
                url,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
                on_open=on_open,
            )
            try:
                self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception:  # noqa: BLE001
                logger.exception("Binance WS run_forever crashed")
            self._ws = None
            self.connected = False
            if self._stop.is_set():
                break
            console(f"Reconnecting Binance WS in {self.reconnect_seconds:.0f}s")
            self._stop.wait(self.reconnect_seconds)
