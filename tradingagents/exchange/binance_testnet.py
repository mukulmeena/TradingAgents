"""Binance Spot testnet adapter — real order lifecycle for paper trading.

Credentials come from env vars ``BINANCE_TESTNET_API_KEY`` /
``BINANCE_TESTNET_API_SECRET`` (create keys at https://testnet.binance.vision).

Execution rules honoured here:
- Async-safe usage: call from executor threads, never the candle loop.
- Retries with backoff on transient failures.
- Latency (ms) recorded on every OrderResult.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import requests

from tradingagents.exchange.base import FeeModel, OrderResult, fee_model_for_profile

logger = logging.getLogger(__name__)

BASE_URL = "https://testnet.binance.vision"
_RECV_WINDOW_MS = 5_000
_MAX_RETRIES = 3
_RETRY_BACKOFF_S = 0.5

# Ledger symbols use hyphens (BTC-USDT); Binance wants BTCUSDT.
def to_binance_symbol(symbol: str) -> str:
    return symbol.replace("-", "").replace("/", "").upper()


class BinanceTestnetAdapter:
    """Spot testnet REST adapter implementing ExchangeAdapter."""

    name = "binance-testnet"

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        *,
        fee_model: FeeModel | None = None,
        session: requests.Session | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.api_key = api_key or os.getenv("BINANCE_TESTNET_API_KEY", "")
        self.api_secret = api_secret or os.getenv("BINANCE_TESTNET_API_SECRET", "")
        self.fee_model = fee_model or fee_model_for_profile("binance-testnet")
        self.session = session or requests.Session()
        self.timeout_s = timeout_s

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.api_secret)

    # ------------------------------------------------------------------ http
    def _sign(self, params: dict[str, Any]) -> dict[str, Any]:
        params = dict(params)
        params["timestamp"] = int(time.time() * 1000)
        params["recvWindow"] = _RECV_WINDOW_MS
        query = urlencode(params)
        params["signature"] = hmac.new(
            self.api_secret.encode(), query.encode(), hashlib.sha256
        ).hexdigest()
        return params

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        signed: bool = False,
    ) -> tuple[dict[str, Any] | list[Any], float, int]:
        """Returns (payload, latency_ms, retries). Raises on final failure."""
        params = params or {}
        headers = {"X-MBX-APIKEY": self.api_key} if self.api_key else {}
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            send_params = self._sign(params) if signed else params
            start = time.perf_counter()
            try:
                resp = self.session.request(
                    method,
                    f"{BASE_URL}{path}",
                    params=send_params,
                    headers=headers,
                    timeout=self.timeout_s,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                return resp.json(), latency_ms, attempt
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                last_exc = exc
                logger.warning(
                    "binance-testnet %s %s attempt %d failed: %s",
                    method,
                    path,
                    attempt + 1,
                    exc,
                )
                time.sleep(_RETRY_BACKOFF_S * (2**attempt))
        raise RuntimeError(f"binance-testnet request failed after retries: {last_exc}")

    # ------------------------------------------------------------ market data
    def fetch_klines_5m(self, symbol: str, *, limit: int = 1000) -> pd.DataFrame:
        """Closed 5m bars as Date/Open/High/Low/Close/Volume (tz-naive UTC)."""
        payload, latency_ms, _ = self._request(
            "GET",
            "/api/v3/klines",
            params={
                "symbol": to_binance_symbol(symbol),
                "interval": "5m",
                "limit": min(int(limit), 1000),
            },
        )
        logger.debug("klines %s latency=%.1fms rows=%d", symbol, latency_ms, len(payload))
        rows = []
        now_ms = int(time.time() * 1000)
        for k in payload:
            if int(k[6]) > now_ms:  # close_time in the future → forming candle
                continue
            rows.append(
                {
                    "Date": pd.Timestamp(int(k[0]), unit="ms"),
                    "Open": float(k[1]),
                    "High": float(k[2]),
                    "Low": float(k[3]),
                    "Close": float(k[4]),
                    "Volume": float(k[5]),
                }
            )
        return pd.DataFrame(rows)

    # -------------------------------------------------------------- execution
    def place_order(
        self,
        symbol: str,
        *,
        side: str,
        quantity: float,
        order_type: str = "MARKET",
    ) -> OrderResult:
        if not self.configured:
            return OrderResult(ok=False, error="missing BINANCE_TESTNET_API_KEY/SECRET")
        params: dict[str, Any] = {
            "symbol": to_binance_symbol(symbol),
            "side": side.upper(),
            "type": order_type.upper(),
            "quantity": f"{quantity:.8f}".rstrip("0").rstrip("."),
        }
        try:
            payload, latency_ms, retries = self._request(
                "POST", "/api/v3/order", params=params, signed=True
            )
        except RuntimeError as exc:
            return OrderResult(ok=False, error=str(exc))
        assert isinstance(payload, dict)
        fills = payload.get("fills") or []
        filled_qty = sum(float(f["qty"]) for f in fills)
        avg_price = (
            sum(float(f["price"]) * float(f["qty"]) for f in fills) / filled_qty
            if filled_qty > 0
            else 0.0
        )
        result = OrderResult(
            ok=payload.get("status") in ("FILLED", "PARTIALLY_FILLED", "NEW"),
            order_id=str(payload.get("orderId", "")),
            status=str(payload.get("status", "")),
            filled_qty=filled_qty or float(payload.get("executedQty", 0.0)),
            avg_price=avg_price,
            latency_ms=latency_ms,
            retries=retries,
            raw=payload,
        )
        logger.info(
            "order %s %s qty=%s status=%s latency=%.1fms retries=%d",
            side,
            symbol,
            quantity,
            result.status,
            latency_ms,
            retries,
        )
        return result

    def cancel_order(self, symbol: str, order_id: str) -> OrderResult:
        if not self.configured:
            return OrderResult(ok=False, error="missing BINANCE_TESTNET_API_KEY/SECRET")
        try:
            payload, latency_ms, retries = self._request(
                "DELETE",
                "/api/v3/order",
                params={"symbol": to_binance_symbol(symbol), "orderId": order_id},
                signed=True,
            )
        except RuntimeError as exc:
            return OrderResult(ok=False, error=str(exc))
        assert isinstance(payload, dict)
        return OrderResult(
            ok=payload.get("status") == "CANCELED",
            order_id=str(payload.get("orderId", "")),
            status=str(payload.get("status", "")),
            latency_ms=latency_ms,
            retries=retries,
            raw=payload,
        )

    def get_balance(self) -> dict[str, float]:
        if not self.configured:
            return {}
        payload, _, _ = self._request("GET", "/api/v3/account", signed=True)
        assert isinstance(payload, dict)
        return {
            b["asset"]: float(b["free"])
            for b in payload.get("balances", [])
            if float(b["free"]) > 0
        }

    def get_positions(self) -> list[dict[str, Any]]:
        """Spot testnet has no positions endpoint; balances stand in."""
        return [
            {"asset": asset, "free": qty} for asset, qty in self.get_balance().items()
        ]
