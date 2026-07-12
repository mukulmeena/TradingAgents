"""Background data fetchers for live scheduler (non-blocking trading path)."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import requests

from tradingagents.live.runtime.binance_feed import to_binance_symbol

logger = logging.getLogger(__name__)


def refresh_sentiment_bundle(asset: str) -> dict[str, Any]:
    """News + StockTwits summary for an asset (best-effort)."""
    out: dict[str, Any] = {
        "status": "ok",
        "asset": asset,
        "news_excerpt": "",
        "stocktwits_excerpt": "",
        "errors": [],
    }
    today = date.today()
    start = (today - timedelta(days=3)).isoformat()
    end = today.isoformat()
    # StockTwits prefers bare symbols (BTC, AAPL) over BTC-USD
    st_ticker = asset.upper().split("-")[0].split("/")[0]
    try:
        from tradingagents.dataflows.yfinance_news import get_news_yfinance

        news = get_news_yfinance(asset, start, end)
        out["news_excerpt"] = (news or "")[:2500]
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"news:{type(exc).__name__}")
        logger.debug("News refresh failed for %s: %s", asset, exc)

    try:
        from tradingagents.dataflows.stocktwits import fetch_stocktwits_messages

        tw = fetch_stocktwits_messages(st_ticker, limit=20)
        out["stocktwits_excerpt"] = (tw or "")[:2000]
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"stocktwits:{type(exc).__name__}")
        logger.debug("StockTwits refresh failed for %s: %s", asset, exc)

    if out["errors"] and not out["news_excerpt"] and not out["stocktwits_excerpt"]:
        out["status"] = "degraded"
    return out


def refresh_alt_data_bundle(asset: str, *, asset_class: str = "crypto") -> dict[str, Any]:
    """Funding / OI (Binance futures) + Fear & Greed (global)."""
    out: dict[str, Any] = {
        "status": "ok",
        "asset": asset,
        "funding_rate": None,
        "mark_price": None,
        "open_interest": None,
        "fear_greed": None,
        "fear_greed_label": None,
        "errors": [],
    }
    # Fear & Greed (market-wide)
    try:
        resp = requests.get("https://api.alternative.me/fng/?limit=1", timeout=10)
        resp.raise_for_status()
        data = resp.json().get("data") or []
        if data:
            out["fear_greed"] = int(data[0].get("value"))
            out["fear_greed_label"] = data[0].get("value_classification")
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"fear_greed:{type(exc).__name__}")

    if asset_class == "crypto":
        try:
            sym = to_binance_symbol(asset)
            prem = requests.get(
                "https://fapi.binance.com/fapi/v1/premiumIndex",
                params={"symbol": sym},
                timeout=10,
            )
            prem.raise_for_status()
            pj = prem.json()
            out["funding_rate"] = float(pj.get("lastFundingRate")) if pj.get("lastFundingRate") is not None else None
            out["mark_price"] = float(pj.get("markPrice")) if pj.get("markPrice") is not None else None

            oi = requests.get(
                "https://fapi.binance.com/fapi/v1/openInterest",
                params={"symbol": sym},
                timeout=10,
            )
            oi.raise_for_status()
            oj = oi.json()
            out["open_interest"] = float(oj.get("openInterest")) if oj.get("openInterest") is not None else None
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"binance_futures:{type(exc).__name__}")
            logger.debug("Alt-data futures refresh failed for %s: %s", asset, exc)

    if out["errors"] and out["fear_greed"] is None and out["funding_rate"] is None:
        out["status"] = "degraded"
    return out
