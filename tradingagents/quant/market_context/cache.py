"""In-memory market context cache refreshed only on new closed candles."""

from __future__ import annotations

from tradingagents.quant.types import MarketContext


class MarketContextCache:
    def __init__(self) -> None:
        self._store: dict[str, MarketContext] = {}

    def get(self, asset: str) -> MarketContext | None:
        return self._store.get(asset.upper())

    def put(self, ctx: MarketContext) -> None:
        self._store[ctx.asset.upper()] = ctx

    def should_refresh(self, asset: str, candle_times: dict[str, str]) -> bool:
        existing = self.get(asset)
        if existing is None:
            return True
        return any(
            existing.last_candle_times.get(tf) != ts for tf, ts in candle_times.items()
        )

    def clear(self) -> None:
        self._store.clear()


_GLOBAL_CACHE = MarketContextCache()


def get_market_context_cache() -> MarketContextCache:
    return _GLOBAL_CACHE
