"""Strategy protocol and helpers."""

from __future__ import annotations

from typing import Any, Protocol

from tradingagents.quant.types import FeatureSnapshot, MarketContext, TradeCandidate


class Strategy(Protocol):
    name: str

    def generate(
        self,
        features_15m: FeatureSnapshot,
        market_context: MarketContext,
        params: dict[str, Any],
    ) -> TradeCandidate | None:
        ...


def _rr(entry: float, stop: float, target: float, long: bool) -> float:
    risk = (entry - stop) if long else (stop - entry)
    reward = (target - entry) if long else (entry - target)
    if risk <= 0:
        return 0.0
    return reward / risk


def clamp_score(x: float) -> float:
    return max(0.0, min(100.0, float(x)))
