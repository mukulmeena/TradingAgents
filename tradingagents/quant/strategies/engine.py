"""Strategy engine — runs enabled 15M strategies only."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.strategies.breakout import BreakoutStrategy
from tradingagents.quant.strategies.liquidity_sweep import LiquiditySweepStrategy
from tradingagents.quant.strategies.range_mean_reversion import RangeMeanReversionStrategy
from tradingagents.quant.strategies.trend_pullback import TrendPullbackStrategy
from tradingagents.quant.strategies.volatility_expansion import VolatilityExpansionStrategy
from tradingagents.quant.types import FeatureSnapshot, MarketContext, TradeCandidate


class StrategyEngine:
    def __init__(self, strategies: list[Any] | None = None):
        self._strategies = strategies or [
            LiquiditySweepStrategy(),
            TrendPullbackStrategy(),
            BreakoutStrategy(),
            VolatilityExpansionStrategy(),
            RangeMeanReversionStrategy(),
        ]

    def register(self, strategy: Any) -> None:
        self._strategies.append(strategy)

    def generate(
        self,
        features_15m: FeatureSnapshot,
        market_context: MarketContext,
        params: dict[str, Any],
    ) -> list[TradeCandidate]:
        enabled_map = params.get("strategies", {})
        out: list[TradeCandidate] = []
        for strat in self._strategies:
            cfg = enabled_map.get(strat.name, {})
            if cfg.get("enabled", True) is False:
                continue
            # Pass strategy-scoped params without mutating shared dict.
            scoped = {
                **params,
                "strategy": {**cfg},
            }
            if hasattr(strat, "generate_many"):
                out.extend(list(strat.generate_many(features_15m, market_context, scoped) or []))
            else:
                candidate = strat.generate(features_15m, market_context, scoped)
                if candidate is not None:
                    out.append(candidate)
        return out
