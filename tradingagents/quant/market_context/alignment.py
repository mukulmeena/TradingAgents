"""Timeframe Alignment Score (0–100)."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.types import (
    DailyBias,
    FeatureSnapshot,
    MarketContext,
    Regime,
    TradeCandidate,
    TradeDirection,
    TrendHealth,
)


def _direction_sign(direction: TradeDirection) -> float:
    if direction == TradeDirection.LONG:
        return 1.0
    if direction == TradeDirection.SHORT:
        return -1.0
    return 0.0


def compute_alignment_score(
    context: MarketContext,
    candidate: TradeCandidate | None,
    features_15m: FeatureSnapshot | None,
    params: dict[str, Any],
    *,
    entry_5m_confirmed: bool | None = None,
) -> float:
    weights = params.get("alignment_weights", {})
    w_daily = float(weights.get("daily_bias", 20))
    w_4h = float(weights.get("regime_4h", 25))
    w_1h = float(weights.get("trend_1h", 20))
    w_15m = float(weights.get("strategy_15m", 25))
    w_5m = float(weights.get("entry_5m", 10))
    total_w = w_daily + w_4h + w_1h + w_15m + w_5m
    if total_w <= 0:
        return 0.0

    direction = candidate.direction if candidate else TradeDirection.FLAT
    sign = _direction_sign(direction)

    # Daily bias
    if context.daily_bias == DailyBias.BULLISH:
        daily = 100.0 if sign >= 0 else 20.0
    elif context.daily_bias == DailyBias.BEARISH:
        daily = 100.0 if sign <= 0 else 20.0
    else:
        daily = 55.0

    # 4H regime
    bullish_regimes = {Regime.BULL_TREND}
    bearish_regimes = {Regime.BEAR_TREND}
    if context.regime_4h in bullish_regimes:
        regime = 100.0 if sign > 0 else 25.0
    elif context.regime_4h in bearish_regimes:
        regime = 100.0 if sign < 0 else 25.0
    elif context.regime_4h == Regime.RANGE:
        regime = 70.0 if direction != TradeDirection.FLAT else 50.0
    else:
        regime = 50.0

    # 1H trend confirmation
    if context.trend_1h in (TrendHealth.HEALTHY_TREND, TrendHealth.HEALTHY_PULLBACK):
        trend_1h = 90.0
    elif context.trend_1h == TrendHealth.EXTENDED:
        trend_1h = 55.0
    elif context.trend_1h == TrendHealth.WEAK:
        trend_1h = 35.0
    else:
        trend_1h = 50.0

    # 15M strategy quality
    if candidate is not None:
        strat_15m = float(candidate.candidate_score or 0.0)
    elif features_15m is not None:
        strat_15m = 50.0
    else:
        strat_15m = 0.0

    # 5M entry confirmation (0 until refinement runs)
    if entry_5m_confirmed is True:
        entry_5m = 100.0
    elif entry_5m_confirmed is False:
        entry_5m = 20.0
    else:
        entry_5m = 0.0
        # Re-normalize without unused 5m weight when not yet evaluated
        total_w = w_daily + w_4h + w_1h + w_15m
        if total_w <= 0:
            return 0.0
        score = (daily * w_daily + regime * w_4h + trend_1h * w_1h + strat_15m * w_15m) / total_w
        return max(0.0, min(100.0, score))

    score = (
        daily * w_daily
        + regime * w_4h
        + trend_1h * w_1h
        + strat_15m * w_15m
        + entry_5m * w_5m
    ) / (w_daily + w_4h + w_1h + w_15m + w_5m)
    return max(0.0, min(100.0, score))
