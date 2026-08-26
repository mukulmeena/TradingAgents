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


def _feature_direction(features: FeatureSnapshot | None) -> float:
    if features is None:
        return 0.0
    direction = features.get("trend_direction")
    if direction > 0:
        return 1.0
    if direction < 0:
        return -1.0
    return 0.0


def _bias_direction(bias: DailyBias) -> float:
    if bias == DailyBias.BULLISH:
        return 1.0
    if bias == DailyBias.BEARISH:
        return -1.0
    return 0.0


def _direction_label(direction: float) -> str:
    if direction > 0:
        return "bullish"
    if direction < 0:
        return "bearish"
    return "neutral"


def _sync_status(candidate_sign: float, timeframe_sign: float) -> str:
    if candidate_sign == 0 or timeframe_sign == 0:
        return "neutral"
    return "aligned" if candidate_sign == timeframe_sign else "opposed"


def compute_directional_alignment(
    context: MarketContext,
    candidate: TradeCandidate,
    features_15m: FeatureSnapshot | None,
    features_5m: FeatureSnapshot | None,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Log-only HTF/LTF directional diagnosis; does not change routing."""
    sign = _direction_sign(candidate.direction)
    directions = {
        "1d": _bias_direction(context.daily_bias),
        "4h": float(context.trend_direction_4h),
        "1h": float(context.trend_direction_1h),
        "15m": _feature_direction(features_15m),
        "5m": _feature_direction(features_5m),
    }
    statuses = {
        timeframe: _sync_status(sign, direction)
        for timeframe, direction in directions.items()
    }

    weights = params.get("alignment_weights", {})
    frame_weights = {
        "1d": float(weights.get("daily_bias", 20)),
        "4h": float(weights.get("regime_4h", 25)),
        "1h": float(weights.get("trend_1h", 20)),
        "15m": float(weights.get("strategy_15m", 25)),
        "5m": float(weights.get("entry_5m", 10)),
    }
    points = {"aligned": 100.0, "neutral": 50.0, "opposed": 0.0}
    total_weight = sum(frame_weights.values())
    score = (
        sum(points[statuses[tf]] * frame_weights[tf] for tf in frame_weights)
        / total_weight
        if total_weight > 0
        else 0.0
    )

    htf_statuses = [statuses[tf] for tf in ("1d", "4h", "1h")]
    htf_opposed = htf_statuses.count("opposed")
    htf_aligned = htf_statuses.count("aligned")
    if htf_opposed >= 2:
        htf_sync = "opposed"
    elif htf_aligned >= 2 and htf_opposed == 0:
        htf_sync = "aligned"
    else:
        htf_sync = "mixed"

    ltf_statuses = [statuses[tf] for tf in ("15m", "5m")]
    if "opposed" in ltf_statuses:
        ltf_sync = "opposed"
    elif all(status == "aligned" for status in ltf_statuses):
        ltf_sync = "aligned"
    else:
        ltf_sync = "mixed"

    if ltf_sync == "opposed":
        recommendation = "VETO"
    elif htf_sync == "aligned" and ltf_sync == "aligned":
        recommendation = "ALLOW"
    else:
        recommendation = "SIZE_DOWN"

    return {
        "candidate_direction": candidate.direction.value,
        "directions": {
            timeframe: _direction_label(direction)
            for timeframe, direction in directions.items()
        },
        "status": statuses,
        "htf_sync": htf_sync,
        "ltf_sync": ltf_sync,
        "directional_score": round(score, 2),
        "recommendation": recommendation,
        "enforced": False,
    }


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
