"""Optional 5M entry refinement — never generates independent signals."""

from __future__ import annotations

from typing import Any

import pandas as pd

from tradingagents.quant.features.engine import FeatureEngine
from tradingagents.quant.types import (
    FeatureSnapshot,
    Timeframe,
    TradeCandidate,
    TradeDirection,
)


def refine_entry_5m(
    candidate: TradeCandidate,
    bars_5m: pd.DataFrame,
    params: dict[str, Any],
    feature_engine: FeatureEngine | None = None,
) -> tuple[TradeCandidate, bool, FeatureSnapshot]:
    """Tighten entry using the latest closed 5m candle after a valid 15M setup.

    Returns (possibly updated candidate, confirmed flag, 5m features).
    """
    engine = feature_engine or FeatureEngine()
    features = engine.compute(bars_5m, Timeframe.M5, params)
    close = features.get("close")
    if close <= 0:
        return candidate, False, features

    confirmed = False
    updated = candidate.model_copy(deep=True)
    if candidate.direction == TradeDirection.LONG and close >= candidate.entry * 0.999:
        # Prefer a slightly better (lower) fill if price dipped
        updated.entry = min(candidate.entry, close)
        confirmed = close > features.get("ema_fast") or features.get("trend_direction") >= 0
    elif candidate.direction == TradeDirection.SHORT and close <= candidate.entry * 1.001:
        updated.entry = max(candidate.entry, close)
        confirmed = close < features.get("ema_fast") or features.get("trend_direction") <= 0

    # Recalculate RR with refined entry
    risk = abs(updated.entry - updated.stop_loss)
    reward = abs(updated.take_profit - updated.entry)
    updated.risk_reward = (reward / risk) if risk > 0 else 0.0
    return updated, confirmed, features
