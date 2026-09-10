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
    updated = candidate.model_copy(deep=True)
    updated.entry_15m = float(candidate.entry)
    close = features.get("close")
    if close <= 0:
        updated.entry_5m_confirmed = False
        return updated, False, features

    if candidate.strategy_name == "liquidity_sweep":
        return _refine_ls_fill(updated, bars_5m, features)

    confirmed = False
    if candidate.direction == TradeDirection.LONG and close >= candidate.entry * 0.999:
        # Prefer a slightly better (lower) fill if price dipped
        updated.entry = min(candidate.entry, close)
        confirmed = close > features.get("ema_fast") or features.get("trend_direction") >= 0
    elif candidate.direction == TradeDirection.SHORT and close <= candidate.entry * 1.001:
        updated.entry = max(candidate.entry, close)
        confirmed = close < features.get("ema_fast") or features.get("trend_direction") <= 0

    updated.entry_5m_confirmed = bool(confirmed)
    risk = abs(updated.entry - updated.stop_loss)
    reward = abs(updated.take_profit - updated.entry)
    updated.risk_reward = (reward / risk) if risk > 0 else 0.0
    return updated, confirmed, features


def _refine_ls_fill(
    candidate: TradeCandidate,
    bars_5m: pd.DataFrame,
    features: FeatureSnapshot,
) -> tuple[TradeCandidate, bool, FeatureSnapshot]:
    """LS3: M5 MSS is already authoritative. Stamp last closed M5 fill only."""
    close = float(features.get("close") or 0.0)
    if bars_5m is not None and not bars_5m.empty:
        close = float(bars_5m.iloc[-1]["Close"])
    if close > 0:
        if candidate.direction == TradeDirection.LONG:
            candidate.entry = min(float(candidate.entry), close)
        else:
            candidate.entry = max(float(candidate.entry), close)
    candidate.entry_5m_confirmed = True
    risk = abs(candidate.entry - candidate.stop_loss)
    reward = abs(candidate.take_profit - candidate.entry)
    candidate.risk_reward = (reward / risk) if risk > 0 else 0.0
    return candidate, True, features
