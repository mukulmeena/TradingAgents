"""Breakout strategy (15M only)."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.strategies.base import clamp_score, _rr
from tradingagents.quant.types import (
    FeatureSnapshot,
    MarketContext,
    TradeCandidate,
    TradeDirection,
    Timeframe,
)


class BreakoutStrategy:
    name = "breakout"

    def generate(
        self,
        features_15m: FeatureSnapshot,
        market_context: MarketContext,
        params: dict[str, Any],
    ) -> TradeCandidate | None:
        ind = params.get("indicators", {})
        risk = params.get("risk", {})
        strat = params.get("strategy", params.get("strategies", {}).get(self.name, {}))
        min_rr = float(risk.get("min_risk_reward", 1.5))
        atr_stop = float(risk.get("atr_stop_multiplier", 1.5))
        atr_tp = float(risk.get("atr_target_multiplier", 3.0))
        vol_mult = float(ind.get("volume_spike_multiplier", 1.5))
        need_vol = bool(strat.get("volume_confirm", True))

        close = features_15m.get("close")
        atr = features_15m.get("atr")
        swing_high = features_15m.get("swing_high")
        swing_low = features_15m.get("swing_low")
        vol_ratio = features_15m.get("volume_ratio")
        if close <= 0 or atr <= 0:
            return None
        if need_vol and vol_ratio < vol_mult:
            return None

        if close > swing_high:
            direction = TradeDirection.LONG
            entry = close
            stop = max(swing_high - atr_stop * atr, entry - atr_stop * atr)
            tp = entry + atr_tp * atr
        elif close < swing_low:
            direction = TradeDirection.SHORT
            entry = close
            stop = min(swing_low + atr_stop * atr, entry + atr_stop * atr)
            tp = entry - atr_tp * atr
        else:
            return None

        rr = _rr(entry, stop, tp, direction == TradeDirection.LONG)
        if rr < min_rr:
            return None

        components = {
            "trend_quality": clamp_score(features_15m.get("adx") * 2),
            "ema_alignment": 75.0 if features_15m.get("trend_direction") * (1 if direction == TradeDirection.LONG else -1) > 0 else 40.0,
            "adx_strength": clamp_score(features_15m.get("adx") * 2),
            "volume_confirmation": clamp_score(vol_ratio * 40),
            "volatility_quality": clamp_score(features_15m.get("atr_percentile")),
            "setup_quality": 85.0,
            "market_structure": 70.0,
            "sr_alignment": 80.0,
        }
        return TradeCandidate(
            strategy_name=self.name,
            direction=direction,
            entry=entry,
            stop_loss=stop,
            take_profit=tp,
            risk_reward=rr,
            supporting_features={
                "close": close,
                "swing_high": swing_high,
                "swing_low": swing_low,
                "volume_ratio": vol_ratio,
            },
            score_components=components,
            timeframe=Timeframe.M15,
            invalidation=f"Reclaim of broken level; stop {stop:.4f}",
        )
