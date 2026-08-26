"""Trend Pullback strategy (15M execution TF only)."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.strategies.base import clamp_score, _rr
from tradingagents.quant.types import (
    FeatureSnapshot,
    MarketContext,
    Regime,
    TradeCandidate,
    TradeDirection,
    Timeframe,
)


class TrendPullbackStrategy:
    name = "trend_pullback"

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
        max_pb = float(strat.get("max_pullback_atr", 2.0))
        adx_min = float(ind.get("adx_trend_threshold", 25))
        require_4h = bool(strat.get("require_4h_trend", False))
        require_di = bool(strat.get("require_di_agreement", False))

        close = features_15m.get("close")
        atr = features_15m.get("atr")
        ema_mid = features_15m.get("ema_mid")
        adx = features_15m.get("adx")
        plus_di = features_15m.get("plus_di")
        minus_di = features_15m.get("minus_di")
        if close <= 0 or atr <= 0:
            return None
        if adx < adx_min:
            return None

        htf_bull = market_context.regime_4h == Regime.BULL_TREND
        htf_bear = market_context.regime_4h == Regime.BEAR_TREND
        stack_bull = features_15m.get("ema_bull_stack") >= 1.0
        stack_bear = features_15m.get("ema_bear_stack") >= 1.0
        if require_4h:
            bull, bear = htf_bull, htf_bear
        else:
            bull = htf_bull or stack_bull
            bear = htf_bear or stack_bear
        dist = abs(close - ema_mid) / atr
        if dist > max_pb or dist < 0.15:
            return None

        if bull and close <= ema_mid * 1.002:
            direction = TradeDirection.LONG
            entry = close
            stop = entry - atr_stop * atr
            tp = entry + atr_tp * atr
        elif bear and close >= ema_mid * 0.998:
            direction = TradeDirection.SHORT
            entry = close
            stop = entry + atr_stop * atr
            tp = entry - atr_tp * atr
        else:
            return None

        if require_di:
            if direction == TradeDirection.LONG and plus_di <= minus_di:
                return None
            if direction == TradeDirection.SHORT and minus_di <= plus_di:
                return None

        rr = _rr(entry, stop, tp, direction == TradeDirection.LONG)
        if rr < min_rr:
            return None

        components = {
            "trend_quality": clamp_score(adx * 2),
            "ema_alignment": 90.0 if features_15m.get("ema_bull_stack" if direction == TradeDirection.LONG else "ema_bear_stack") else 40.0,
            "adx_strength": clamp_score(adx * 2.2),
            "volume_confirmation": clamp_score(features_15m.get("volume_ratio") * 50),
            "volatility_quality": clamp_score(100 - abs(features_15m.get("atr_percentile") - 50)),
            "setup_quality": clamp_score(100 - dist * 30),
            "market_structure": 80.0 if market_context.regime_4h in (Regime.BULL_TREND, Regime.BEAR_TREND) else 45.0,
            "sr_alignment": 70.0,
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
                "atr": atr,
                "ema_mid": ema_mid,
                "adx": adx,
                "plus_di": plus_di,
                "minus_di": minus_di,
                "pullback_atr": dist,
                "regime_4h_bull": 1.0 if htf_bull else 0.0,
                "regime_4h_bear": 1.0 if htf_bear else 0.0,
            },
            score_components=components,
            timeframe=Timeframe.M15,
            invalidation=f"Close beyond stop {stop:.4f} or regime flip",
        )
