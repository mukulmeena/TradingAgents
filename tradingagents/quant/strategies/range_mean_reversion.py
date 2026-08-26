"""Range Mean Reversion strategy (15M only)."""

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


class RangeMeanReversionStrategy:
    name = "range_mean_reversion"

    def generate(
        self,
        features_15m: FeatureSnapshot,
        market_context: MarketContext,
        params: dict[str, Any],
    ) -> TradeCandidate | None:
        risk = params.get("risk", {})
        strat = params.get("strategy", params.get("strategies", {}).get(self.name, {}))
        min_rr = float(risk.get("min_risk_reward", 1.5))
        max_adx = float(strat.get("max_adx", 20))
        use_bb = bool(strat.get("use_bollinger_extreme", False))
        touch_tol = float(
            strat.get("touch_tolerance_atr", 0.15 if use_bb else 0.3)
        )
        if use_bb:
            atr_stop = float(strat.get("atr_stop_multiplier", 1.0))
        else:
            atr_stop = float(risk.get("atr_stop_multiplier", 1.5))

        close = features_15m.get("close")
        atr = features_15m.get("atr")
        support = features_15m.get("support")
        resistance = features_15m.get("resistance")
        bb_mid = features_15m.get("bb_mid") or features_15m.get("sr_mid")
        bb_lower = features_15m.get("bb_lower")
        bb_upper = features_15m.get("bb_upper")
        adx = features_15m.get("adx")
        if close <= 0 or atr <= 0:
            return None
        if adx > max_adx and market_context.regime_4h not in (
            Regime.RANGE,
            Regime.LOW_VOLATILITY,
        ):
            return None

        direction: TradeDirection | None = None
        entry = close
        stop = 0.0
        tp = 0.0
        extreme = 0.0

        bb_ok = (
            use_bb
            and bb_lower > 0
            and bb_upper > bb_lower
            and bb_mid > 0
        )
        if bb_ok:
            if features_15m.get("bb_squeeze") >= 1.0:
                return None
            near_lower = close <= bb_lower + touch_tol * atr
            near_upper = close >= bb_upper - touch_tol * atr
            if near_lower:
                direction = TradeDirection.LONG
                extreme = bb_lower
                stop = bb_lower - atr_stop * atr
                tp = bb_mid
            elif near_upper:
                direction = TradeDirection.SHORT
                extreme = bb_upper
                stop = bb_upper + atr_stop * atr
                tp = bb_mid
        else:
            if resistance <= support:
                return None
            near_support = abs(close - support) <= touch_tol * atr
            near_resist = abs(close - resistance) <= touch_tol * atr
            if near_support:
                direction = TradeDirection.LONG
                extreme = support
                stop = support - atr_stop * atr
                tp = bb_mid
            elif near_resist:
                direction = TradeDirection.SHORT
                extreme = resistance
                stop = resistance + atr_stop * atr
                tp = bb_mid

        if direction is None:
            return None

        rr = _rr(entry, stop, tp, direction == TradeDirection.LONG)
        if rr < min_rr:
            return None

        components = {
            "trend_quality": clamp_score(100 - adx * 3),
            "ema_alignment": 50.0,
            "adx_strength": clamp_score(100 - adx * 2),
            "volume_confirmation": clamp_score(features_15m.get("volume_ratio") * 40),
            "volatility_quality": 70.0 if features_15m.get("volatility_regime") <= 0 else 40.0,
            "setup_quality": 85.0,
            "market_structure": 80.0 if market_context.regime_4h == Regime.RANGE else 50.0,
            "sr_alignment": 90.0,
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
                "support": support,
                "resistance": resistance,
                "bb_lower": bb_lower,
                "bb_upper": bb_upper,
                "bb_mid": bb_mid,
                "extreme": extreme,
                "atr_stop_mult": atr_stop,
                "adx": adx,
            },
            score_components=components,
            timeframe=Timeframe.M15,
            invalidation=f"Break of range extreme; stop {stop:.4f}",
        )
