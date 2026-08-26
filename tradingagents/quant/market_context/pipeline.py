"""Market Context Pipeline — higher TF analysis cached per asset."""

from __future__ import annotations

from typing import Any

import pandas as pd

from tradingagents.quant.data import last_candle_time
from tradingagents.quant.features.engine import FeatureEngine
from tradingagents.quant.market_context.cache import MarketContextCache, get_market_context_cache
from tradingagents.quant.regime.detector import RegimeDetector
from tradingagents.quant.types import (
    DailyBias,
    FeatureSnapshot,
    MarketContext,
    Timeframe,
    TrendHealth,
)


class MarketContextPipeline:
    def __init__(
        self,
        feature_engine: FeatureEngine | None = None,
        regime_detector: RegimeDetector | None = None,
        cache: MarketContextCache | None = None,
    ):
        self.feature_engine = feature_engine or FeatureEngine()
        self.regime_detector = regime_detector or RegimeDetector()
        self.cache = cache or get_market_context_cache()

    def _daily_bias(self, features: FeatureSnapshot) -> DailyBias:
        if features.get("ema_bull_stack") >= 1.0 and features.get("trend_direction") > 0:
            return DailyBias.BULLISH
        if features.get("ema_bear_stack") >= 1.0 and features.get("trend_direction") < 0:
            return DailyBias.BEARISH
        td = features.get("trend_direction")
        if td > 0:
            return DailyBias.BULLISH
        if td < 0:
            return DailyBias.BEARISH
        return DailyBias.NEUTRAL

    @staticmethod
    def _trend_direction(features: FeatureSnapshot) -> float:
        """Normalize a closed-timeframe trend direction to -1 / 0 / +1."""
        direction = features.get("trend_direction")
        if direction > 0:
            return 1.0
        if direction < 0:
            return -1.0
        return 0.0

    def _trend_1h(self, features: FeatureSnapshot, params: dict[str, Any]) -> TrendHealth:
        adx = features.get("adx")
        adx_min = float(params.get("indicators", {}).get("adx_trend_threshold", 25))
        slope = features.get("ema_mid_slope")
        atr = features.get("atr") or 1.0
        dist_mid = abs(features.get("close") - features.get("ema_mid"))
        if adx < adx_min * 0.7:
            return TrendHealth.RANGEBOUND
        if dist_mid > 2.5 * atr:
            return TrendHealth.EXTENDED
        if adx >= adx_min and abs(slope) > 0 and dist_mid < 1.2 * atr:
            return TrendHealth.HEALTHY_PULLBACK if dist_mid > 0.3 * atr else TrendHealth.HEALTHY_TREND
        if adx < adx_min:
            return TrendHealth.WEAK
        return TrendHealth.HEALTHY_TREND

    def _context_score(
        self,
        bias: DailyBias,
        regime_label: str,
        trend: TrendHealth,
    ) -> float:
        score = 50.0
        if bias != DailyBias.NEUTRAL:
            score += 15.0
        if "Trend" in regime_label:
            score += 15.0
        if trend in (TrendHealth.HEALTHY_TREND, TrendHealth.HEALTHY_PULLBACK):
            score += 20.0
        elif trend == TrendHealth.WEAK:
            score -= 10.0
        return max(0.0, min(100.0, score))

    def build(
        self,
        asset: str,
        frames: dict[Timeframe, pd.DataFrame],
        features_by_tf: dict[Timeframe, FeatureSnapshot],
        params: dict[str, Any],
        *,
        force_refresh: bool = False,
    ) -> MarketContext:
        candle_times = {
            tf.value: last_candle_time(frames[tf]) or ""
            for tf in (Timeframe.D1, Timeframe.H4, Timeframe.H1)
            if tf in frames
        }
        if not force_refresh and not self.cache.should_refresh(asset, candle_times):
            cached = self.cache.get(asset)
            if cached is not None:
                return cached

        f_d1 = features_by_tf.get(Timeframe.D1) or FeatureSnapshot(timeframe=Timeframe.D1, as_of="")
        f_4h = features_by_tf.get(Timeframe.H4) or FeatureSnapshot(timeframe=Timeframe.H4, as_of="")
        f_1h = features_by_tf.get(Timeframe.H1) or FeatureSnapshot(timeframe=Timeframe.H1, as_of="")

        bias = self._daily_bias(f_d1)
        regime = self.regime_detector.classify(f_4h, params)
        trend = self._trend_1h(f_1h, params)

        ctx = MarketContext(
            asset=asset.upper(),
            daily_bias=bias,
            regime_4h=regime,
            trend_direction_4h=self._trend_direction(f_4h),
            trend_1h=trend,
            trend_direction_1h=self._trend_direction(f_1h),
            major_support=f_d1.get("support") or None,
            major_resistance=f_d1.get("resistance") or None,
            market_context_score=self._context_score(bias, regime.value, trend),
            last_candle_times={k: v for k, v in candle_times.items() if v},
        )
        self.cache.put(ctx)
        return ctx
