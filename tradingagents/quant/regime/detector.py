"""Market regime classification from FeatureSnapshot + ParameterManager thresholds."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.types import FeatureSnapshot, Regime


class RegimeDetector:
    def classify(self, features: FeatureSnapshot, params: dict[str, Any]) -> Regime:
        regime_cfg = params.get("regime", {})
        ind = params.get("indicators", {})
        adx_min = float(regime_cfg.get("adx_trend_min", ind.get("adx_trend_threshold", 25)))
        high_p = float(regime_cfg.get("atr_high_percentile", ind.get("atr_high_percentile", 80)))
        low_p = float(regime_cfg.get("atr_low_percentile", ind.get("atr_low_percentile", 20)))

        adx = features.get("adx")
        vol_pct = features.get("volatility_percentile", features.get("atr_percentile", 50.0))
        bull = features.get("ema_bull_stack") >= 1.0
        bear = features.get("ema_bear_stack") >= 1.0
        trend_dir = features.get("trend_direction")

        if vol_pct >= high_p and adx < adx_min:
            return Regime.HIGH_VOLATILITY
        if vol_pct <= low_p and adx < adx_min:
            return Regime.LOW_VOLATILITY
        if adx >= adx_min and (bull or trend_dir > 0):
            return Regime.BULL_TREND
        if adx >= adx_min and (bear or trend_dir < 0):
            return Regime.BEAR_TREND
        return Regime.RANGE

    def composite_tag(self, features: FeatureSnapshot, params: dict[str, Any]) -> str:
        """Two-axis tag: ``{trend_up|trend_down|range}__vol_{low|normal|high}``.

        Uses the same ADX / EMA-stack / ATR-percentile inputs as ``classify()``
        but always emits a composite string suitable for ledger memory keys.
        Existing ``classify()`` is unchanged.
        """
        regime_cfg = params.get("regime", {})
        ind = params.get("indicators", {})
        adx_min = float(regime_cfg.get("adx_trend_min", ind.get("adx_trend_threshold", 25)))
        high_p = float(regime_cfg.get("atr_high_percentile", ind.get("atr_high_percentile", 80)))
        low_p = float(regime_cfg.get("atr_low_percentile", ind.get("atr_low_percentile", 20)))

        adx = features.get("adx")
        vol_pct = features.get("volatility_percentile", features.get("atr_percentile", 50.0))
        bull = features.get("ema_bull_stack") >= 1.0
        bear = features.get("ema_bear_stack") >= 1.0
        trend_dir = features.get("trend_direction")

        if adx >= adx_min and (bull or trend_dir > 0):
            trend = "trend_up"
        elif adx >= adx_min and (bear or trend_dir < 0):
            trend = "trend_down"
        else:
            trend = "range"

        if vol_pct >= high_p:
            vol = "high"
        elif vol_pct <= low_p:
            vol = "low"
        else:
            vol = "normal"

        return f"{trend}__vol_{vol}"
