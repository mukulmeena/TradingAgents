"""Volatility Expansion strategy (15M only)."""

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


class VolatilityExpansionStrategy:
    name = "volatility_expansion"

    def generate(
        self,
        features_15m: FeatureSnapshot,
        market_context: MarketContext,
        params: dict[str, Any],
    ) -> TradeCandidate | None:
        risk = params.get("risk", {})
        strat = params.get("strategy", params.get("strategies", {}).get(self.name, {}))
        min_rr = float(risk.get("min_risk_reward", 1.5))
        atr_stop = float(risk.get("atr_stop_multiplier", 1.5))
        atr_tp = float(risk.get("atr_target_multiplier", 3.0))
        expansion_mult = float(strat.get("expansion_atr_mult", 1.2))

        close = features_15m.get("close")
        atr = features_15m.get("atr")
        bb_mid = features_15m.get("bb_mid")
        squeeze = features_15m.get("bb_squeeze")
        vol_pct = features_15m.get("volatility_percentile")
        if close <= 0 or atr <= 0:
            return None

        # Prefer post-squeeze expansion, or rising vol percentile
        expanding = squeeze < 1.0 and vol_pct >= 55
        if not expanding and squeeze >= 1.0:
            return None
        if abs(close - bb_mid) < expansion_mult * atr * 0.5:
            return None

        if close > bb_mid:
            direction = TradeDirection.LONG
            entry = close
            stop = entry - atr_stop * atr
            tp = entry + atr_tp * atr
        else:
            direction = TradeDirection.SHORT
            entry = close
            stop = entry + atr_stop * atr
            tp = entry - atr_tp * atr

        # Optional side allowlist (e.g. prop gold: short-only VE).
        allow_raw = strat.get("allow_sides")
        if allow_raw is not None:
            allow = {str(s).strip().lower() for s in allow_raw}
            side = "long" if direction == TradeDirection.LONG else "short"
            if side not in allow:
                return None

        rr = _rr(entry, stop, tp, direction == TradeDirection.LONG)
        if rr < min_rr:
            return None

        components = {
            "trend_quality": clamp_score(features_15m.get("adx") * 1.8),
            "ema_alignment": 60.0,
            "adx_strength": clamp_score(features_15m.get("adx") * 2),
            "volume_confirmation": clamp_score(features_15m.get("volume_ratio") * 45),
            "volatility_quality": clamp_score(vol_pct),
            "setup_quality": 80.0 if expanding else 55.0,
            "market_structure": 65.0,
            "sr_alignment": 55.0,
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
                "bb_mid": bb_mid,
                "bb_squeeze": squeeze,
                "volatility_percentile": vol_pct,
            },
            score_components=components,
            timeframe=Timeframe.M15,
            invalidation=f"Return inside squeeze mid; stop {stop:.4f}",
        )
