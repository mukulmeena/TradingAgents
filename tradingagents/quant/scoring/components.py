"""Reusable score component helpers (kept independent of strategy classes)."""

from __future__ import annotations

from tradingagents.quant.types import FeatureSnapshot


def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(x)))


def trend_quality(features: FeatureSnapshot) -> float:
    return clamp(features.get("adx") * 2.0)


def ema_alignment_score(features: FeatureSnapshot, long: bool) -> float:
    key = "ema_bull_stack" if long else "ema_bear_stack"
    return 90.0 if features.get(key) >= 1.0 else 40.0


def volume_confirmation(features: FeatureSnapshot) -> float:
    return clamp(features.get("volume_ratio") * 50.0)
