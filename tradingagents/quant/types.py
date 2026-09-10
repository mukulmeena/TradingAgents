"""Shared enums and lightweight types for the hybrid quant pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Timeframe(str, Enum):
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"


class Regime(str, Enum):
    BULL_TREND = "Bull Trend"
    BEAR_TREND = "Bear Trend"
    RANGE = "Range"
    HIGH_VOLATILITY = "High Volatility"
    LOW_VOLATILITY = "Low Volatility"


class DailyBias(str, Enum):
    BULLISH = "Bullish"
    BEARISH = "Bearish"
    NEUTRAL = "Neutral"


class TradeDirection(str, Enum):
    LONG = "Long"
    SHORT = "Short"
    FLAT = "Flat"


class RoutingTier(str, Enum):
    REJECT = "REJECT"
    LIGHT = "LIGHT"
    FULL = "FULL"


class TrendHealth(str, Enum):
    HEALTHY_TREND = "Healthy Trend"
    HEALTHY_PULLBACK = "Healthy Pullback"
    WEAK = "Weak"
    EXTENDED = "Extended"
    RANGEBOUND = "Rangebound"


# Minutes per bar for aggregation from the 5m base series.
TF_MINUTES: dict[Timeframe, int] = {
    Timeframe.M5: 5,
    Timeframe.M15: 15,
    Timeframe.H1: 60,
    Timeframe.H4: 240,
    Timeframe.D1: 1440,
}

# Higher TFs are always derived from 5m — never fetched separately.
DERIVED_TIMEFRAMES: tuple[Timeframe, ...] = (
    Timeframe.M15,
    Timeframe.H1,
    Timeframe.H4,
    Timeframe.D1,
)


class FeatureSnapshot(BaseModel):
    """Frozen numeric feature set for one timeframe at signal time."""

    timeframe: Timeframe
    as_of: str
    values: dict[str, float] = Field(default_factory=dict)

    def get(self, key: str, default: float = 0.0) -> float:
        return float(self.values.get(key, default))


class MarketContext(BaseModel):
    asset: str
    daily_bias: DailyBias = DailyBias.NEUTRAL
    regime_4h: Regime = Regime.RANGE
    trend_direction_4h: float = 0.0
    trend_1h: TrendHealth = TrendHealth.RANGEBOUND
    trend_direction_1h: float = 0.0
    major_support: float | None = None
    major_resistance: float | None = None
    market_context_score: float = 0.0
    last_updated: str | None = None
    last_candle_times: dict[str, str] = Field(default_factory=dict)
    extras: dict[str, Any] = Field(default_factory=dict)


class ScoreComponents(BaseModel):
    """Per-strategy component scores before weighted aggregation (0–100 each)."""

    values: dict[str, float] = Field(default_factory=dict)


class TradeCandidate(BaseModel):
    strategy_name: str
    direction: TradeDirection
    entry: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    supporting_features: dict[str, float] = Field(default_factory=dict)
    score_components: dict[str, float] = Field(default_factory=dict)
    candidate_score: float = 0.0
    alignment_score: float = 0.0
    timeframe: Timeframe = Timeframe.M15
    invalidation: str = ""
    # 5m refinement (stamped by refine_entry_5m; None = not evaluated)
    entry_5m_confirmed: bool | None = None
    entry_15m: float | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class FinalDecision(BaseModel):
    trade_direction: TradeDirection
    confidence_score: float = Field(ge=0, le=100)
    reasons: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    entry: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    invalidation_conditions: list[str] = Field(default_factory=list)
    agreements: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)


class DebateResult(BaseModel):
    agreements: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    final_confidence: float = Field(ge=0, le=100, default=0.0)


class QuantPipelineResult(BaseModel):
    """Output of the deterministic quant pass before any LLM call."""

    asset: str
    trade_date: str
    asset_class: str
    market_context: MarketContext | None = None
    features_by_tf: dict[str, FeatureSnapshot] = Field(default_factory=dict)
    candidates: list[TradeCandidate] = Field(default_factory=list)
    selected_candidate: TradeCandidate | None = None
    routing_tier: RoutingTier = RoutingTier.REJECT
    rejection_reason: str = ""
    alignment_score: float = 0.0
