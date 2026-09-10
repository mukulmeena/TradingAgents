"""Candidate quality scoring — weighted components → 0–100."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.types import TradeCandidate


class CandidateQualityScorer:
    """Independent of strategy implementations; strategies only supply components."""

    DEFAULT_WEIGHTS = {
        "trend_quality": 0.12,
        "ema_alignment": 0.12,
        "adx_strength": 0.10,
        "volume_confirmation": 0.10,
        "volatility_quality": 0.10,
        "setup_quality": 0.14,
        "market_structure": 0.10,
        "sr_alignment": 0.07,
        "timeframe_alignment": 0.15,
    }

    def score(
        self,
        candidate: TradeCandidate,
        params: dict[str, Any],
        *,
        alignment_score: float = 0.0,
    ) -> float:
        weights = {
            **self.DEFAULT_WEIGHTS,
            **(params.get("scoring", {}).get("weights") or {}),
        }
        strat_name = candidate.strategy_name
        strat_cfg = (params.get("strategies") or {}).get(strat_name) or {}
        scoped = params.get("strategy") or {}
        extra = (strat_cfg.get("scoring") or {}).get("weights") or (
            (scoped.get("scoring") or {}).get("weights") if isinstance(scoped, dict) else None
        )
        if extra:
            weights = {**weights, **extra}
        components = dict(candidate.score_components)
        components["timeframe_alignment"] = float(alignment_score)

        total_w = 0.0
        weighted = 0.0
        for key, weight in weights.items():
            w = float(weight)
            if w <= 0:
                continue
            val = float(components.get(key, 50.0))
            weighted += val * w
            total_w += w
        if total_w <= 0:
            return 0.0
        return max(0.0, min(100.0, weighted / total_w))
