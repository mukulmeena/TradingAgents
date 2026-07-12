"""Route candidates to LLM agent tiers by score."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.types import RoutingTier


class CandidateRouter:
    def route(self, score: float, params: dict[str, Any]) -> RoutingTier:
        scoring = params.get("scoring", {})
        reject_below = float(scoring.get("reject_below", 65))
        full_at = float(scoring.get("full_team_at", 80))
        if score < reject_below:
            return RoutingTier.REJECT
        if score >= full_at:
            return RoutingTier.FULL
        return RoutingTier.LIGHT
