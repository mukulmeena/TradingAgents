"""Route candidates to LLM agent tiers by score."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.types import RoutingTier


class CandidateRouter:
    def route(
        self,
        score: float,
        params: dict[str, Any],
        *,
        strategy: str | None = None,
    ) -> RoutingTier:
        scoring = params.get("scoring", {})
        reject_below = float(scoring.get("reject_below", 65))
        # Optional upper reject (e.g. PAXG 75+ scores inverted in bt-p5-3m-alts-v4/v5).
        # 0 / missing = disabled. Per-strategy overrides when set (VE score band).
        reject_above = float(scoring.get("reject_above", 0) or 0)
        # Per-strategy floor/ceiling override asset defaults when set.
        if strategy:
            strat_cfg = (params.get("strategies") or {}).get(strategy) or {}
            if "reject_below" in strat_cfg:
                reject_below = float(strat_cfg["reject_below"])
            if "reject_above" in strat_cfg:
                reject_above = float(strat_cfg["reject_above"] or 0)
        full_at = float(scoring.get("full_team_at", 80))
        if score < reject_below:
            return RoutingTier.REJECT
        if reject_above > 0 and score >= reject_above:
            return RoutingTier.REJECT
        if score >= full_at:
            return RoutingTier.FULL
        return RoutingTier.LIGHT
