"""Signal Generation Service — runs only on 15m candle close."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from typing import Any

from tradingagents.live.runtime.asset_state import AssetRuntime, OpenPosition
from tradingagents.live.runtime.events import CandleCloseEvent
from tradingagents.live.runtime.console import console
from tradingagents.quant.data import aggregate_ohlcv
from tradingagents.quant.entry_refinement import refine_entry_5m
from tradingagents.quant.features.engine import FeatureEngine
from tradingagents.quant.market_context.alignment import compute_alignment_score
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.pipeline import build_agent_context_payload
from tradingagents.quant.scoring.engine import CandidateQualityScorer
from tradingagents.quant.scoring.router import CandidateRouter
from tradingagents.quant.strategies.engine import StrategyEngine
from tradingagents.quant.types import (
    MarketContext,
    QuantPipelineResult,
    RoutingTier,
    Timeframe,
    TradeCandidate,
)

logger = logging.getLogger(__name__)

LLMInvoker = Callable[[QuantPipelineResult, AssetRuntime, dict[str, Any]], dict[str, Any] | None]


class SignalGenerationService:
    """15m-only setups. Never recalculates HTF context — reads cache."""

    def __init__(
        self,
        assets: dict[str, AssetRuntime],
        *,
        params: ParameterManager | None = None,
        feature_engine: FeatureEngine | None = None,
        strategy_engine: StrategyEngine | None = None,
        scorer: CandidateQualityScorer | None = None,
        router: CandidateRouter | None = None,
        llm_invoker: LLMInvoker | None = None,
        open_on_approve: bool = True,
        default_size: float = 1.0,
        graph_config: dict[str, Any] | None = None,
    ):
        self.assets = assets
        self.params = params or ParameterManager()
        self.features = feature_engine or FeatureEngine()
        self.strategies = strategy_engine or StrategyEngine()
        self.scorer = scorer or CandidateQualityScorer()
        self.router = router or CandidateRouter()
        self.llm_invoker = llm_invoker
        self.open_on_approve = open_on_approve
        self.default_size = default_size
        self.graph_config = graph_config or {}

    def on_candle_close(self, event: CandleCloseEvent) -> None:
        if event.timeframe != Timeframe.M15:
            return
        runtime = self.assets.get(event.asset.upper())
        if runtime is None:
            return
        self.generate(runtime)

    def generate(self, runtime: AssetRuntime) -> QuantPipelineResult | None:
        result: QuantPipelineResult | None = None
        best: TradeCandidate | None = None
        tier: RoutingTier | None = None

        with runtime.lock:
            if runtime.bars_5m is None or runtime.bars_5m.empty:
                logger.warning("Signal skip %s: no 5m bars", runtime.asset)
                return None

            params = self.params.load(runtime.asset_class)
            bars_15m = aggregate_ohlcv(runtime.bars_5m, Timeframe.M15)
            features_15m = self.features.compute(bars_15m, Timeframe.M15, params)
            runtime.set_features(Timeframe.M15, features_15m)

            context = runtime.get_context()
            if context is None:
                from tradingagents.live.runtime.market_context_service import (
                    MarketContextService,
                )

                MarketContextService(
                    {runtime.asset: runtime}, self.params, self.features
                ).refresh(runtime)
                context = runtime.get_context()
            if context is None:
                context = MarketContext(asset=runtime.asset)

            candidates = self.strategies.generate(features_15m, context, params)
            scored: list[TradeCandidate] = []
            for cand in candidates:
                align = compute_alignment_score(context, cand, features_15m, params)
                cand.alignment_score = align
                cand.candidate_score = self.scorer.score(
                    cand, params, alignment_score=align
                )
                scored.append(cand)

            if not scored:
                result = QuantPipelineResult(
                    asset=runtime.asset,
                    trade_date=runtime.last_candle_times.get("15m", ""),
                    asset_class=runtime.asset_class,
                    market_context=context,
                    features_by_tf={"15m": features_15m},
                    routing_tier=RoutingTier.REJECT,
                    rejection_reason="No strategy produced a candidate setup",
                )
                runtime.journal.append(
                    {"event": "signal_reject", "reason": result.rejection_reason}
                )
                logger.debug("No candidates for %s on 15m close", runtime.asset)
                console(f"Signal {runtime.asset}: no setup")
                return result

            scored.sort(key=lambda c: c.candidate_score, reverse=True)
            best = scored[0]
            best, confirmed, feat_5m = refine_entry_5m(
                best, runtime.bars_5m, params, self.features
            )
            runtime.set_features(Timeframe.M5, feat_5m)
            align = compute_alignment_score(
                context, best, features_15m, params, entry_5m_confirmed=confirmed
            )
            best.alignment_score = align
            best.candidate_score = self.scorer.score(best, params, alignment_score=align)
            tier = self.router.route(best.candidate_score, params)

            result = QuantPipelineResult(
                asset=runtime.asset,
                trade_date=runtime.last_candle_times.get("15m", ""),
                asset_class=runtime.asset_class,
                market_context=context,
                features_by_tf={"15m": features_15m, "5m": feat_5m},
                candidates=scored,
                selected_candidate=best,
                routing_tier=tier,
                rejection_reason=(
                    f"Score {best.candidate_score:.1f} below threshold"
                    if tier == RoutingTier.REJECT
                    else ""
                ),
                alignment_score=best.alignment_score,
            )

            runtime.journal.append(
                {
                    "event": "signal_candidate",
                    "strategy": best.strategy_name,
                    "score": best.candidate_score,
                    "tier": tier.value,
                    "direction": best.direction.value,
                    "entry": best.entry,
                    "stop": best.stop_loss,
                    "tp": best.take_profit,
                }
            )

            if tier == RoutingTier.REJECT:
                console(
                    f"Signal {runtime.asset}: REJECT score={best.candidate_score:.1f} "
                    f"({best.strategy_name} {best.direction.value})"
                )
                return result

        # LLM outside lock so PositionManagement can still run on this asset
        if result is not None and tier is not None and tier != RoutingTier.REJECT:
            console(
                f"Signal {runtime.asset}: {tier.value} score={best.candidate_score:.1f} "
                f"{best.strategy_name} {best.direction.value} @ {best.entry:.2f}"
            )

        final_state = None
        payload: dict[str, Any] | None = None
        if result is not None and tier != RoutingTier.REJECT:
            with runtime.lock:
                sentiment = dict(runtime.sentiment_cache)
                alt = dict(runtime.alt_data_cache)
            payload = build_agent_context_payload(
                result, sentiment_cache=sentiment or None, alt_data_cache=alt or None
            )
            if self.llm_invoker is not None:
                final_state = self.llm_invoker(result, runtime, payload)
            # Persist qualified-signal report (with or without LLM)
            from tradingagents.live.runtime.persistence import write_signal_decision_report

            write_signal_decision_report(
                runtime, result_payload=payload, final_state=final_state
            )

        if (
            result is not None
            and best is not None
            and tier is not None
            and tier != RoutingTier.REJECT
            and self.open_on_approve
            and self._decision_approves(final_state, best)
        ):
            with runtime.lock:
                if not runtime.positions:
                    pos = OpenPosition(
                        position_id=uuid.uuid4().hex[:12],
                        asset=runtime.asset,
                        direction=best.direction.value,
                        entry=best.entry,
                        stop_loss=best.stop_loss,
                        take_profit=best.take_profit,
                        size=self.default_size,
                        opened_at=runtime.last_candle_times.get("15m", ""),
                        strategy_name=best.strategy_name,
                        invalidation=best.invalidation,
                    )
                    runtime.positions.append(pos)
                    runtime.journal.append(
                        {
                            "event": "position_opened",
                            "position_id": pos.position_id,
                            "direction": pos.direction,
                            "entry": pos.entry,
                            "stop": pos.stop_loss,
                            "tp": pos.take_profit,
                        }
                    )
                    console(
                        f"Position OPEN {runtime.asset} {pos.direction} "
                        f"@ {pos.entry:.2f} SL={pos.stop_loss:.2f} TP={pos.take_profit:.2f} "
                        f"score={best.candidate_score:.1f} tier={tier.value}"
                    )
        return result

    @staticmethod
    def _decision_approves(final_state: dict[str, Any] | None, candidate: TradeCandidate) -> bool:
        if final_state is None:
            # No LLM configured — open on score gate alone
            return True
        text = (final_state.get("final_trade_decision") or "").lower()
        if any(
            w in text
            for w in (
                "reject",
                "no trade",
                "do not",
                "trade direction**: flat",
                "trade direction: flat",
                "direction: flat",
                "**flat**",
            )
        ):
            return False
        if "flat" in text and "long" not in text and "short" not in text:
            return False
        return True
