"""Quant pipeline orchestrator — deterministic pass before any LLM call."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tradingagents.quant.data import load_mtf_ohlcv
from tradingagents.quant.entry_refinement import refine_entry_5m
from tradingagents.quant.features.engine import FeatureEngine
from tradingagents.quant.market_context.alignment import (
    apply_alignment_gate,
    compute_alignment_score,
    compute_directional_alignment,
    strategy_alignment_mode,
)
from tradingagents.quant.market_context.pipeline import MarketContextPipeline
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.scoring.engine import CandidateQualityScorer
from tradingagents.quant.scoring.router import CandidateRouter
from tradingagents.quant.strategies.engine import StrategyEngine
from tradingagents.quant.structure.engine import StructureEngine
from tradingagents.quant.structure.setup import SetupBook, advance_setup_book
from tradingagents.quant.types import (
    QuantPipelineResult,
    RoutingTier,
    Timeframe,
    TradeCandidate,
)


class QuantPipeline:
    """Market Data(5m) → Aggregate → Context → Features → Strategies → Score → Route."""

    def __init__(
        self,
        parameter_manager: ParameterManager | None = None,
        feature_engine: FeatureEngine | None = None,
        market_context_pipeline: MarketContextPipeline | None = None,
        strategy_engine: StrategyEngine | None = None,
        scorer: CandidateQualityScorer | None = None,
        router: CandidateRouter | None = None,
    ):
        self.params = parameter_manager or ParameterManager()
        self.features = feature_engine or FeatureEngine()
        self.context_pipeline = market_context_pipeline or MarketContextPipeline(
            feature_engine=self.features
        )
        self.strategies = strategy_engine or StrategyEngine()
        self.structure_engine = StructureEngine()
        self.scorer = scorer or CandidateQualityScorer()
        self.router = router or CandidateRouter()

    def run(
        self,
        symbol: str,
        trade_date: str,
        asset_class: str = "stocks",
        *,
        refine_entry: bool = True,
    ) -> QuantPipelineResult:
        params = self.params.load(asset_class, symbol=symbol)
        frames = load_mtf_ohlcv(symbol, trade_date)
        features_by_tf = self.features.compute_mtf(frames, params)

        context = self.context_pipeline.build(
            symbol, frames, features_by_tf, params
        )
        structure = self.structure_engine.build(frames, params)
        if context is not None:
            context = context.model_copy(deep=True)
            extras = dict(context.extras or {})
            extras["structure"] = structure.to_journal()
            book, _ = advance_setup_book(SetupBook(), structure, params)
            extras["setup"] = book.primary().to_dict()
            extras["setups"] = book.to_dicts()
            context.extras = extras

        features_15m = features_by_tf.get(Timeframe.M15)
        if features_15m is None or not features_15m.values:
            return QuantPipelineResult(
                asset=symbol,
                trade_date=trade_date,
                asset_class=asset_class,
                market_context=context,
                features_by_tf={k.value: v for k, v in features_by_tf.items()},
                routing_tier=RoutingTier.REJECT,
                rejection_reason="No 15m features available (insufficient 5m history)",
            )

        raw_candidates = self.strategies.generate(features_15m, context, params)
        scored: list[TradeCandidate] = []
        for cand in raw_candidates:
            # Preliminary alignment without 5m confirmation
            align = compute_alignment_score(context, cand, features_15m, params)
            cand.alignment_score = align
            cand.candidate_score = self.scorer.score(cand, params, alignment_score=align)
            scored.append(cand)

        if not scored:
            return QuantPipelineResult(
                asset=symbol,
                trade_date=trade_date,
                asset_class=asset_class,
                market_context=context,
                features_by_tf={k.value: v for k, v in features_by_tf.items()},
                candidates=[],
                routing_tier=RoutingTier.REJECT,
                rejection_reason="No strategy produced a candidate setup",
                alignment_score=compute_alignment_score(context, None, features_15m, params),
            )

        scored.sort(key=lambda c: c.candidate_score, reverse=True)
        best = scored[0]

        if refine_entry and Timeframe.M5 in frames:
            best, confirmed, feat_5m = refine_entry_5m(
                best, frames[Timeframe.M5], params, self.features
            )
            features_by_tf[Timeframe.M5] = feat_5m
            align = compute_alignment_score(
                context, best, features_15m, params, entry_5m_confirmed=confirmed
            )
            best.alignment_score = align
            best.candidate_score = self.scorer.score(best, params, alignment_score=align)

        tier = self.router.route(
            best.candidate_score, params, strategy=best.strategy_name
        )
        rejection = ""
        feat_5m = features_by_tf.get(Timeframe.M5)
        if context is not None:
            directional = compute_directional_alignment(
                context, best, features_15m, feat_5m, params
            )
            align_reject = apply_alignment_gate(
                directional,
                strategy_alignment_mode(best.strategy_name, params),
            )
            if align_reject:
                tier = RoutingTier.REJECT
                rejection = align_reject
        if tier == RoutingTier.REJECT and not rejection:
            scoring = params.get("scoring", {}) or {}
            strat_cfg = (
                (params.get("strategies") or {}).get(best.strategy_name, {}) or {}
            )
            floor = (
                strat_cfg["reject_below"]
                if "reject_below" in strat_cfg
                else scoring.get("reject_below", 65)
            )
            ceiling = (
                strat_cfg["reject_above"]
                if "reject_above" in strat_cfg
                else scoring.get("reject_above", 0)
            )
            ceiling = float(ceiling or 0)
            score = float(best.candidate_score)
            if ceiling > 0 and score >= ceiling:
                rejection = (
                    f"Best candidate score {score:.1f} at/above "
                    f"reject_above {ceiling:g}"
                )
            else:
                rejection = (
                    f"Best candidate score {score:.1f} below "
                    f"reject threshold {float(floor):g}"
                )

        return QuantPipelineResult(
            asset=symbol,
            trade_date=trade_date,
            asset_class=asset_class,
            market_context=context,
            features_by_tf={k.value: v for k, v in features_by_tf.items()},
            candidates=scored,
            selected_candidate=best if tier != RoutingTier.REJECT else best,
            routing_tier=tier,
            rejection_reason=rejection,
            alignment_score=best.alignment_score,
        )


def default_quant_config_dir() -> str:
    return str(Path(__file__).resolve().parent / "config")


_ENTRY_5M_KEYS = ("close", "ema_fast", "trend_direction")


def entry_5m_refinement_payload(
    result: QuantPipelineResult,
) -> dict[str, Any] | None:
    """Compact 5m confirm block for LLM — not a full feature dump."""
    cand = result.selected_candidate
    if cand is None:
        return None
    feat = result.features_by_tf.get("5m")
    values = feat.values if feat is not None else {}
    entry_before = (
        float(cand.entry_15m) if cand.entry_15m is not None else float(cand.entry)
    )
    out: dict[str, Any] = {
        "confirmed": cand.entry_5m_confirmed,
        "entry_before": round(entry_before, 6),
        "entry_after": round(float(cand.entry), 6),
    }
    for key in _ENTRY_5M_KEYS:
        if key in values:
            out[key] = values[key]
    return out


def build_agent_context_payload(
    result: QuantPipelineResult,
    *,
    sentiment_cache: dict[str, Any] | None = None,
    alt_data_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Structured summary for LLM agents — never includes raw OHLCV."""
    cand = result.selected_candidate
    ctx = result.market_context
    payload: dict[str, Any] = {
        "asset": result.asset,
        "trade_date": result.trade_date,
        "asset_class": result.asset_class,
        "routing_tier": result.routing_tier.value,
        "alignment_score": result.alignment_score,
        "market_context": ctx.model_dump() if ctx else None,
        "selected_candidate": cand.model_dump() if cand else None,
        "feature_summary_15m": (
            result.features_by_tf.get("15m").values
            if "15m" in result.features_by_tf
            else {}
        ),
        "candidate_scores": [
            {
                "strategy": c.strategy_name,
                "score": c.candidate_score,
                "direction": c.direction.value,
            }
            for c in result.candidates
        ],
    }
    entry_5m = entry_5m_refinement_payload(result)
    if entry_5m is not None:
        payload["entry_5m_refinement"] = entry_5m
    if sentiment_cache:
        payload["sentiment_cache"] = sentiment_cache
    if alt_data_cache:
        payload["alt_data_cache"] = alt_data_cache
    return payload
