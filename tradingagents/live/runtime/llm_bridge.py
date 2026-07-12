"""Bridge qualified candidates to hybrid LLM agents (live path only)."""

from __future__ import annotations

import logging
from typing import Any

from tradingagents.graph.hybrid_setup import HybridGraphSetup
from tradingagents.graph.propagation import Propagator
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.live.config import DEFAULT_ANALYSTS
from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.console import console
from tradingagents.quant.pipeline import build_agent_context_payload
from tradingagents.quant.types import QuantPipelineResult, RoutingTier

logger = logging.getLogger(__name__)


class HybridLLMBridge:
    """Invoke hybrid agent graph for LIGHT/FULL tiers without re-running quant."""

    def __init__(self, config: dict[str, Any], *, debug: bool = False):
        self.config = config
        self.debug = debug
        # Reuse LLM clients from a graph instance (research graph unused for invoke)
        self._graph = TradingAgentsGraph(
            selected_analysts=DEFAULT_ANALYSTS,
            debug=debug,
            config=config,
        )
        self._hybrid_setup = HybridGraphSetup(
            self._graph.quick_thinking_llm,
            self._graph.deep_thinking_llm,
        )
        self._propagator = Propagator(
            max_recur_limit=config.get("max_recur_limit", 100)
        )

    def __call__(
        self,
        result: QuantPipelineResult,
        runtime: AssetRuntime,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if result.routing_tier == RoutingTier.REJECT:
            return None
        if payload is None:
            with runtime.lock:
                sentiment = dict(runtime.sentiment_cache)
                alt = dict(runtime.alt_data_cache)
            payload = build_agent_context_payload(
                result,
                sentiment_cache=sentiment or None,
                alt_data_cache=alt or None,
            )
        else:
            # Ensure live caches are present even if caller built a bare payload
            with runtime.lock:
                if "sentiment_cache" not in payload and runtime.sentiment_cache:
                    payload["sentiment_cache"] = dict(runtime.sentiment_cache)
                if "alt_data_cache" not in payload and runtime.alt_data_cache:
                    payload["alt_data_cache"] = dict(runtime.alt_data_cache)
        asset_type = "crypto" if runtime.asset_class == "crypto" else "stock"
        instrument_context = self._graph.resolve_instrument_context(
            runtime.asset, asset_type
        )
        state = self._propagator.create_initial_state(
            runtime.asset,
            result.trade_date or "",
            asset_type=asset_type,
            instrument_context=instrument_context,
        )
        state["market_context"] = (
            result.market_context.model_dump() if result.market_context else {}
        )
        state["feature_snapshot"] = (
            result.features_by_tf["15m"].values
            if "15m" in result.features_by_tf
            else {}
        )
        state["trade_candidates"] = [c.model_dump() for c in result.candidates]
        state["selected_candidate"] = (
            result.selected_candidate.model_dump() if result.selected_candidate else {}
        )
        state["candidate_score"] = (
            result.selected_candidate.candidate_score if result.selected_candidate else 0.0
        )
        state["alignment_score"] = result.alignment_score
        state["routing_tier"] = result.routing_tier.value
        state["quant_agent_payload"] = payload

        workflow = self._hybrid_setup.setup_graph(result.routing_tier)
        compiled = workflow.compile()
        console(
            f"LLM review {runtime.asset} tier={result.routing_tier.value} "
            f"score={state['candidate_score']:.1f}"
        )
        logger.debug(
            "Invoking hybrid LLM agents for %s tier=%s score=%.1f",
            runtime.asset,
            result.routing_tier.value,
            state["candidate_score"],
        )
        final_state = compiled.invoke(state, **self._propagator.get_graph_args())
        runtime.journal.append(
            {
                "event": "llm_decision",
                "tier": result.routing_tier.value,
                "decision": (final_state.get("final_trade_decision") or "")[:500],
            }
        )
        return final_state
