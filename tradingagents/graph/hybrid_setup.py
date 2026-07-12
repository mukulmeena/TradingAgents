"""LangGraph setup for hybrid quant → agent validation flow."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from tradingagents.agents.hybrid.agents import (
    create_execution_agent,
    create_hybrid_debate_node,
    create_hybrid_sentiment_agent,
    create_macro_agent,
    create_risk_agent,
    create_technical_agent,
)
from tradingagents.agents.utils.agent_states import AgentState
from tradingagents.agents.utils.agent_utils import (
    get_global_news,
    get_insider_transactions,
    get_macro_indicators,
    get_news,
    get_prediction_markets,
)
from tradingagents.quant.types import RoutingTier


class HybridGraphSetup:
    """Wire Technical / Macro / Sentiment / Risk / Execution + Debate."""

    def __init__(self, quick_thinking_llm: Any, deep_thinking_llm: Any):
        self.quick_thinking_llm = quick_thinking_llm
        self.deep_thinking_llm = deep_thinking_llm

    def setup_graph(self, routing_tier: str | RoutingTier = RoutingTier.FULL):
        tier = routing_tier.value if isinstance(routing_tier, RoutingTier) else routing_tier
        workflow = StateGraph(AgentState)

        technical = create_technical_agent(self.quick_thinking_llm)
        risk = create_risk_agent(self.quick_thinking_llm)
        debate = create_hybrid_debate_node(self.deep_thinking_llm)

        workflow.add_node("Technical Agent", technical)
        workflow.add_node("Risk Agent", risk)
        workflow.add_node("Hybrid Debate", debate)

        workflow.add_edge(START, "Technical Agent")

        if tier == RoutingTier.FULL.value or tier == "FULL":
            macro = create_macro_agent(self.quick_thinking_llm)
            sentiment = create_hybrid_sentiment_agent(self.quick_thinking_llm)
            execution = create_execution_agent(self.quick_thinking_llm)
            tools_macro = ToolNode(
                [
                    get_news,
                    get_global_news,
                    get_insider_transactions,
                    get_macro_indicators,
                    get_prediction_markets,
                ]
            )
            workflow.add_node("Macro Agent", macro)
            workflow.add_node("tools_macro", tools_macro)
            workflow.add_node("Sentiment Agent", sentiment)
            workflow.add_node("Execution Agent", execution)

            def _macro_continue(state) -> Literal["tools_macro", "Sentiment Agent"]:
                messages = state.get("messages") or []
                if not messages:
                    return "Sentiment Agent"
                last = messages[-1]
                if getattr(last, "tool_calls", None):
                    return "tools_macro"
                return "Sentiment Agent"

            workflow.add_edge("Technical Agent", "Macro Agent")
            workflow.add_conditional_edges("Macro Agent", _macro_continue)
            workflow.add_edge("tools_macro", "Macro Agent")
            workflow.add_edge("Sentiment Agent", "Risk Agent")
            workflow.add_edge("Risk Agent", "Execution Agent")
            workflow.add_edge("Execution Agent", "Hybrid Debate")
        else:
            # LIGHT: Technical → Risk → Debate
            workflow.add_edge("Technical Agent", "Risk Agent")
            workflow.add_edge("Risk Agent", "Hybrid Debate")

        workflow.add_edge("Hybrid Debate", END)
        return workflow
