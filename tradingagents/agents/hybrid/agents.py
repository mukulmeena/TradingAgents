"""Hybrid-mode agents: validate structured candidates — never scan raw OHLCV."""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage

from tradingagents.agents.utils.agent_utils import (
    get_global_news,
    get_insider_transactions,
    get_instrument_context_from_state,
    get_language_instruction,
    get_macro_indicators,
    get_news,
    get_prediction_markets,
)
from tradingagents.quant.debate.engine import DebateEngine
from tradingagents.quant.schemas import render_debate, render_final_decision
from tradingagents.quant.types import FinalDecision, TradeDirection


def _payload(state: dict) -> str:
    raw = state.get("quant_agent_payload") or {}
    if isinstance(raw, str):
        return raw
    return json.dumps(raw, indent=2, default=str)


def _payload_dict(state: dict) -> dict:
    raw = state.get("quant_agent_payload") or {}
    return raw if isinstance(raw, dict) else {}


_REJECT_MARKERS = (
    "reject",
    "poor setup",
    "do not trade",
    "avoid",
    "no trade",
    "invalid setup",
    "stand aside",
)
_SUPPORT_MARKERS = (
    "approve",
    "support",
    "aligned",
    "favorable",
    "valid setup",
    "good setup",
    "confirm",
)


def _stance_from_text(text: str) -> tuple[bool, float]:
    """Heuristic agree/disagree + confidence from agent narrative."""
    lower = (text or "").lower()
    reject_hits = sum(1 for w in _REJECT_MARKERS if w in lower)
    support_hits = sum(1 for w in _SUPPORT_MARKERS if w in lower)
    m = re.search(r"confidence\s*[:=]\s*(\d{1,3})", lower)
    explicit = int(m.group(1)) if m else None
    if explicit is not None:
        explicit = max(0, min(100, explicit))
    if reject_hits > support_hits:
        return False, float(
            explicit if explicit is not None else max(20, 45 - 10 * reject_hits)
        )
    if support_hits > 0 or reject_hits == 0:
        return True, float(
            explicit if explicit is not None else min(90, 55 + 8 * support_hits)
        )
    return False, float(explicit if explicit is not None else 40.0)


def create_technical_agent(llm):
    """Validate technical quality of a precomputed setup. No OHLCV tools."""

    def node(state):
        instrument_context = get_instrument_context_from_state(state)
        prompt = (
            "You are the Technical Agent on a hybrid quant+agentic desk.\n"
            "A deterministic Feature/Strategy engine already produced the candidate below.\n"
            "RULES:\n"
            "- Do NOT request, invent, or reconstruct raw candle history.\n"
            "- Use ONLY the structured feature_summary_15m, market_context, alignment_score, "
            "selected_candidate, and entry_5m_refinement fields.\n"
            "- Focus on: trend vs setup, EMA stack, ADX strength, ATR/volatility regime, "
            "volume confirmation, S/R / swing structure.\n"
            "- entry_5m_refinement.confirmed is the 5m EMA/trend confirm (true/false). "
            "Cite close vs ema_fast; do not invent 5m candles.\n\n"
            "Respond with these sections:\n"
            "1) VERDICT: SUPPORT or REJECT\n"
            "2) CONFIDENCE: 0-100\n"
            "3) STRENGTHS: bullet list\n"
            "4) WEAKNESSES: bullet list\n"
            "5) INVALIDATION: one clear technical invalidation condition\n"
            f"{instrument_context}\n\n"
            f"CANDIDATE PAYLOAD:\n{_payload(state)}\n"
            + get_language_instruction()
        )
        result = llm.invoke([HumanMessage(content=prompt)])
        content = result.content if hasattr(result, "content") else str(result)
        return {
            "messages": [AIMessage(content=content)],
            "market_report": content,
            "technical_validation": content,
            "sender": "Technical Agent",
        }

    return node


def create_macro_agent(llm):
    """Validate macro impact on the setup. May use news/macro tools only."""

    def node(state):
        instrument_context = get_instrument_context_from_state(state)
        tools = [
            get_news,
            get_global_news,
            get_macro_indicators,
            get_prediction_markets,
            get_insider_transactions,
        ]
        llm_with_tools = llm.bind_tools(tools)
        payload = _payload_dict(state)
        cache_hint = ""
        if payload.get("sentiment_cache") or payload.get("alt_data_cache"):
            cache_hint = (
                "\nLive background caches are already in the payload "
                "(sentiment_cache / alt_data_cache). Prefer those; call tools only "
                "to fill gaps or confirm high-impact events.\n"
            )
        prompt = (
            "You are the Macro Agent. Validate macroeconomic / news impact on this setup.\n"
            "RULES:\n"
            "- Do not analyze raw OHLCV.\n"
            "- Call tools when you need fresh event calendars, rates, or headlines.\n"
            "- Assess whether macro supports, is neutral to, or contradicts the trade direction.\n\n"
            "Respond with:\n"
            "1) VERDICT: SUPPORT / NEUTRAL / REJECT\n"
            "2) CONFIDENCE: 0-100\n"
            "3) KEY EVENTS / DRIVERS\n"
            "4) TRADE IMPLICATION (how this affects entry timing or size)\n"
            f"{instrument_context}\n"
            f"{cache_hint}\n"
            f"CANDIDATE PAYLOAD:\n{_payload(state)}\n"
            + get_language_instruction()
        )
        result = llm_with_tools.invoke([HumanMessage(content=prompt)])
        if getattr(result, "tool_calls", None):
            content = result.content or (
                "Macro review requested tool calls; use tool results when available. "
                "Interim: rely on payload sentiment/alt caches if present."
            )
        else:
            content = result.content if hasattr(result, "content") else str(result)
        return {
            "messages": [
                result if isinstance(result, AIMessage) else AIMessage(content=str(content))
            ],
            "news_report": content if isinstance(content, str) else str(content),
            "macro_validation": content if isinstance(content, str) else str(content),
            "sender": "Macro Agent",
        }

    return node


def create_hybrid_sentiment_agent(llm):
    def node(state):
        instrument_context = get_instrument_context_from_state(state)
        payload = _payload_dict(state)
        sentiment = payload.get("sentiment_cache") or {}
        alt = payload.get("alt_data_cache") or {}
        cache_block = json.dumps(
            {"sentiment_cache": sentiment, "alt_data_cache": alt},
            indent=2,
            default=str,
        )
        prompt = (
            "You are the Sentiment Agent. Validate market sentiment vs the setup direction.\n"
            "RULES:\n"
            "- Do not scan raw OHLCV.\n"
            "- Use the LIVE CACHE block first (news/StockTwits excerpts, funding, OI, Fear & Greed).\n"
            "- If cache is empty/degraded, say so and mark confidence lower — do not invent numbers.\n"
            "- For crypto: crowded long funding + extreme greed can warn against chasing longs "
            "(and vice versa for shorts).\n\n"
            "Respond with:\n"
            "1) VERDICT: SUPPORT / NEUTRAL / REJECT\n"
            "2) CONFIDENCE: 0-100\n"
            "3) SENTIMENT READ (funding / fear-greed / news tone)\n"
            "4) ALIGNMENT WITH SETUP DIRECTION\n"
            f"{instrument_context}\n\n"
            f"LIVE CACHE:\n{cache_block}\n\n"
            f"CANDIDATE PAYLOAD:\n{_payload(state)}\n"
            + get_language_instruction()
        )
        result = llm.invoke([HumanMessage(content=prompt)])
        content = result.content if hasattr(result, "content") else str(result)
        return {
            "messages": [AIMessage(content=content)],
            "sentiment_report": content,
            "sentiment_validation": content,
            "sender": "Sentiment Agent",
        }

    return node


def create_risk_agent(llm):
    def node(state):
        instrument_context = get_instrument_context_from_state(state)
        prompt = (
            "You are the Risk Agent. Gate the trade for overall quality.\n"
            "RULES:\n"
            "- Reject poor RR, conflicting agent verdicts, or weak alignment_score.\n"
            "- Prefer smaller size or FLAT when macro/sentiment contradict technicals.\n"
            "- State explicit invalidation and max adverse excursion logic.\n"
            "- Do not use raw OHLCV.\n"
            "- Output MUST be a single JSON object only (no markdown prose outside JSON).\n\n"
            "JSON schema (all keys required):\n"
            "{\n"
            '  "verdict": "APPROVE" | "REDUCE_SIZE" | "REJECT",\n'
            '  "confidence": 0-100,\n'
            '  "size_multiplier": 0.0-1.0,  // REJECT→0, APPROVE→1, REDUCE_SIZE→e.g. 0.5\n'
            '  "rr_assessment": "string",\n'
            '  "conflicts": "string",\n'
            '  "invalidation": "string",\n'
            '  "notes": "string"\n'
            "}\n"
            f"{instrument_context}\n\n"
            f"Technical:\n{state.get('technical_validation') or state.get('market_report') or ''}\n\n"
            f"Macro:\n{state.get('macro_validation') or state.get('news_report') or ''}\n\n"
            f"Sentiment:\n{state.get('sentiment_validation') or state.get('sentiment_report') or ''}\n\n"
            f"CANDIDATE PAYLOAD:\n{_payload(state)}\n"
            + get_language_instruction()
        )
        result = llm.invoke([HumanMessage(content=prompt)])
        content = result.content if hasattr(result, "content") else str(result)
        from tradingagents.live.runtime.llm_decision import (
            format_risk_gate_markdown,
            parse_risk_gate_from_text,
        )

        gate = parse_risk_gate_from_text(str(content))
        if gate is None:
            # Fail closed if Risk output is unparseable.
            gate = {
                "verdict": "REJECT",
                "confidence": 50.0,
                "size_multiplier": 0.0,
                "rr_assessment": "Unparseable Risk agent output — fail closed.",
                "conflicts": "",
                "invalidation": "Risk JSON missing/invalid",
                "notes": str(content)[:800],
                "source": "parse_fail_closed",
            }
        rendered = format_risk_gate_markdown(gate)
        return {
            "messages": [AIMessage(content=rendered)],
            "risk_validation": rendered,
            "risk_gate": gate,
            "sender": "Risk Agent",
        }

    return node


def create_execution_agent(llm):
    def node(state):
        instrument_context = get_instrument_context_from_state(state)
        prompt = (
            "You are the Execution Agent. Produce a concrete trade-management plan.\n"
            "RULES:\n"
            "- Baseline is candidate entry / stop_loss / take_profit — do not invent candles.\n"
            "- Specify: scale-in rules (or none), partial at ~1R, trail method, time-stop, "
            "and when to cancel if not filled.\n"
            "- If Risk Agent VERDICT is REJECT, recommend FLAT / no execution.\n\n"
            "Respond with:\n"
            "1) VERDICT: EXECUTE / WAIT / FLAT\n"
            "2) ENTRY PLAN\n"
            "3) EXIT PLAN (partials + trail)\n"
            "4) MANAGEMENT TRIGGERS\n"
            f"{instrument_context}\n\n"
            f"CANDIDATE PAYLOAD:\n{_payload(state)}\n"
            f"Risk notes:\n{state.get('risk_validation') or ''}\n"
            + get_language_instruction()
        )
        result = llm.invoke([HumanMessage(content=prompt)])
        content = result.content if hasattr(result, "content") else str(result)
        return {
            "messages": [AIMessage(content=content)],
            "trader_investment_plan": content,
            "execution_plan": content,
            "sender": "Execution Agent",
        }

    return node


def create_hybrid_debate_node(llm):
    """Synthesize agent validations into agreements/disagreements/risks/confidence."""

    debate_engine = DebateEngine()

    def node(state):
        notes = []
        for key, agent in (
            ("technical_validation", "Technical"),
            ("macro_validation", "Macro"),
            ("sentiment_validation", "Sentiment"),
            ("risk_validation", "Risk"),
            ("execution_plan", "Execution"),
        ):
            text = state.get(key) or ""
            if not text:
                continue
            agree, conf = _stance_from_text(text)
            risks = []
            lower = text.lower()
            if "invalidation" in lower:
                risks.append(text[:280])
            notes.append(
                {
                    "agent": agent,
                    "agree": agree,
                    "confidence": conf,
                    "notes": text[:600],
                    "risks": risks,
                }
            )

        cand_raw = (state.get("quant_agent_payload") or {}).get("selected_candidate")
        from tradingagents.quant.types import TradeCandidate

        candidate = TradeCandidate.model_validate(cand_raw) if cand_raw else None
        debate = debate_engine.synthesize(notes, candidate)

        synth_prompt = (
            "You are the Hybrid Debate synthesizer. Produce the FINAL trade decision.\n"
            "RULES:\n"
            "- Prefer FLAT if Risk VERDICT is REJECT or majority agents REJECT.\n"
            "- If Risk size_multiplier < 1, keep the trade direction but note reduced size.\n"
            "- If executing, keep entry/SL/TP consistent with the candidate unless Risk "
            "explicitly reduces size (note size_multiplier 0-1).\n"
            "- Never invent OHLCV.\n\n"
            "Output must include:\n"
            "- TRADE DIRECTION: Long | Short | Flat\n"
            "- CONFIDENCE: 0-100\n"
            "- REASONS (3 max)\n"
            "- RISKS (3 max)\n"
            "- ENTRY / SL / TP\n"
            "- INVALIDATION\n"
            f"RISK_GATE_JSON:\n{json.dumps(state.get('risk_gate') or {}, indent=2, default=str)}\n\n"
            f"DEBATE:\n{render_debate(debate)}\n\nPAYLOAD:\n{_payload(state)}\n"
            + get_language_instruction()
        )
        result = llm.invoke([HumanMessage(content=synth_prompt)])
        content = result.content if hasattr(result, "content") else str(result)

        direction = TradeDirection.FLAT
        if candidate is not None:
            direction = candidate.direction
        lower = content.lower()
        risk_gate = state.get("risk_gate") if isinstance(state.get("risk_gate"), dict) else {}
        risk_verdict = str(risk_gate.get("verdict") or "").upper()
        risk_text = (state.get("risk_validation") or "").lower()
        exec_text = (state.get("execution_plan") or "").lower()

        flat_markers = (
            "trade direction: flat",
            "trade direction**: flat",
            "direction: flat",
            "no trade",
            "verdict: flat",
            "verdict: reject",
            "verdict**: reject",
        )
        if risk_verdict == "REJECT" or any(w in lower for w in flat_markers) or any(
            w in risk_text for w in ('"verdict": "reject"', "verdict: reject", "verdict**: reject")
        ):
            direction = TradeDirection.FLAT
        elif any(w in exec_text for w in ("verdict: flat", "verdict: wait")):
            direction = TradeDirection.FLAT

        conf = debate.final_confidence
        m = re.search(r"confidence\s*[:=]\s*(\d{1,3})", lower)
        if m:
            conf = float(max(0, min(100, int(m.group(1)))))

        decision = FinalDecision(
            trade_direction=direction,
            confidence_score=conf,
            reasons=[a for a in debate.agreements[:5]] or [content[:300]],
            risks=debate.risks[:5] or debate.disagreements[:5],
            entry=candidate.entry if candidate and direction != TradeDirection.FLAT else None,
            stop_loss=(
                candidate.stop_loss
                if candidate and direction != TradeDirection.FLAT
                else None
            ),
            take_profit=(
                candidate.take_profit
                if candidate and direction != TradeDirection.FLAT
                else None
            ),
            invalidation_conditions=(
                [candidate.invalidation]
                if candidate
                and candidate.invalidation
                and direction != TradeDirection.FLAT
                else []
            ),
            agreements=debate.agreements,
            disagreements=debate.disagreements,
        )
        rendered = render_final_decision(decision)
        return {
            "messages": [AIMessage(content=rendered)],
            "debate_summary": render_debate(debate),
            "final_trade_decision": rendered,
            "investment_plan": rendered,
            "sender": "Hybrid Debate",
        }

    return node
