"""Render helpers for quant artifacts (markdown for CLI / memory log)."""

from __future__ import annotations

from tradingagents.quant.types import DebateResult, FinalDecision, QuantPipelineResult


def render_final_decision(decision: FinalDecision) -> str:
    reason_lines = [f"- {r}" for r in decision.reasons] or ["- (none)"]
    risk_lines = [f"- {r}" for r in decision.risks] or ["- (none)"]
    parts = [
        f"**Trade Direction**: {decision.trade_direction.value}",
        "",
        f"**Confidence Score**: {decision.confidence_score:.1f}",
        "",
        "**Reasons**:",
        *reason_lines,
        "",
        "**Risks**:",
        *risk_lines,
    ]
    if decision.entry is not None:
        parts.extend(["", f"**Entry**: {decision.entry}"])
    if decision.stop_loss is not None:
        parts.extend(["", f"**Stop Loss**: {decision.stop_loss}"])
    if decision.take_profit is not None:
        parts.extend(["", f"**Take Profit**: {decision.take_profit}"])
    if decision.invalidation_conditions:
        parts.extend(["", "**Invalidation Conditions**:"])
        parts.extend(f"- {c}" for c in decision.invalidation_conditions)
    if decision.agreements:
        parts.extend(["", "**Agreements**:"])
        parts.extend(f"- {a}" for a in decision.agreements)
    if decision.disagreements:
        parts.extend(["", "**Disagreements**:"])
        parts.extend(f"- {d}" for d in decision.disagreements)
    return "\n".join(parts)


def render_quant_rejection(result: QuantPipelineResult) -> str:
    cand = result.selected_candidate
    lines = [
        "# Quant Pipeline Rejection",
        "",
        f"**Asset**: {result.asset}",
        f"**Date**: {result.trade_date}",
        f"**Reason**: {result.rejection_reason or 'Score below threshold'}",
        f"**Routing**: {result.routing_tier.value}",
    ]
    if cand:
        lines.extend(
            [
                "",
                f"**Best Strategy**: {cand.strategy_name}",
                f"**Score**: {cand.candidate_score:.1f}",
                f"**Direction**: {cand.direction.value}",
            ]
        )
    return "\n".join(lines)


def render_debate(debate: DebateResult) -> str:
    agreements = [f"- {a}" for a in debate.agreements] or ["- (none)"]
    disagreements = [f"- {d}" for d in debate.disagreements] or ["- (none)"]
    risks = [f"- {r}" for r in debate.risks] or ["- (none)"]
    return "\n".join(
        [
            f"**Final Confidence**: {debate.final_confidence:.1f}",
            "",
            "**Agreements**:",
            *agreements,
            "",
            "**Disagreements**:",
            *disagreements,
            "",
            "**Risks**:",
            *risks,
        ]
    )
