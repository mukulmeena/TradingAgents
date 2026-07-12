"""Debate aggregation — agreements / disagreements / risks / confidence."""

from __future__ import annotations

from tradingagents.quant.types import DebateResult, TradeCandidate


class DebateEngine:
    """Deterministic aggregator over agent validation notes.

    Each agent contributes a short dict:
      {"agent": str, "agree": bool, "confidence": float, "notes": str, "risks": list[str]}
    """

    def synthesize(
        self,
        agent_notes: list[dict],
        candidate: TradeCandidate | None = None,
    ) -> DebateResult:
        agreements: list[str] = []
        disagreements: list[str] = []
        risks: list[str] = []
        confidences: list[float] = []

        for note in agent_notes:
            agent = note.get("agent", "agent")
            text = note.get("notes", "")
            if note.get("agree", True):
                agreements.append(f"{agent}: {text}".strip())
            else:
                disagreements.append(f"{agent}: {text}".strip())
            for r in note.get("risks") or []:
                risks.append(f"{agent}: {r}")
            confidences.append(float(note.get("confidence", 50.0)))

        if candidate is not None:
            confidences.append(float(candidate.candidate_score))

        final = sum(confidences) / len(confidences) if confidences else 0.0
        # Penalize disagreements
        if disagreements:
            final *= max(0.4, 1.0 - 0.1 * len(disagreements))
        return DebateResult(
            agreements=agreements,
            disagreements=disagreements,
            risks=risks,
            final_confidence=max(0.0, min(100.0, final)),
        )
