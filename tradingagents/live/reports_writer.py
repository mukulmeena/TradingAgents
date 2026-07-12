"""Write hybrid (and classic) agent reports under live/reports/."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from tradingagents.dataflows.utils import safe_ticker_component
from tradingagents.live.config import REPORTS_DIR


def build_run_report_dir(
    ticker: str,
    trade_date: str,
    *,
    reports_root: Path | None = None,
    stamp: datetime | None = None,
) -> Path:
    """``live/reports/{TICKER}_{trade_date}_{YYYYMMDD_HHMMSS}/``."""
    root = reports_root or REPORTS_DIR
    safe = safe_ticker_component(ticker.replace("/", "-"))
    when = stamp or datetime.now()
    folder = f"{safe}_{trade_date}_{when.strftime('%Y%m%d_%H%M%S')}"
    path = root / folder
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write(path: Path, content: str) -> None:
    if content is None:
        return
    text = content if isinstance(content, str) else str(content)
    if not text.strip():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_live_reports(
    final_state: dict[str, Any],
    ticker: str,
    trade_date: str,
    *,
    decision: str | None = None,
    reports_root: Path | None = None,
) -> Path:
    """Persist all main agent reports + final decision; return run directory."""
    run_dir = build_run_report_dir(ticker, trade_date, reports_root=reports_root)
    sections: list[str] = []

    # Quant gate / context
    quant_bits: list[str] = []
    if final_state.get("quant_rejection_reason"):
        quant_bits.append(f"**Rejection**: {final_state['quant_rejection_reason']}")
    if final_state.get("routing_tier"):
        quant_bits.append(f"**Routing Tier**: {final_state['routing_tier']}")
    if final_state.get("candidate_score") is not None:
        quant_bits.append(f"**Candidate Score**: {final_state.get('candidate_score')}")
    if final_state.get("alignment_score") is not None:
        quant_bits.append(f"**Alignment Score**: {final_state.get('alignment_score')}")
    if final_state.get("market_context"):
        quant_bits.append(
            "### Market Context\n```json\n"
            + json.dumps(final_state["market_context"], indent=2, default=str)
            + "\n```"
        )
    if final_state.get("selected_candidate"):
        quant_bits.append(
            "### Selected Candidate\n```json\n"
            + json.dumps(final_state["selected_candidate"], indent=2, default=str)
            + "\n```"
        )
    if final_state.get("feature_snapshot"):
        quant_bits.append(
            "### Feature Snapshot (15m)\n```json\n"
            + json.dumps(final_state["feature_snapshot"], indent=2, default=str)
            + "\n```"
        )
    if quant_bits:
        quant_md = "\n\n".join(quant_bits)
        _write(run_dir / "00_quant_summary.md", quant_md)
        sections.append(f"## Quant Pipeline\n\n{quant_md}")

    # Hybrid agent reports (and classic aliases where reused)
    agent_files = [
        ("01_technical.md", "Technical Agent", "technical_validation", "market_report"),
        ("02_macro.md", "Macro Agent", "macro_validation", "news_report"),
        ("03_sentiment.md", "Sentiment Agent", "sentiment_validation", "sentiment_report"),
        ("04_risk.md", "Risk Agent", "risk_validation", None),
        ("05_execution.md", "Execution Agent", "execution_plan", "trader_investment_plan"),
        ("06_debate.md", "Debate", "debate_summary", None),
    ]
    for filename, title, primary, fallback in agent_files:
        text = final_state.get(primary) or (final_state.get(fallback) if fallback else "")
        if text:
            _write(run_dir / filename, text)
            sections.append(f"## {title}\n\n{text}")

    # Classic research extras if present
    debate = final_state.get("investment_debate_state") or {}
    if debate.get("bull_history") or debate.get("bear_history"):
        research = []
        if debate.get("bull_history"):
            _write(run_dir / "research_bull.md", debate["bull_history"])
            research.append(("Bull", debate["bull_history"]))
        if debate.get("bear_history"):
            _write(run_dir / "research_bear.md", debate["bear_history"])
            research.append(("Bear", debate["bear_history"]))
        if debate.get("judge_decision"):
            _write(run_dir / "research_manager.md", debate["judge_decision"])
            research.append(("Research Manager", debate["judge_decision"]))
        if research:
            body = "\n\n".join(f"### {n}\n{t}" for n, t in research)
            sections.append(f"## Research Debate\n\n{body}")

    final = final_state.get("final_trade_decision") or decision or ""
    if final:
        _write(run_dir / "07_final_trade_decision.md", final)
        sections.append(f"## Final Trade Decision\n\n{final}")

    # Full payload for debugging / replay
    payload = final_state.get("quant_agent_payload")
    if payload:
        _write(
            run_dir / "quant_agent_payload.json",
            json.dumps(payload, indent=2, default=str),
        )

    header = (
        f"# Live Bot Report: {ticker}\n\n"
        f"- Trade date: {trade_date}\n"
        f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"- Routing: {final_state.get('routing_tier', 'n/a')}\n\n"
    )
    _write(run_dir / "complete_report.md", header + "\n\n".join(sections))

    meta = {
        "ticker": ticker,
        "trade_date": trade_date,
        "routing_tier": final_state.get("routing_tier"),
        "candidate_score": final_state.get("candidate_score"),
        "alignment_score": final_state.get("alignment_score"),
        "report_dir": str(run_dir),
    }
    _write(run_dir / "run_meta.json", json.dumps(meta, indent=2, default=str))
    return run_dir
