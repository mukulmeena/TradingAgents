"""Disk persistence for continuous live bot (journal + status snapshots)."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from tradingagents.dataflows.utils import safe_ticker_component
from tradingagents.live.config import JOURNALS_DIR, REPORTS_DIR
from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.console import console


def journal_path(asset: str, *, root: Path | None = None) -> Path:
    base = root or JOURNALS_DIR
    safe = safe_ticker_component(asset.replace("/", "-"))
    path = base / safe
    path.mkdir(parents=True, exist_ok=True)
    return path / "journal.jsonl"


def append_journal_entry(
    asset: str,
    entry: dict[str, Any],
    *,
    root: Path | None = None,
) -> None:
    """Append one JSONL row (best-effort; never raises into trading path)."""
    try:
        path = journal_path(asset, root=root)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    except Exception:  # noqa: BLE001
        pass


def write_continuous_status_snapshot(
    assets: dict[str, AssetRuntime],
    *,
    reports_root: Path | None = None,
    prop_progress: dict[str, Any] | None = None,
) -> Path | None:
    """Periodic status dump under live/reports/continuous/."""
    try:
        root = reports_root or REPORTS_DIR
        out_dir = root / "continuous"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        payload: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "trade_date": date.today().isoformat(),
            "assets": {},
        }
        if prop_progress:
            payload["prop_progress"] = prop_progress
        for asset, runtime in assets.items():
            with runtime.lock:
                ctx = runtime.get_context()
                payload["assets"][asset] = {
                    "asset_class": runtime.asset_class,
                    "open_positions": [
                        {
                            "position_id": p.position_id,
                            "direction": p.direction,
                            "entry": p.entry,
                            "stop_loss": p.stop_loss,
                            "take_profit": p.take_profit,
                            "size": p.size,
                            "strategy": p.strategy_name,
                            "bars_held_5m": p.bars_held_5m,
                            "mt5_ticket": p.extras.get("mt5_ticket"),
                        }
                        for p in runtime.positions
                    ],
                    "stats": {
                        "trades": runtime.stats.trades,
                        "wins": runtime.stats.wins,
                        "losses": runtime.stats.losses,
                        "realized_pnl": runtime.stats.realized_pnl,
                    },
                    "market_context": ctx.model_dump() if ctx else None,
                    "sentiment_cache": dict(runtime.sentiment_cache),
                    "alt_data_cache": dict(runtime.alt_data_cache),
                    "journal_tail": runtime.journal.entries()[-20:],
                    "bars_5m": 0 if runtime.bars_5m is None else len(runtime.bars_5m),
                }
        path = out_dir / f"status_{stamp}.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        # Keep a stable "latest" pointer
        latest = out_dir / "status_latest.json"
        latest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        console(f"Status snapshot written: {path.name}")
        return path
    except Exception:  # noqa: BLE001
        return None


def write_signal_decision_report(
    runtime: AssetRuntime,
    *,
    result_payload: dict[str, Any],
    final_state: dict[str, Any] | None,
    reports_root: Path | None = None,
) -> Path | None:
    """Persist a qualified-signal / LLM decision artifact (continuous mode)."""
    try:
        from tradingagents.live.reports_writer import write_live_reports

        trade_date = date.today().isoformat()
        state = dict(final_state or {})
        state.setdefault("quant_agent_payload", result_payload)
        state.setdefault("routing_tier", result_payload.get("routing_tier"))
        state.setdefault("candidate_score", (result_payload.get("selected_candidate") or {}).get("candidate_score"))
        state.setdefault("alignment_score", result_payload.get("alignment_score"))
        state.setdefault("market_context", result_payload.get("market_context"))
        state.setdefault("selected_candidate", result_payload.get("selected_candidate"))
        state.setdefault("feature_snapshot", result_payload.get("feature_summary_15m"))
        return write_live_reports(
            state,
            runtime.asset,
            trade_date,
            decision=state.get("final_trade_decision"),
            reports_root=reports_root,
        )
    except Exception:  # noqa: BLE001
        return None
