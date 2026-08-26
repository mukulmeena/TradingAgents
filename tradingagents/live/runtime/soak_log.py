"""Append-only soak decision log for P6 multi-day progress.

Writes one JSONL row per EXECUTED/VETOED signal so criterion #4 stays
measurable even when ledger parquet files are corrupt or mixed with crypto.
OPEN_FAILED voids a prior EXECUTED for trading-day counts (broker never filled).
Never raises into the signal hot path.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from tradingagents.live.config import LIVE_ROOT, PROP_SERVER_TZ

logger = logging.getLogger(__name__)

SOAK_DECISIONS_PATH = LIVE_ROOT / "soak_decisions.jsonl"


def server_day_key(when: datetime | None = None, *, tz_name: str = PROP_SERVER_TZ) -> str:
    """Calendar day in FundedNext server tz (DLL midnight)."""
    try:
        tz = ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001
        tz = ZoneInfo("UTC")
    now = when or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(tz).strftime("%Y-%m-%d")


def append_soak_decision(
    *,
    symbol: str,
    decision: str,
    reasons: list[str] | None = None,
    strategy: str = "",
    signal_id: str = "",
    ts: str | None = None,
    path: Path | None = None,
) -> None:
    """Best-effort append. EXECUTED / VETOED count; OPEN_FAILED voids a fill."""
    dec = str(decision or "").strip().upper()
    if dec not in ("EXECUTED", "VETOED", "OPEN_FAILED"):
        return
    try:
        when = None
        if ts:
            raw = str(ts).replace("Z", "+00:00")
            try:
                when = datetime.fromisoformat(raw)
            except ValueError:
                when = None
        row = {
            "ts": ts or datetime.now(timezone.utc).isoformat(),
            "server_day": server_day_key(when),
            "symbol": str(symbol or "").upper(),
            "decision": dec,
            "reasons": list(reasons or []),
            "strategy": strategy or "",
            "signal_id": signal_id or "",
        }
        out = path or SOAK_DECISIONS_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    except Exception:  # noqa: BLE001
        logger.debug("soak_decision append failed", exc_info=True)


def load_soak_decisions(path: Path | None = None) -> list[dict[str, Any]]:
    p = path or SOAK_DECISIONS_PATH
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows
