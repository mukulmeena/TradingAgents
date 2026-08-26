"""Prop challenge progress helpers (trading days + soak criterion #4).

Firm rule (Stellar 2-Step): ≥5 trading days per phase with ≥1 trade/day.
Soak criterion #4: ≥10 decision days (EXECUTED|VETOED) OR ≥5 trading days.
Does not force trades (keeps C4 — no time-pressure sizing).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from tradingagents.live.config import PROP_PHASE, PROP_SERVER_TZ

logger = logging.getLogger(__name__)

SOAK_DECISION_DAYS_TARGET = 10
SOAK_TRADING_DAYS_TARGET = 5


def _parse_tz(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        return ZoneInfo("UTC")


def _as_utc(when: datetime | None) -> datetime:
    when = when or datetime.now(timezone.utc)
    if when.tzinfo is None:
        return when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def server_calendar_day(when: datetime | None = None, *, tz_name: str = PROP_SERVER_TZ) -> str:
    return _as_utc(when).astimezone(_parse_tz(tz_name)).strftime("%Y-%m-%d")


@dataclass
class PropProgressTracker:
    """In-process trading-day set for the current phase (persisted via soak JSONL)."""

    phase: str = PROP_PHASE
    server_tz: str = PROP_SERVER_TZ
    executed_days: set[str] = field(default_factory=set)
    decision_days: set[str] = field(default_factory=set)
    executed_ids: dict[str, set[str]] = field(default_factory=dict)

    def record_decision(
        self,
        *,
        decision: str,
        when: datetime | None = None,
        signal_id: str = "",
    ) -> str:
        day = server_calendar_day(when, tz_name=self.server_tz)
        dec = str(decision or "").strip().upper()
        if dec in ("EXECUTED", "VETOED"):
            self.decision_days.add(day)
        if dec == "EXECUTED":
            self.executed_days.add(day)
            sid = str(signal_id or "").strip()
            if sid:
                self.executed_ids.setdefault(day, set()).add(sid)
            logger.info(
                "PropProgress trading_day=%s count=%d phase=%s",
                day,
                len(self.executed_days),
                self.phase,
            )
        return day

    def void_executed(self, *, signal_id: str) -> None:
        """Drop a failed-fill EXECUTED so the day is not a trading day."""
        sid = str(signal_id or "").strip()
        if not sid:
            return
        for day, ids in list(self.executed_ids.items()):
            if sid not in ids:
                continue
            ids.discard(sid)
            if not ids:
                self.executed_days.discard(day)
                self.executed_ids.pop(day, None)
            logger.info(
                "PropProgress voided signal=%s day=%s remaining=%d phase=%s",
                sid,
                day,
                len(self.executed_days),
                self.phase,
            )
            return

    @property
    def trading_days_count(self) -> int:
        return len(self.executed_days)

    @property
    def decision_days_count(self) -> int:
        return len(self.decision_days)

    def snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "server_tz": self.server_tz,
            "trading_days_count": self.trading_days_count,
            "decision_days_count": self.decision_days_count,
            "trading_days": sorted(self.executed_days),
            "decision_days": sorted(self.decision_days),
            "trading_days_target": SOAK_TRADING_DAYS_TARGET,
            "decision_days_target": SOAK_DECISION_DAYS_TARGET,
            "criterion_4_pass": (
                self.decision_days_count >= SOAK_DECISION_DAYS_TARGET
                or self.trading_days_count >= SOAK_TRADING_DAYS_TARGET
            ),
        }


def summarize_soak_progress(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate soak JSONL / ledger-derived rows into criterion #4 stats."""
    decision_days: set[str] = set()
    trading_days: set[str] = set()
    n_executed = 0
    n_vetoed = 0
    voided = {
        str(r.get("signal_id") or "").strip()
        for r in rows
        if str(r.get("decision") or "").upper() == "OPEN_FAILED"
        and str(r.get("signal_id") or "").strip()
    }
    for r in rows:
        dec = str(r.get("decision") or "").upper()
        day = str(r.get("server_day") or "").strip()
        if not day:
            continue
        sid = str(r.get("signal_id") or "").strip()
        if dec == "EXECUTED":
            decision_days.add(day)
            if sid and sid in voided:
                continue
            n_executed += 1
            trading_days.add(day)
        elif dec == "VETOED":
            n_vetoed += 1
            decision_days.add(day)
    d_count = len(decision_days)
    t_count = len(trading_days)
    passed = d_count >= SOAK_DECISION_DAYS_TARGET or t_count >= SOAK_TRADING_DAYS_TARGET
    return {
        "decision_days": d_count,
        "trading_days": t_count,
        "n_executed": n_executed,
        "n_vetoed": n_vetoed,
        "decision_day_list": sorted(decision_days),
        "trading_day_list": sorted(trading_days),
        "criterion_4": (
            f"decision_days>={SOAK_DECISION_DAYS_TARGET} OR "
            f"trading_days>={SOAK_TRADING_DAYS_TARGET}"
        ),
        "pass": passed,
    }
