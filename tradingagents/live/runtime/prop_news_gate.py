"""FundedNext funded-phase news window gate (±5 minutes).

Challenge phase: allow (no haircut on challenge).
Funded phase: veto opens inside ±PROP_NEWS_WINDOW_MINUTES of high-impact
events correlated with the symbol (XAU / USD for gold).

Calendar is a static JSON file (no hot-path network). Refresh via
``scripts/refresh_prop_news_calendar.py``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from tradingagents.live.config import (
    PROP_NEWS_CALENDAR_PATH,
    PROP_NEWS_STALE_DAYS,
    PROP_NEWS_WINDOW_MINUTES,
    PROP_PHASE,
)

logger = logging.getLogger(__name__)

# Currency / metal tags → research symbols that are "correlated".
_SYMBOL_TAGS: dict[str, set[str]] = {
    "XAUUSD": {"XAU", "USD", "GOLD", "XAUUSD"},
    "GC=F": {"XAU", "USD", "GOLD", "XAUUSD"},
    "EURUSD": {"EUR", "USD"},
    "GBPUSD": {"GBP", "USD"},
}


def _as_utc(when: datetime | None) -> datetime:
    when = when or datetime.now(timezone.utc)
    if when.tzinfo is None:
        return when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc)


def _symbol_tags(symbol: str) -> set[str]:
    key = symbol.strip().upper().replace("/", "-").rstrip("+")
    compact = key.replace("-", "").replace("_", "")
    if key in _SYMBOL_TAGS:
        return set(_SYMBOL_TAGS[key])
    if compact in _SYMBOL_TAGS:
        return set(_SYMBOL_TAGS[compact])
    if "XAU" in compact or compact in ("GOLD", "GC=F"):
        return {"XAU", "USD", "GOLD"}
    return {compact[:3], compact[3:6]} if len(compact) >= 6 else {compact}


class PropNewsGate:
    """In-memory calendar; fail-open if file missing (log once)."""

    def __init__(
        self,
        *,
        calendar_path: Path | None = None,
        window_minutes: int = PROP_NEWS_WINDOW_MINUTES,
        phase: str = PROP_PHASE,
    ) -> None:
        self.calendar_path = Path(calendar_path or PROP_NEWS_CALENDAR_PATH)
        self.window = timedelta(minutes=max(0, int(window_minutes)))
        self.phase = str(phase or "challenge").strip().lower()
        self._events: list[dict[str, Any]] = []
        self._loaded = False
        self._load_error: str = ""
        self._updated_at: str = ""
        self._source: str = ""
        self._stale = False

    def reload(self) -> None:
        self._loaded = False
        self._events = []
        self._load_error = ""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = self.calendar_path
        if not path.exists():
            self._load_error = f"missing:{path}"
            logger.warning("PropNewsGate calendar missing: %s", path)
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self._updated_at = str(data.get("updated_at") or "")
            self._source = str(data.get("source") or "")
            stub = "stub" in self._source.lower() or "example" in self._source.lower()
            stale = True
            if self._updated_at:
                try:
                    ts = datetime.fromisoformat(self._updated_at.replace("Z", "+00:00"))
                    age = (_as_utc(None) - _as_utc(ts)).total_seconds() / 86400.0
                    stale = age > float(PROP_NEWS_STALE_DAYS)
                except ValueError:
                    stale = True
            self._stale = bool(stub or stale)
            events = data.get("events", data if isinstance(data, list) else [])
            parsed: list[dict[str, Any]] = []
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                ts_raw = ev.get("ts_utc") or ev.get("ts") or ev.get("time")
                if not ts_raw:
                    continue
                try:
                    ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                    ts = _as_utc(ts)
                except ValueError:
                    continue
                tags = {
                    str(t).strip().upper()
                    for t in (ev.get("currencies") or ev.get("tags") or [])
                    if t
                }
                impact = str(ev.get("impact") or "high").strip().lower()
                if impact not in ("high", "hi", "red"):
                    continue
                parsed.append(
                    {
                        "ts": ts,
                        "tags": tags,
                        "title": str(ev.get("title") or ev.get("name") or ""),
                    }
                )
            self._events = parsed
            logger.info(
                "PropNewsGate loaded %d HI events from %s",
                len(self._events),
                path,
            )
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            logger.exception("PropNewsGate load failed")

    def evaluate(
        self,
        *,
        symbol: str,
        when: datetime | None = None,
        phase: str | None = None,
    ) -> tuple[bool, list[str], str]:
        """Return (ok, reasons, summary). Challenge always ok."""
        ph = str(phase or self.phase).strip().lower()
        if ph != "funded":
            return True, [], f"prop_news: allow phase={ph}"
        self._ensure_loaded()
        if self._stale:
            return (
                False,
                ["prop_news_calendar_stale"],
                "prop_news: VETO calendar stale/stub — refresh before funded",
            )
        if self._load_error and not self._events:
            # Fail-closed on funded when calendar missing — avoid silent haircut.
            return (
                False,
                ["prop_news_calendar_missing"],
                f"prop_news: VETO calendar {self._load_error}",
            )

        now = _as_utc(when)
        want = _symbol_tags(symbol)
        hits: list[str] = []
        for ev in self._events:
            tags = ev["tags"]
            if tags and not (tags & want):
                continue
            delta = abs((ev["ts"] - now).total_seconds())
            if delta <= self.window.total_seconds():
                hits.append(
                    f"{ev['title'] or 'event'}@{ev['ts'].isoformat()}"
                )
        if hits:
            reason = f"prop_news_window:{hits[0]}"
            return False, [reason], f"prop_news: VETO {reason}"
        return True, [], "prop_news: allow (outside window)"
