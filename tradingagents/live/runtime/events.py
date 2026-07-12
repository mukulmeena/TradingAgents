"""Candle-close and system events for the live trading engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from tradingagents.quant.types import Timeframe


class EventType(str, Enum):
    CANDLE_CLOSE = "candle_close"
    SYSTEM_START = "system_start"
    SYSTEM_STOP = "system_stop"
    BACKGROUND_TICK = "background_tick"


@dataclass(frozen=True)
class CandleCloseEvent:
    """Emitted when a fully closed candle is detected for an asset+TF."""

    asset: str
    timeframe: Timeframe
    candle_time: str  # ISO timestamp of closed bar open (or close stamp)
    close_price: float
    emitted_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def event_type(self) -> EventType:
        return EventType.CANDLE_CLOSE
