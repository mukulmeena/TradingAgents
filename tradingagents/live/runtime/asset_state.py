"""Per-asset isolated runtime state — no shared mutable state across assets."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from tradingagents.quant.market_context.cache import MarketContextCache
from tradingagents.quant.structure.types import StructureSnapshot
from tradingagents.quant.types import FeatureSnapshot, MarketContext, Timeframe, TradeCandidate


@dataclass
class OpenPosition:
    position_id: str
    asset: str
    direction: str  # Long / Short
    entry: float
    stop_loss: float
    take_profit: float
    size: float
    opened_at: str
    strategy_name: str = ""
    invalidation: str = ""
    bars_held_5m: int = 0
    trailing_stop: float | None = None
    partial_taken: bool = False
    mae_r: float = 0.0
    mfe_r: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class PerformanceStats:
    trades: int = 0
    wins: int = 0
    losses: int = 0
    realized_pnl: float = 0.0

    def record(self, pnl: float) -> None:
        self.trades += 1
        self.realized_pnl += pnl
        if pnl >= 0:
            self.wins += 1
        else:
            self.losses += 1


class TradeJournal:
    """Append-only journal: memory + JSONL flush under live/journals/."""

    def __init__(self, asset: str, *, persist: bool = True) -> None:
        self.asset = asset
        self.persist = persist
        self._entries: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def append(self, entry: dict[str, Any]) -> None:
        row = {
            **entry,
            "asset": self.asset,
            "logged_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._entries.append(row)
        if self.persist:
            from tradingagents.live.runtime.persistence import append_journal_entry

            append_journal_entry(self.asset, row)

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._entries)


class AssetRuntime:
    """Independent runtime island for one symbol."""

    def __init__(self, asset: str, asset_class: str = "stocks"):
        self.asset = asset.upper()
        self.asset_class = asset_class
        self.lock = threading.RLock()

        # Isolated caches (not the process-global quant cache)
        self.market_context_cache = MarketContextCache()
        self.features: dict[Timeframe, FeatureSnapshot] = {}
        self.bars_5m: pd.DataFrame | None = None
        self.last_candle_times: dict[str, str] = {}
        # 15m structure detectors — not written into HTF MarketContext cache
        self.structure: StructureSnapshot | None = None
        self.setup_state: Any = None
        self.setup_book: Any = None
        self.ls_structure: Any = None
        self.ls_m5_max: int = 800

        self.positions: list[OpenPosition] = []
        self.journal = TradeJournal(self.asset)
        self.stats = PerformanceStats()
        self.sentiment_cache: dict[str, Any] = {}
        self.alt_data_cache: dict[str, Any] = {}

    def get_context(self) -> MarketContext | None:
        return self.market_context_cache.get(self.asset)

    def set_context(self, ctx: MarketContext) -> None:
        self.market_context_cache.put(ctx)

    def set_features(self, tf: Timeframe, snap: FeatureSnapshot) -> None:
        self.features[tf] = snap

    def get_features(self, tf: Timeframe) -> FeatureSnapshot | None:
        return self.features.get(tf)
