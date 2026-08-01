"""Circuit breakers — consecutive-loss cooldown, daily −R stop, strategy-regime suspend."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from tradingagents.live.config import (
    BREAKER_CONSEC_LOSSES,
    BREAKER_COOLDOWN_HOURS,
    BREAKER_DAILY_LOSS_R,
    BREAKER_STRATEGY_REGIME_DAYS,
    BREAKER_STRATEGY_REGIME_LOSS_R,
)

logger = logging.getLogger(__name__)


@dataclass
class BreakerHit:
    code: str
    reason: str


@dataclass
class CircuitBreakers:
    consec_losses: int = BREAKER_CONSEC_LOSSES
    cooldown_hours: float = BREAKER_COOLDOWN_HOURS
    daily_loss_r: float = BREAKER_DAILY_LOSS_R
    strategy_regime_loss_r: float = BREAKER_STRATEGY_REGIME_LOSS_R
    strategy_regime_days: int = BREAKER_STRATEGY_REGIME_DAYS

    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _consec: dict[str, int] = field(default_factory=lambda: defaultdict(int), repr=False)
    _cooldown_until: dict[str, datetime] = field(default_factory=dict, repr=False)
    _daily_pnl_r: dict[str, float] = field(default_factory=lambda: defaultdict(float), repr=False)
    _daily_day: str = ""
    _strat_regime: dict[tuple[str, str, str], deque[tuple[datetime, float]]] = field(
        default_factory=lambda: defaultdict(deque), repr=False
    )

    def record_outcome(
        self,
        *,
        symbol: str,
        strategy: str,
        regime: str,
        pnl_r: float,
        when: datetime | None = None,
    ) -> None:
        when = when or datetime.now(timezone.utc)
        day = when.strftime("%Y-%m-%d")
        key = symbol.upper()
        with self._lock:
            if day != self._daily_day:
                self._daily_day = day
                self._daily_pnl_r.clear()
            self._daily_pnl_r["__book__"] += float(pnl_r)
            self._daily_pnl_r[key] += float(pnl_r)

            if float(pnl_r) <= 0:
                self._consec[key] += 1
                if self._consec[key] >= self.consec_losses:
                    until = when + timedelta(hours=self.cooldown_hours)
                    self._cooldown_until[key] = until
                    logger.info(
                        "Breaker cooldown %s until %s after %d losses",
                        key,
                        until.isoformat(),
                        self._consec[key],
                    )
            else:
                self._consec[key] = 0

            sr_key = (key, strategy, regime)
            q = self._strat_regime[sr_key]
            q.append((when, float(pnl_r)))
            cutoff = when - timedelta(days=self.strategy_regime_days)
            while q and q[0][0] < cutoff:
                q.popleft()

    def evaluate(
        self,
        *,
        symbol: str,
        strategy: str,
        regime: str,
        when: datetime | None = None,
    ) -> list[BreakerHit]:
        when = when or datetime.now(timezone.utc)
        day = when.strftime("%Y-%m-%d")
        key = symbol.upper()
        hits: list[BreakerHit] = []
        with self._lock:
            if day != self._daily_day:
                self._daily_day = day
                self._daily_pnl_r.clear()

            until = self._cooldown_until.get(key)
            if until is not None and when < until:
                hits.append(
                    BreakerHit(
                        code="circuit_breaker:cooldown",
                        reason=f"circuit_breaker:cooldown:{key}:until={until.isoformat()}",
                    )
                )

            book_pnl = float(self._daily_pnl_r.get("__book__", 0.0))
            if book_pnl <= self.daily_loss_r:
                hits.append(
                    BreakerHit(
                        code="circuit_breaker:daily_stop",
                        reason=f"circuit_breaker:daily_stop:book_pnl_r={book_pnl:.2f}",
                    )
                )

            sr_key = (key, strategy, regime)
            q = self._strat_regime.get(sr_key)
            if q:
                cutoff = when - timedelta(days=self.strategy_regime_days)
                total = sum(p for t, p in q if t >= cutoff)
                if total <= self.strategy_regime_loss_r:
                    hits.append(
                        BreakerHit(
                            code="circuit_breaker:strategy_regime",
                            reason=(
                                f"circuit_breaker:strategy_regime:{strategy}:{regime}:"
                                f"pnl_r={total:.2f}"
                            ),
                        )
                    )
        return hits

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "consec": dict(self._consec),
                "cooldowns": {k: v.isoformat() for k, v in self._cooldown_until.items()},
                "daily_pnl_r": dict(self._daily_pnl_r),
                "daily_day": self._daily_day,
            }
