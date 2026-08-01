"""Deterministic memory interrogation gates (Q1/Q2/Q3 + circuit breakers)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from tradingagents.ledger.breakers import CircuitBreakers
from tradingagents.ledger.index import LedgerIndex
from tradingagents.ledger.playbook import Playbook
from tradingagents.ledger.schema import (
    compute_fingerprint,
    freeze_features,
    side_from_direction,
)
from tradingagents.live.config import (
    FINGERPRINT_LOSS_RATE,
    FINGERPRINT_MIN_N,
    FINGERPRINT_REPEAT_BARS_15M,
    GATE_HARD_MIN_N,
    GATE_SOFT_MIN_N,
    GATE_SOFT_SIZE_MULT,
)
from tradingagents.quant.types import FeatureSnapshot, TradeCandidate

logger = logging.getLogger(__name__)


@dataclass
class GateResult:
    """allow | soft | veto — soft means proceed at reduced size."""

    action: str = "allow"  # allow | soft | veto
    size_mult: float = 1.0
    reasons: list[str] = field(default_factory=list)
    summary: str = ""
    similar_n: int = 0
    similar_expectancy: float = 0.0

    @property
    def hard_veto(self) -> bool:
        return self.action == "veto"


class MemoryGateEngine:
    """Gate 2 memory interrogation. Fail-open on internal errors."""

    def __init__(
        self,
        index: LedgerIndex | None = None,
        playbook: Playbook | None = None,
        breakers: CircuitBreakers | None = None,
        *,
        soft_min_n: int = GATE_SOFT_MIN_N,
        hard_min_n: int = GATE_HARD_MIN_N,
        soft_size_mult: float = GATE_SOFT_SIZE_MULT,
        fp_min_n: int = FINGERPRINT_MIN_N,
        fp_loss_rate: float = FINGERPRINT_LOSS_RATE,
        fp_repeat_bars: int = FINGERPRINT_REPEAT_BARS_15M,
        enabled: bool = True,
        log_only: bool = False,
    ):
        self.index = index
        self.playbook = playbook or Playbook()
        self.breakers = breakers or CircuitBreakers()
        self.soft_min_n = soft_min_n
        self.hard_min_n = hard_min_n
        self.soft_size_mult = soft_size_mult
        self.fp_min_n = fp_min_n
        self.fp_loss_rate = fp_loss_rate
        self.fp_repeat_bars = fp_repeat_bars
        self.enabled = enabled
        self.log_only = log_only  # replay: evaluate + log, never enforce

    def evaluate(
        self,
        *,
        symbol: str,
        candidate: TradeCandidate,
        regime: str,
        features: dict[str, float] | FeatureSnapshot,
        now: datetime | None = None,
    ) -> GateResult:
        if not self.enabled:
            return GateResult(summary="gates: disabled")
        try:
            return self._evaluate(
                symbol=symbol,
                candidate=candidate,
                regime=regime,
                features=features,
                now=now or datetime.now(timezone.utc),
            )
        except Exception:  # noqa: BLE001 — fail open
            logger.exception("MemoryGateEngine failed — fail-open allow")
            return GateResult(
                action="allow",
                size_mult=1.0,
                reasons=["gate_error_fail_open"],
                summary="gates: error (fail-open)",
            )

    def _evaluate(
        self,
        *,
        symbol: str,
        candidate: TradeCandidate,
        regime: str,
        features: dict[str, float] | FeatureSnapshot,
        now: datetime,
    ) -> GateResult:
        feats = freeze_features(features)
        side = side_from_direction(candidate.direction)
        fp = compute_fingerprint(
            symbol, candidate.strategy_name, side, regime, feats
        )
        reasons: list[str] = []
        parts: list[str] = []
        action = "allow"
        size_mult = 1.0
        similar_n = 0
        similar_exp = 0.0

        # --- Q1: similar-setup stats ---
        if self.index is not None:
            stats = self.index.similar_stats(
                symbol=symbol,
                strategy=candidate.strategy_name,
                side=side,
                regime=regime,
                features=feats,
                now=now,
            )
            similar_n = stats.n
            similar_exp = stats.expectancy
            if stats.n < self.soft_min_n:
                parts.append(f"Q1 n={stats.n} (no opinion)")
            elif stats.expectancy < 0:
                if stats.n >= self.hard_min_n:
                    action = "veto"
                    reasons.append(
                        f"Q1_hard:n={stats.n}:exp={stats.expectancy:.3f}"
                    )
                    parts.append(
                        f"Q1 n={stats.n} exp={stats.expectancy:.3f} HARD"
                    )
                else:
                    action = "soft" if action != "veto" else action
                    size_mult = min(size_mult, self.soft_size_mult)
                    reasons.append(
                        f"Q1_soft:n={stats.n}:exp={stats.expectancy:.3f}"
                    )
                    parts.append(
                        f"Q1 n={stats.n} exp={stats.expectancy:.3f} SOFT"
                    )
            else:
                parts.append(
                    f"Q1 n={stats.n} exp={stats.expectancy:.3f} ok"
                )
        else:
            parts.append("Q1 (no index)")

        # --- Q2: playbook ---
        pb_hits = self.playbook.evaluate(
            symbol=symbol,
            candidate=candidate,
            regime=regime,
            features=feats,
        )
        if not pb_hits:
            parts.append("playbook none")
        for hit in pb_hits:
            reasons.append(hit.reason)
            if hit.action == "VETO" and hit.status == "active":
                action = "veto"
                parts.append(f"playbook VETO {hit.rule_id}")
            elif hit.action == "SIZE_DOWN_50" and hit.status == "active":
                if action != "veto":
                    action = "soft"
                size_mult = min(size_mult, self.soft_size_mult)
                parts.append(f"playbook SIZE_DOWN {hit.rule_id}")
            else:
                # probation / LOG — observe only
                parts.append(f"playbook_probation:{hit.rule_id}")

        # --- Q3: bad fingerprint + repeat-loss dedupe ---
        if self.index is not None and fp:
            fp_stats = self.index.fingerprint_stats(fp)
            if (
                fp_stats.n >= self.fp_min_n
                and fp_stats.loss_rate >= self.fp_loss_rate
                and fp_stats.expectancy < 0
            ):
                action = "veto"
                reasons.append(
                    f"Q3_bad_fp:n={fp_stats.n}:loss_rate={fp_stats.loss_rate:.2f}"
                )
                parts.append(
                    f"fp BAD n={fp_stats.n} lr={fp_stats.loss_rate:.0%}"
                )
            else:
                parts.append("fp clean" if fp_stats.n == 0 else f"fp n={fp_stats.n} ok")

            last_loss = self.index.last_loss_for_fingerprint(fp)
            if last_loss is not None and last_loss.ts_dt is not None:
                bars = (now - last_loss.ts_dt).total_seconds() / (15 * 60)
                if bars < self.fp_repeat_bars:
                    action = "veto"
                    reasons.append(
                        f"Q3_repeat_loss:fp={fp}:bars_ago={bars:.0f}"
                    )
                    parts.append(f"fp REPEAT loss {bars:.0f} bars ago")
        else:
            parts.append("fp (no index)")

        # --- Circuit breakers ---
        breaker_hits = self.breakers.evaluate(
            symbol=symbol,
            strategy=candidate.strategy_name,
            regime=regime,
            when=now,
        )
        if not breaker_hits:
            parts.append("breakers ok")
        for bh in breaker_hits:
            action = "veto"
            reasons.append(bh.reason)
            parts.append(bh.code)

        summary = "gates: " + " | ".join(parts)

        # log_only (replay): never enforce, but still report what would happen
        if self.log_only and action != "allow":
            reasons = [f"log_only:{r}" for r in reasons]
            return GateResult(
                action="allow",
                size_mult=1.0,
                reasons=reasons,
                summary=summary + " (log-only)",
                similar_n=similar_n,
                similar_expectancy=similar_exp,
            )

        if action == "allow":
            size_mult = 1.0
        elif action == "soft":
            size_mult = min(size_mult, self.soft_size_mult)

        return GateResult(
            action=action,
            size_mult=size_mult,
            reasons=reasons,
            summary=summary,
            similar_n=similar_n,
            similar_expectancy=similar_exp,
        )


def bars_15m_ago(ts: str | datetime, now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    if isinstance(ts, str):
        t = pd.Timestamp(ts)
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        else:
            t = t.tz_convert("UTC")
        dt = t.to_pydatetime()
    else:
        dt = ts
    return (now - dt).total_seconds() / (15 * 60)
