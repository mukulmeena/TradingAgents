"""FundedNext / prop-firm risk gates (Stellar 2-Step $100K defaults).

Hard-vetoes before opens when PROP_MODE is on. Crypto archive path leaves
PROP_MODE=False so this module is idle.

DLL includes floating PnL. MLL is static from initial account size.
Open risk uses |entry−stop|×size (mandatory SL). See .cursor/fundingNext/RULES.md.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from tradingagents.ledger.schema import effective_risk_dollars
from tradingagents.live.config import (
    PROP_ACCOUNT_SIZE,
    PROP_DLL_INTERNAL_PCT,
    PROP_MAX_RISK_DOLLARS_HARD,
    PROP_MIN_HOLD_SECONDS,
    PROP_MLL_INTERNAL_PCT,
    PROP_MODE,
    PROP_OPEN_RISK_INTERNAL_PCT,
    PROP_PHASE,
    PROP_SERVER_TZ,
    PROP_SWAP_BUFFER_USD,
    PROP_SWAP_WED_MULT,
)
from tradingagents.quant.time_contract import to_utc

logger = logging.getLogger(__name__)


@dataclass
class PropGateResult:
    action: str = "allow"  # allow | veto
    reasons: list[str] = field(default_factory=list)
    summary: str = ""

    @property
    def hard_veto(self) -> bool:
        return self.action == "veto"


def _parse_tz(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        return ZoneInfo("UTC")


def _as_utc(when: Any | None = None) -> datetime:
    """Coerce candle/ledger stamps (str | datetime | Timestamp) to aware UTC.

    Live M5 closes pass naive ISO strings; treating them as UTC matches the
    OHLCV contract. Unparseable values fall back to wall-clock UTC.
    """
    if when is None:
        return datetime.now(timezone.utc)
    parsed = to_utc(when)
    if parsed is None:
        return datetime.now(timezone.utc)
    return parsed.to_pydatetime()


def position_risk_dollars(pos: Any) -> float:
    """USD at risk to stop for an open position-like object."""
    return effective_risk_dollars(
        float(pos.entry),
        float(pos.stop_loss),
        float(pos.size),
    )


def remaining_stop_risk_usd(pos: Any, mark_price: float | None) -> float:
    """USD still at risk if the stop is hit from the current mark."""
    sl = float(getattr(pos, "stop_loss", 0.0) or 0.0)
    size = float(getattr(pos, "size", 0.0) or 0.0)
    if size <= 0 or sl <= 0:
        return 0.0
    long = str(getattr(pos, "direction", "")).strip().lower() == "long"
    if mark_price is None or float(mark_price) <= 0:
        return position_risk_dollars(pos)
    px = float(mark_price)
    if long:
        return max(0.0, (px - sl) * size)
    return max(0.0, (sl - px) * size)


def _remaining_stop_risk(positions: list[Any], marks: dict[str, float]) -> float:
    total = 0.0
    for pos in positions:
        sym = str(getattr(pos, "asset", "") or "").upper()
        total += remaining_stop_risk_usd(pos, marks.get(sym))
    return total


def floating_pnl_usd(positions: list[Any], mark_price: float | None) -> float:
    if mark_price is None or not positions:
        return 0.0
    px = float(mark_price)
    total = 0.0
    for pos in positions:
        entry = float(pos.entry)
        size = float(pos.size)
        long = str(pos.direction).strip().lower() == "long"
        total += (px - entry) * size if long else (entry - px) * size
    return total


@dataclass
class PropRiskGate:
    """Fail-closed on missing SL / breach; idle when enabled=False."""

    enabled: bool = PROP_MODE
    account_size: float = PROP_ACCOUNT_SIZE
    dll_internal_pct: float = PROP_DLL_INTERNAL_PCT
    mll_internal_pct: float = PROP_MLL_INTERNAL_PCT
    open_risk_internal_pct: float = PROP_OPEN_RISK_INTERNAL_PCT
    min_hold_seconds: float = PROP_MIN_HOLD_SECONDS
    phase: str = PROP_PHASE
    server_tz: str = PROP_SERVER_TZ
    # Paper-path fee/swap approximation (MT5 live should pass mark_equity_override).
    swap_buffer_usd: float = PROP_SWAP_BUFFER_USD
    swap_wed_mult: float = PROP_SWAP_WED_MULT

    _day_key: str = ""
    _day_start_equity: float = 0.0

    def dll_dollars(self) -> float:
        return float(self.account_size) * float(self.dll_internal_pct)

    def mll_floor(self) -> float:
        return float(self.account_size) * (1.0 - float(self.mll_internal_pct))

    def mark_equity_breach(
        self,
        *,
        equity_usd: float,
        open_positions: list[Any] | None = None,
        mark_prices: dict[str, float] | None = None,
        when: Any | None = None,
        mark_equity_override: float | None = None,
    ) -> PropGateResult:
        """Continuous DLL/MLL check for already-open positions (not an entry gate)."""
        if not self.enabled:
            return PropGateResult(action="allow", summary="prop: off")
        opens = list(open_positions or [])
        marks = mark_prices or {}
        floating = 0.0
        for pos in opens:
            sym = str(getattr(pos, "asset", "") or "").upper()
            floating += floating_pnl_usd([pos], marks.get(sym))
        if mark_equity_override is not None:
            mark_equity = float(mark_equity_override)
        else:
            buf = self._swap_buffer_for(when)
            mark_equity = float(equity_usd) + floating - buf
        self._roll_day(mark_equity=mark_equity, when=when)
        reasons: list[str] = []
        floor = self.mll_floor()
        if mark_equity <= floor:
            reasons.append(f"prop_mll:equity={mark_equity:.2f}<=floor={floor:.2f}")
        day_loss = max(0.0, float(self._day_start_equity) - mark_equity)
        dll_cap = self.dll_dollars()
        if day_loss >= dll_cap:
            reasons.append(f"prop_dll:day_loss={day_loss:.2f}>={dll_cap:.2f}")
        if reasons:
            return PropGateResult(
                action="veto",
                reasons=reasons,
                summary="prop: MARK BREACH " + "; ".join(reasons),
            )
        return PropGateResult(
            action="allow",
            summary=f"prop: mark ok equity={mark_equity:.2f} day_loss={day_loss:.2f}",
        )

    def open_risk_cap_dollars(self) -> float:
        return float(self.account_size) * float(self.open_risk_internal_pct)

    def _swap_buffer_for(self, when: Any | None) -> float:
        """Conservative overnight swap/fee buffer; Wed×mult for gold commodities."""
        base = max(0.0, float(self.swap_buffer_usd))
        if base <= 0:
            return 0.0
        tz = _parse_tz(self.server_tz)
        local = _as_utc(when).astimezone(tz)
        # Monday=0 … Wednesday=2
        if int(local.weekday()) == 2:
            return base * float(self.swap_wed_mult)
        return base

    def _roll_day(self, *, mark_equity: float, when: Any | None = None) -> None:
        tz = _parse_tz(self.server_tz)
        local = _as_utc(when).astimezone(tz)
        key = local.strftime("%Y-%m-%d")
        if key != self._day_key:
            self._day_key = key
            self._day_start_equity = float(mark_equity)
            logger.info(
                "PropRiskGate day roll %s start_equity=%.2f tz=%s",
                key,
                self._day_start_equity,
                self.server_tz,
            )

    def evaluate_open(
        self,
        *,
        entry: float,
        stop_loss: float | None,
        size: float,
        equity_usd: float,
        open_positions: list[Any] | None = None,
        mark_prices: dict[str, float] | None = None,
        when: datetime | None = None,
        mark_equity_override: float | None = None,
    ) -> PropGateResult:
        """Veto before submitting a new open."""
        if not self.enabled:
            return PropGateResult(action="allow", summary="prop: off")

        reasons: list[str] = []
        opens = list(open_positions or [])
        marks = mark_prices or {}

        # --- mandatory SL ---
        try:
            sl = float(stop_loss) if stop_loss is not None else 0.0
        except (TypeError, ValueError):
            sl = 0.0
        stop_dist = abs(float(entry) - sl)
        if sl <= 0 or stop_dist <= 0:
            reasons.append("prop_no_sl")

        # --- floating + mark equity (fees/swaps) ---
        # Prefer broker equity (incl. swap/commission) when provided; else
        # paper path: equity + floating − overnight swap buffer.
        floating = 0.0
        for pos in opens:
            sym = str(getattr(pos, "asset", "") or "").upper()
            floating += floating_pnl_usd([pos], marks.get(sym))
        if mark_equity_override is not None:
            mark_equity = float(mark_equity_override)
            equity_src = "mt5"
        else:
            buf = self._swap_buffer_for(when)
            mark_equity = float(equity_usd) + floating - buf
            equity_src = f"paper-buf={buf:.2f}"
        self._roll_day(mark_equity=mark_equity, when=when)

        # --- static MLL floor ---
        floor = self.mll_floor()
        if mark_equity <= floor:
            reasons.append(
                f"prop_mll:equity={mark_equity:.2f}<=floor={floor:.2f}"
            )

        # --- daily loss (initial-balance %) ---
        day_loss = max(0.0, float(self._day_start_equity) - mark_equity)
        dll_cap = self.dll_dollars()
        if day_loss >= dll_cap:
            reasons.append(
                f"prop_dll:day_loss={day_loss:.2f}>={dll_cap:.2f}"
            )

        # --- aggregate open risk incl. new trade ---
        open_risk = sum(position_risk_dollars(p) for p in opens)
        new_risk = (
            effective_risk_dollars(float(entry), sl, float(size))
            if stop_dist > 0 and float(size) > 0
            else 0.0
        )
        # Missing SL → treat new leg as full account risk (firm semantics)
        if "prop_no_sl" in reasons:
            new_risk = float(self.account_size)
        # Hard per-trade ceiling (independent of pct / soft size multipliers).
        hard_cap = float(PROP_MAX_RISK_DOLLARS_HARD)
        if hard_cap > 0 and new_risk > hard_cap + 1e-9:
            reasons.append(
                f"prop_per_trade_risk:new={new_risk:.2f}>hard={hard_cap:.2f}"
            )
        total_risk = open_risk + new_risk
        risk_cap = self.open_risk_cap_dollars()
        if total_risk > risk_cap + 1e-9:
            reasons.append(
                f"prop_open_risk:total={total_risk:.2f}>cap={risk_cap:.2f}"
            )

        remaining_open = _remaining_stop_risk(opens, marks)
        projected_daily = day_loss + remaining_open + new_risk
        if projected_daily > dll_cap + 1e-9:
            reasons.append(
                f"prop_dll_projected:day={day_loss:.2f}+open_stop={remaining_open:.2f}"
                f"+new={new_risk:.2f}>{dll_cap:.2f}"
            )
        projected_eq = mark_equity - remaining_open - new_risk
        if projected_eq <= floor:
            reasons.append(
                f"prop_mll_projected:eq={mark_equity:.2f}-stops={remaining_open:.2f}"
                f"-new={new_risk:.2f}<=floor={floor:.2f}"
            )

        if reasons:
            summary = "prop: VETO " + "; ".join(reasons)
            return PropGateResult(action="veto", reasons=reasons, summary=summary)

        summary = (
            f"prop: allow phase={self.phase} "
            f"day_loss={day_loss:.2f}/{dll_cap:.2f} "
            f"open_risk={total_risk:.2f}/{risk_cap:.2f} "
            f"equity={mark_equity:.2f} ({equity_src})"
        )
        return PropGateResult(action="allow", summary=summary)

    def allow_early_close(
        self,
        *,
        opened_at: str | datetime | None,
        when: datetime | None = None,
        force: bool = False,
    ) -> PropGateResult:
        """Block discretionary closes before min hold (SL/forced exits pass)."""
        if not self.enabled or force:
            return PropGateResult(action="allow", summary="prop: close ok")
        if opened_at is None:
            return PropGateResult(action="allow", summary="prop: close ok (no open ts)")

        now = _as_utc(when)
        if isinstance(opened_at, datetime):
            opened = _as_utc(opened_at)
        else:
            try:
                raw = str(opened_at).replace("Z", "+00:00")
                opened = _as_utc(datetime.fromisoformat(raw))
            except ValueError:
                return PropGateResult(action="allow", summary="prop: close ok (bad ts)")

        held = (now - opened).total_seconds()
        if held < float(self.min_hold_seconds):
            reason = (
                f"prop_quick_strike:held={held:.0f}s"
                f"<min={float(self.min_hold_seconds):.0f}s"
            )
            return PropGateResult(
                action="veto",
                reasons=[reason],
                summary=f"prop: VETO {reason}",
            )
        return PropGateResult(
            action="allow",
            summary=f"prop: close ok held={held:.0f}s",
        )
