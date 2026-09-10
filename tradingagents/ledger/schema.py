"""Trade ledger schema, fingerprinting, and sizing helpers."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from tradingagents.quant.time_contract import iso_utc
from tradingagents.quant.types import FeatureSnapshot, TradeCandidate, TradeDirection

# Features used for setup fingerprint binning (must be numeric).
FINGERPRINT_KEYS: tuple[str, ...] = (
    "adx",
    "atr_percentile",
    "volatility_percentile",
    "volume_ratio",
    "ema_diff_fast_mid",
)

# Fixed bin edges — deterministic, not data-dependent.
_PERCENTILE_EDGES = (25.0, 50.0, 75.0)  # → bins 0..3
_ADX_EDGES = (20.0, 30.0, 40.0)
_VOLUME_RATIO_EDGES = (0.8, 1.2, 1.8)


@dataclass
class LedgerRow:
    """One signal event — executed or vetoed — with frozen features + outcome slots."""

    signal_id: str
    ts: str
    symbol: str
    strategy: str
    side: str  # LONG | SHORT
    regime: str
    setup_fingerprint: str
    features: dict[str, float]
    quality_score: float
    entry: float
    stop_loss: float
    take_profit: float
    rr: float
    decision: str  # EXECUTED | VETOED
    veto_reasons: list[str] = field(default_factory=list)
    p_win: float | None = None
    size: float = 0.0
    source: str = "live"  # live | replay | backtest
    gate_results: str = ""  # human-readable gate summary
    equity_before: float | None = None  # account equity at signal time (backtest)
    # Filled after close (or virtual close for vetoed signals)
    outcome: str | None = None  # TP | SL | TIMEOUT | PARTIAL | TRAIL
    pnl_r: float | None = None
    mae_r: float | None = None
    mfe_r: float | None = None
    bars_held: int | None = None
    exit_ts: str | None = None
    # LS direct attribution (strings; not frozen features)
    setup_id: str = ""
    family: str = ""
    sweep_pool_id: str = ""
    sweep_kind: str = ""
    sweep_pool_tag: str = ""
    sweep_as_of: str = ""
    mss_as_of: str = ""
    target_kind: str = ""
    target_policy: str = ""
    geometry_ready: str = ""
    geometry_fail_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerRow:
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def new_signal_id() -> str:
    return uuid.uuid4().hex


def utc_now_iso() -> str:
    return iso_utc()


def _bin_edges(value: float, edges: tuple[float, ...]) -> int:
    for i, edge in enumerate(edges):
        if value < edge:
            return i
    return len(edges)


def _bin_feature(key: str, value: float, *, atr: float = 0.0) -> int:
    if key in ("atr_percentile", "volatility_percentile"):
        return _bin_edges(value, _PERCENTILE_EDGES)
    if key == "adx":
        return _bin_edges(value, _ADX_EDGES)
    if key == "volume_ratio":
        return _bin_edges(value, _VOLUME_RATIO_EDGES)
    if key.startswith("ema_diff"):
        # Normalize by ATR when available so bins are scale-free across symbols.
        norm = value / atr if atr > 0 else value
        return _bin_edges(norm, (-0.5, 0.0, 0.5))
    return _bin_edges(value, _PERCENTILE_EDGES)


def compute_fingerprint(
    symbol: str,
    strategy: str,
    side: str,
    regime: str,
    features: dict[str, float] | FeatureSnapshot,
) -> str:
    """Hash of symbol + strategy + side + regime + quartile-binned key features."""
    vals = features.values if isinstance(features, FeatureSnapshot) else features
    atr = float(vals.get("atr", 0.0))
    parts = [symbol.upper(), strategy, side.upper(), regime]
    for key in FINGERPRINT_KEYS:
        raw = float(vals.get(key, 0.0))
        parts.append(f"{key}={_bin_feature(key, raw, atr=atr)}")
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


def freeze_features(snap: FeatureSnapshot | dict[str, float] | None) -> dict[str, float]:
    if snap is None:
        return {}
    if isinstance(snap, FeatureSnapshot):
        return {k: float(v) for k, v in snap.values.items()}
    return {k: float(v) for k, v in snap.items()}


def side_from_direction(direction: TradeDirection | str) -> str:
    raw = direction.value if isinstance(direction, TradeDirection) else str(direction)
    lower = raw.lower()
    if lower == "long":
        return "LONG"
    if lower == "short":
        return "SHORT"
    return raw.upper()


def allocation_size(
    entry: float,
    *,
    equity_usd: float,
    base_risk_pct: float,
    reserved_notional: float = 0.0,
    leverage_enabled: bool = False,
    max_leverage: float = 1.0,
) -> float:
    """Units from allocation of available equity (Model A).

    notional = available_equity × base_risk_pct × leverage
    size = notional / entry

    Stop distance is NOT used — it only defines SL/TP and R multiples.
    """
    available = max(0.0, float(equity_usd) - float(reserved_notional))
    lev = max(1.0, float(max_leverage)) if leverage_enabled else 1.0
    notional = available * float(base_risk_pct) * lev
    entry_f = float(entry)
    if entry_f <= 0 or notional <= 0:
        return 0.0
    return notional / entry_f


def risk_to_stop_size(
    entry: float,
    stop_loss: float,
    *,
    risk_dollars: float,
) -> float:
    """Units so that a stop-out loses approximately ``risk_dollars``.

    size = risk_dollars / |entry − stop|
    Returns 0 when stop distance or risk is non-positive.
    """
    stop_dist = abs(float(entry) - float(stop_loss))
    risk = float(risk_dollars)
    if stop_dist <= 0 or risk <= 0:
        return 0.0
    return risk / stop_dist


def risk_based_size(
    entry: float,
    stop_loss: float,
    *,
    equity_usd: float,
    base_risk_pct: float,
    reserved_notional: float = 0.0,
    leverage_enabled: bool = False,
    max_leverage: float = 1.0,
) -> float:
    """Deprecated Model A alias (stop ignored). Prefer :func:`allocation_size` or
    :func:`risk_to_stop_size` for prop mode.
    """
    del stop_loss  # stop no longer drives size (allocation model A)
    return allocation_size(
        entry,
        equity_usd=equity_usd,
        base_risk_pct=base_risk_pct,
        reserved_notional=reserved_notional,
        leverage_enabled=leverage_enabled,
        max_leverage=max_leverage,
    )


def effective_risk_dollars(entry: float, stop_loss: float, size: float) -> float:
    """USD lost at stop for this sized position (= 1R in dollars)."""
    return abs(float(entry) - float(stop_loss)) * abs(float(size))


def pnl_in_r(entry: float, stop_loss: float, exit_price: float, *, long: bool) -> float:
    risk = abs(float(entry) - float(stop_loss)) or 1e-12
    if long:
        return (float(exit_price) - float(entry)) / risk
    return (float(entry) - float(exit_price)) / risk


def build_ledger_row(
    *,
    symbol: str,
    candidate: TradeCandidate,
    regime: str,
    features: dict[str, float] | FeatureSnapshot,
    decision: str,
    size: float,
    veto_reasons: list[str] | None = None,
    ts: str | None = None,
    signal_id: str | None = None,
    source: str = "live",
    gate_results: str = "",
    equity_before: float | None = None,
    p_win: float | None = None,
) -> LedgerRow:
    frozen = freeze_features(features)
    side = side_from_direction(candidate.direction)
    fp = compute_fingerprint(symbol, candidate.strategy_name, side, regime, frozen)
    diag = candidate.diagnostics or {}

    def _diag(key: str) -> str:
        raw = diag.get(key)
        if raw is None:
            return ""
        return str(raw)

    def _diag_flag(key: str) -> str:
        raw = diag.get(key)
        if raw is None or raw == "":
            return ""
        if isinstance(raw, bool):
            return "true" if raw else "false"
        s = str(raw).strip().lower()
        if s in ("1", "true", "yes", "confirmed"):
            return "true"
        if s in ("0", "false", "no", "rejected"):
            return "false"
        return str(raw)

    return LedgerRow(
        signal_id=signal_id or new_signal_id(),
        ts=ts or utc_now_iso(),
        symbol=symbol.upper(),
        strategy=candidate.strategy_name,
        side=side,
        regime=regime,
        setup_fingerprint=fp,
        features=frozen,
        quality_score=float(candidate.candidate_score),
        entry=float(candidate.entry),
        stop_loss=float(candidate.stop_loss),
        take_profit=float(candidate.take_profit),
        rr=float(candidate.risk_reward),
        decision=decision,
        veto_reasons=list(veto_reasons or []),
        p_win=float(p_win) if p_win is not None else None,
        size=float(size),
        source=source or "live",
        gate_results=gate_results or "",
        equity_before=float(equity_before) if equity_before is not None else None,
        setup_id=_diag("setup_id"),
        family=_diag("family"),
        sweep_pool_id=_diag("sweep_pool_id"),
        sweep_kind=_diag("sweep_kind"),
        sweep_pool_tag=_diag("sweep_pool_tag"),
        sweep_as_of=_diag("sweep_as_of"),
        mss_as_of=_diag("mss_as_of"),
        target_kind=_diag("target_kind") or _diag("tp_kind"),
        target_policy=_diag("target_policy"),
        geometry_ready=_diag_flag("geometry_ready"),
        geometry_fail_reason=_diag("geometry_fail_reason"),
    )
