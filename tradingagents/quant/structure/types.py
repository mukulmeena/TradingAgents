"""LS structure snapshot — JSON-friendly, not stored on HTF MarketContext cache."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def _round(val: float | None, nd: int = 6) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd)


@dataclass
class SwingPoint:
    price: float
    time: str  # pivot candle
    kind: str  # high | low
    index: int  # pivot index
    timeframe: str
    confirmed_at: str = ""  # right-hand confirmation candle (i+n)
    confirm_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "price": round(float(self.price), 6),
            "time": self.time,
            "kind": self.kind,
            "index": int(self.index),
            "timeframe": self.timeframe,
            "confirmed_at": self.confirmed_at,
            "confirm_index": self.confirm_index,
        }


def make_pool_id(kind: str, price: float, confirmed_at: str | None = None) -> str:
    return f"{kind}:{round(float(price), 2)}:{confirmed_at or ''}"


@dataclass
class LiquidityPool:
    price: float
    kind: str
    tag: str  # internal | external
    time: str | None = None
    confirmed_at: str | None = None
    pool_id: str = ""
    state: str = "active"  # forming | active | consumed | cooldown

    def __post_init__(self) -> None:
        if not self.pool_id:
            self.pool_id = make_pool_id(self.kind, self.price, self.confirmed_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "price": round(float(self.price), 6),
            "kind": self.kind,
            "tag": self.tag,
            "time": self.time,
            "confirmed_at": self.confirmed_at,
            "pool_id": self.pool_id,
            "state": self.state,
        }


@dataclass
class SweepEvent:
    swept: bool = False
    side: str = "none"  # buy | sell | none
    pool_price: float | None = None
    pool_kind: str = ""
    pool_id: str = ""
    pool_tag: str = ""
    select_reason: str = ""
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    candidates: list[dict[str, Any]] = field(default_factory=list)
    internal_suppressed: bool = False
    internal_suppressed_n: int = 0
    internal_would_location: bool = False
    internal_would_bias: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "swept": bool(self.swept),
            "side": self.side,
            "pool_price": _round(self.pool_price),
            "pool_kind": self.pool_kind,
            "pool_id": self.pool_id,
            "pool_tag": self.pool_tag,
            "select_reason": self.select_reason,
            "high": round(float(self.high), 6),
            "low": round(float(self.low), 6),
            "close": round(float(self.close), 6),
            "candidates": list(self.candidates or []),
            "internal_suppressed": bool(self.internal_suppressed),
            "internal_suppressed_n": int(self.internal_suppressed_n),
            "internal_would_location": bool(self.internal_would_location),
            "internal_would_bias": bool(self.internal_would_bias),
        }


@dataclass
class FVGZone:
    top: float
    bottom: float
    direction: str  # bull | bear
    index: int
    timeframe: str
    size_atr: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "top": round(float(self.top), 6),
            "bottom": round(float(self.bottom), 6),
            "direction": self.direction,
            "index": int(self.index),
            "timeframe": self.timeframe,
            "size_atr": round(float(self.size_atr), 6),
        }


@dataclass
class DisplacementStats:
    range: float = 0.0
    median_range: float = 0.0
    range_ratio: float = 0.0
    body_ratio: float = 0.0
    disp_atr: float = 0.0
    bars_after_sweep: int | None = None
    closed_through_opposing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "range": round(float(self.range), 6),
            "median_range": round(float(self.median_range), 6),
            "range_ratio": round(float(self.range_ratio), 6),
            "body_ratio": round(float(self.body_ratio), 6),
            "disp_atr": round(float(self.disp_atr), 6),
            "bars_after_sweep": self.bars_after_sweep,
            "closed_through_opposing": bool(self.closed_through_opposing),
        }


@dataclass
class ReversalGeometry:
    """Counterfactual LS14 reversal geometry. Not an arming or fill gate."""

    geometry_ready: bool = False
    extension: float = 0.0
    extension_atr: float = 0.0
    sweep_as_of: str = ""
    mss_as_of: str = ""
    mss_side: str = ""
    fail_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "geometry_ready": bool(self.geometry_ready),
            "extension": round(float(self.extension), 6),
            "extension_atr": round(float(self.extension_atr), 6),
            "sweep_as_of": self.sweep_as_of,
            "mss_as_of": self.mss_as_of,
            "mss_side": self.mss_side,
            "fail_reason": self.fail_reason,
        }


@dataclass
class StructureSnapshot:
    as_of: str = ""
    bias_1h: str = "neutral"
    bias_15m: str = "neutral"
    bias_aligned: bool = False
    atr_15m: float = 0.0
    swings_15m: list[SwingPoint] = field(default_factory=list)
    swings_1h: list[SwingPoint] = field(default_factory=list)
    pdh: float | None = None
    pdl: float | None = None
    sessions: dict[str, dict[str, float | None]] = field(default_factory=dict)
    pools: list[LiquidityPool] = field(default_factory=list)
    at_poi: bool = False
    poi_price: float | None = None
    poi_kind: str = ""
    sweep: SweepEvent = field(default_factory=SweepEvent)
    fvg: FVGZone | None = None
    displacement: DisplacementStats = field(default_factory=DisplacementStats)
    mss: bool = False
    mss_level: float | None = None
    mss_side: str = "none"
    geometry: ReversalGeometry = field(default_factory=ReversalGeometry)
    bar_open: float = 0.0
    bar_high: float = 0.0
    bar_low: float = 0.0
    bar_close: float = 0.0

    def to_journal(self) -> dict[str, Any]:
        last_high_15 = next((s for s in reversed(self.swings_15m) if s.kind == "high"), None)
        last_low_15 = next((s for s in reversed(self.swings_15m) if s.kind == "low"), None)
        last_high_1h = next((s for s in reversed(self.swings_1h) if s.kind == "high"), None)
        last_low_1h = next((s for s in reversed(self.swings_1h) if s.kind == "low"), None)
        return {
            "as_of": self.as_of,
            "bias_1h": self.bias_1h,
            "bias_15m": self.bias_15m,
            "bias_aligned": bool(self.bias_aligned),
            "atr_15m": round(float(self.atr_15m), 6),
            "swing_high_15m": _round(last_high_15.price if last_high_15 else None),
            "swing_low_15m": _round(last_low_15.price if last_low_15 else None),
            "swing_high_1h": _round(last_high_1h.price if last_high_1h else None),
            "swing_low_1h": _round(last_low_1h.price if last_low_1h else None),
            "swings_15m": [s.to_dict() for s in self.swings_15m],
            "swings_1h": [s.to_dict() for s in self.swings_1h],
            "pdh": _round(self.pdh),
            "pdl": _round(self.pdl),
            "sessions": {
                name: {
                    "high": _round(vals.get("high") if isinstance(vals, dict) else None),
                    "low": _round(vals.get("low") if isinstance(vals, dict) else None),
                }
                for name, vals in (self.sessions or {}).items()
            },
            "pools": [p.to_dict() for p in self.pools],
            "at_poi": bool(self.at_poi),
            "poi_price": _round(self.poi_price),
            "poi_kind": self.poi_kind,
            "sweep": self.sweep.to_dict(),
            "fvg": self.fvg.to_dict() if self.fvg is not None else None,
            "displacement": self.displacement.to_dict(),
            "mss": bool(self.mss),
            "mss_level": _round(self.mss_level),
            "mss_side": self.mss_side,
            "geometry": self.geometry.to_dict(),
            "bar_open": round(float(self.bar_open), 6),
            "bar_high": round(float(self.bar_high), 6),
            "bar_low": round(float(self.bar_low), 6),
            "bar_close": round(float(self.bar_close), 6),
        }
