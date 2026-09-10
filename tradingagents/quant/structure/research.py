"""Cycle 3 occurrence rows — compact JSONL, not the live journal dump."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tradingagents.quant.structure.liquidity import session_name_for_ts
from tradingagents.quant.structure.types import StructureSnapshot

SWEEP_KIND_CODE: dict[str, float] = {
    "pdh": 1.0,
    "pdl": 2.0,
    "asia_high": 3.0,
    "asia_low": 4.0,
    "london_high": 5.0,
    "london_low": 6.0,
    "ny_high": 7.0,
    "ny_low": 8.0,
    "h1_swing_high": 9.0,
    "h1_swing_low": 10.0,
    "swing_high": 11.0,
    "swing_low": 12.0,
    "eqh": 13.0,
    "eql": 14.0,
    # build_pools emits equal_high / equal_low; eqh/eql stay as aliases.
    "equal_high": 13.0,
    "equal_low": 14.0,
}


def sweep_kind_code(kind: str | None) -> float:
    """Journal code for a pool kind. 0.0 = unknown (do not treat as a valid edge)."""
    k = str(kind or "").strip().lower()
    return float(SWEEP_KIND_CODE.get(k, 0.0))


_KIND_FROM_CODE: dict[float, str] = {
    1.0: "pdh",
    2.0: "pdl",
    3.0: "asia_high",
    4.0: "asia_low",
    5.0: "london_high",
    6.0: "london_low",
    7.0: "ny_high",
    8.0: "ny_low",
    9.0: "h1_swing_high",
    10.0: "h1_swing_low",
    11.0: "swing_high",
    12.0: "swing_low",
    13.0: "equal_high",
    14.0: "equal_low",
}


def sweep_kind_from_code(code: Any) -> str:
    try:
        return str(_KIND_FROM_CODE.get(float(code), ""))
    except (TypeError, ValueError):
        return ""


def family_from_code(code: Any) -> str:
    try:
        v = float(code)
    except (TypeError, ValueError):
        return ""
    if abs(v - 1.0) < 1e-9:
        return "continuation"
    if abs(v - 2.0) < 1e-9:
        return "external_reversal"
    return ""


SESSION_CODE: dict[str, float] = {
    "unknown": 0.0,
    "off": 0.0,
    "asia": 1.0,
    "london": 2.0,
    "ny": 3.0,
}


def snap_research_fields(
    snap: StructureSnapshot,
    *,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fvg = snap.fvg
    d = snap.displacement
    sweep = snap.sweep
    return {
        "bar_as_of": snap.as_of,
        "session": session_name_for_ts(snap.as_of, params=params),
        "range_ratio": round(float(d.range_ratio or 0.0), 6),
        "body_ratio": round(float(d.body_ratio or 0.0), 6),
        "disp_atr": round(float(d.disp_atr or 0.0), 6),
        "fvg_size_atr": round(float(fvg.size_atr if fvg is not None else 0.0), 6),
        "fvg_direction": fvg.direction if fvg is not None else "",
        "at_poi": bool(snap.at_poi),
        "bias_1h": snap.bias_1h,
        "bias_15m": snap.bias_15m,
        "bias_aligned": bool(snap.bias_aligned),
        "mss": bool(snap.mss),
        "atr_15m": round(float(snap.atr_15m or 0.0), 6),
        "sweep_pool_id": str(sweep.pool_id or ""),
        "sweep_pool_tag": str(sweep.pool_tag or ""),
        "select_reason": str(sweep.select_reason or ""),
        "sweep_candidates": list(sweep.candidates or []),
        "internal_suppressed": bool(sweep.internal_suppressed),
        "internal_suppressed_n": int(sweep.internal_suppressed_n or 0),
        "internal_would_location": bool(sweep.internal_would_location),
        "internal_would_bias": bool(sweep.internal_would_bias),
        "geometry_ready": bool(snap.geometry.geometry_ready),
        "extension": round(float(snap.geometry.extension or 0.0), 6),
        "extension_atr": round(float(snap.geometry.extension_atr or 0.0), 6),
        "geometry_fail_reason": str(snap.geometry.fail_reason or ""),
        "geometry_mss_side": str(snap.geometry.mss_side or ""),
        "geometry_sweep_as_of": str(snap.geometry.sweep_as_of or ""),
        "geometry_mss_as_of": str(snap.geometry.mss_as_of or ""),
    }


def sweep_scan_event(snap: StructureSnapshot) -> dict[str, Any]:
    s = snap.sweep
    winner_family = ""
    if s.swept:
        winner_family = (
            "continuation" if str(s.pool_tag or "") == "internal" else "external_reversal"
        )
    return {
        "event": "ls_sweep_scan",
        "swept": bool(s.swept),
        "side": s.side,
        "pool_id": str(s.pool_id or ""),
        "pool_kind": str(s.pool_kind or ""),
        "pool_tag": str(s.pool_tag or ""),
        "select_reason": str(s.select_reason or ""),
        "winner_family": winner_family,
        "candidates": list(s.candidates or []),
        "internal_suppressed": bool(s.internal_suppressed),
        "internal_suppressed_n": int(s.internal_suppressed_n or 0),
        "internal_would_location": bool(s.internal_would_location),
        "internal_would_bias": bool(s.internal_would_bias),
        "at_poi": bool(snap.at_poi),
    }


def append_ls_occurrences(
    path: Path | str,
    *,
    symbol: str,
    snap: StructureSnapshot,
    events: list[dict[str, Any]],
    params: dict[str, Any] | None = None,
) -> None:
    if not events:
        return
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    extras = snap_research_fields(snap, params=params)
    extras["symbol"] = str(symbol).upper()
    with dest.open("a", encoding="utf-8") as fh:
        for ev in events:
            row = {**extras, **ev}
            fh.write(json.dumps(row, default=str, separators=(",", ":")) + "\n")
