#!/usr/bin/env python3
"""LS occurrence + trade-outcome histograms with direct attribution.

Reads ``ls_occurrences.jsonl`` and trades parquet/csv. Does not join outcomes
by nearest retrace timestamp. Legacy runs decode ``family_code`` /
``sweep_kind_code`` from frozen features.

Usage:
    py -3 scripts/analyze_ls_research.py bt-ls-research
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.quant.structure.liquidity import session_name_for_ts
from tradingagents.quant.structure.research import family_from_code, sweep_kind_from_code

BT = ROOT / "tradingagents" / "live" / "backtest"

RANGE_BINS = (0.5, 1.0, 1.5, 2.0, 3.0)
FVG_BINS = (0.25, 0.5, 0.75, 1.0, 1.5)
BODY_BINS = (0.4, 0.55, 0.7, 0.85)
RR_BINS = (1.6, 2.0, 2.5, 3.0)
STOP_BPS_BINS = (20.0, 50.0, 100.0, 200.0)
BARS_HELD_BINS = (12.0, 24.0, 48.0, 96.0)
BE_R = 0.5
TRAIL_ARM_R = 1.25
MAX_HOLD_BARS_5M = 96
MIN_SLICE_N = 20
MIN_HALF_N = 10
INTERNAL_KINDS = ("swing_high", "swing_low", "equal_high", "equal_low", "eqh", "eql")
# Geometry enforcement is extra cycle ls_geo (LS17-GEO), not session LS17.
# LS18 is the lifecycle/exit study after GEO retain — not a fill gate.
LS_GEO_CYCLE_ID = "ls_geo"
LS_GEO_PICKUP = (
    "LS17 is closed (hold, or a frozen session/regime fill gate).",
    "On the then-current freeze: geometry-confirmed exp>0 in both halves with n>=MIN_HALF_N, and rejected is a net drag (full sample and/or late half).",
    "After a counterfactual drop of geometry-rejected fills, remaining n is still usable for prop speed — or there is an explicit frequency plan. Do not enforce if speed is the only remaining fail and the cut makes speed worse with no plan.",
    "One variable: geometry_ready blocks arming or candidate emit — not a family relabel plus a second gate.",
    "Re-run vs the then-current freeze (today: bt-ls16-nearest-internal-fn). Same lookback 800, family, nearest_internal, BE/trail.",
)


def _bin_label(value: float, edges: tuple[float, ...]) -> str:
    prev = 0.0
    for e in edges:
        if value < e:
            return f"[{prev:.2g},{e})"
        prev = e
    return f">={edges[-1]:.2g}"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _hist(values: list[float], edges: tuple[float, ...]) -> dict[str, int]:
    c: Counter[str] = Counter()
    for v in values:
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            continue
        c[_bin_label(float(v), edges)] += 1
    return dict(c)


def _veto_bucket(raw: Any) -> str:
    text = str(raw or "")
    first = text.split("|", 1)[0].strip()
    if not first:
        return "unknown"
    return first.split(":", 1)[0].strip() or "unknown"


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _side_stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "exp": None, "pf": None}
    s = pd.Series(vals, dtype=float)
    gains = float(s[s > 0].sum())
    losses = float((-s[s <= 0]).sum())
    pf = round(gains / losses, 3) if losses > 0 else (999.0 if gains > 0 else 0.0)
    return {"n": len(vals), "exp": _mean(vals), "pf": pf}


def _group_stats(pairs: list[tuple[str, float]]) -> dict[str, Any]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for key, pnl in pairs:
        buckets[str(key or "unknown")].append(float(pnl))
    return {k: _side_stats(v) for k, v in sorted(buckets.items())}


def _parse_features(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _cell(row: pd.Series, name: str) -> str:
    if name not in row.index:
        return ""
    v = row[name]
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    text = str(v).strip()
    if not text or text.lower() in ("nan", "none", "<na>"):
        return ""
    return text


def _feat_num(feats: dict[str, Any], key: str) -> float | None:
    raw = feats.get(key)
    if raw is None:
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def _mfe_bucket(mfe: float | None) -> str:
    if mfe is None:
        return "unknown"
    if mfe < 0.5:
        return "<0.5R"
    if mfe < 1.25:
        return "[0.5R,1.25R)"
    return ">=1.25R"


def _trade_attr(row: pd.Series) -> dict[str, Any]:
    """Direct column first, then numeric feature codes. Never timestamp-join."""
    feats = _parse_features(row.get("features") if "features" in row.index else None)
    family = _cell(row, "family") or family_from_code(_feat_num(feats, "family_code"))
    kind = _cell(row, "sweep_kind") or sweep_kind_from_code(_feat_num(feats, "sweep_kind_code"))
    setup_id = _cell(row, "setup_id")
    ts = row.get("ts") if "ts" in row.index else None
    session = _cell(row, "session") or session_name_for_ts(ts)
    stop_bps = _feat_num(feats, "stop_bps")
    if stop_bps is None:
        entry = pd.to_numeric(row.get("entry"), errors="coerce")
        stop = pd.to_numeric(row.get("stop_loss"), errors="coerce")
        if pd.notna(entry) and pd.notna(stop) and float(entry) > 0:
            stop_bps = abs(float(entry) - float(stop)) / float(entry) * 10_000.0
    bars_in_zone = _feat_num(feats, "bars_in_zone")
    if bars_in_zone is None and "bars_in_zone" in row.index:
        bars_in_zone = _feat_num({"bars_in_zone": row.get("bars_in_zone")}, "bars_in_zone")
    rr = pd.to_numeric(row.get("rr"), errors="coerce")
    mae = pd.to_numeric(row.get("mae_r"), errors="coerce") if "mae_r" in row.index else None
    mfe = pd.to_numeric(row.get("mfe_r"), errors="coerce") if "mfe_r" in row.index else None
    held_raw = pd.to_numeric(row.get("bars_held"), errors="coerce") if "bars_held" in row.index else None
    bars_held = None if held_raw is None or pd.isna(held_raw) else int(held_raw)
    ts_p = pd.to_datetime(ts, utc=True, errors="coerce")
    month = ""
    if not pd.isna(ts_p):
        month = f"{int(ts_p.year):04d}-{int(ts_p.month):02d}"
    return {
        "setup_id": setup_id,
        "family": family or "unknown",
        "sweep_kind": kind or "unknown",
        "sweep_pool_id": _cell(row, "sweep_pool_id"),
        "sweep_pool_tag": _cell(row, "sweep_pool_tag"),
        "target_kind": _cell(row, "target_kind") or _cell(row, "tp_kind"),
        "target_policy": _cell(row, "target_policy"),
        "side": _cell(row, "side") or "unknown",
        "regime": _cell(row, "regime") or "unknown",
        "session": session or "unknown",
        "month": month or "unknown",
        "rr": None if pd.isna(rr) else float(rr),
        "stop_bps": stop_bps,
        "bars_in_zone": None if bars_in_zone is None else int(bars_in_zone),
        "mae_r": None if mae is None or pd.isna(mae) else float(mae),
        "mfe_r": None if mfe is None or pd.isna(mfe) else float(mfe),
        "geometry_ready": _geometry_ready_flag(row, feats),
        "geometry_fail_reason": _cell(row, "geometry_fail_reason"),
        "extension_atr": _feat_num(feats, "extension_atr"),
        "outcome": _cell(row, "outcome") or "unknown",
        "bars_held": None if bars_held is None else int(bars_held),
        "attribution": "direct_column" if _cell(row, "family") or _cell(row, "setup_id") else "feature_code",
    }


def _geometry_ready_flag(row: pd.Series, feats: dict[str, Any]) -> bool | None:
    text = _cell(row, "geometry_ready")
    if text:
        low = text.lower()
        if low in ("1", "true", "yes", "confirmed"):
            return True
        if low in ("0", "false", "no", "rejected"):
            return False
    num = _feat_num(feats, "geometry_ready")
    if num is None:
        return None
    return num >= 0.5


def _is_internal_kind(kind: str) -> bool:
    return str(kind or "") in INTERNAL_KINDS


def _continuation_reconcile(
    scans: list[dict[str, Any]],
    setups: list[dict[str, Any]],
) -> dict[str, Any]:
    swept = [e for e in setups if e.get("phase") == "SWEPT"]
    retrace = [e for e in setups if e.get("phase") == "RETRACE"]
    internal_swept = sum(1 for e in swept if _is_internal_kind(str(e.get("sweep_kind") or "")))
    continuation_swept = sum(1 for e in swept if str(e.get("family") or "") == "continuation")
    continuation_retrace = sum(1 for e in retrace if str(e.get("family") or "") == "continuation")

    n_scans = len(scans)
    n_with_internal = 0
    n_internal_selected = 0
    n_suppressed = 0
    n_suppressed_would_loc = 0
    n_suppressed_would_bias = 0
    n_internal_winner_loc_fail = 0
    n_internal_winner_bias_fail = 0
    for ev in scans:
        cands = list(ev.get("candidates") or [])
        internals = [c for c in cands if str(c.get("tag") or "") == "internal"]
        if internals:
            n_with_internal += 1
        if any(c.get("selected") for c in internals):
            n_internal_selected += 1
        suppressed = [c for c in internals if c.get("suppressed_by_outer")]
        if suppressed:
            n_suppressed += 1
            if any(c.get("would_location") for c in suppressed):
                n_suppressed_would_loc += 1
            if any(c.get("would_bias") for c in suppressed):
                n_suppressed_would_bias += 1
        winner_internal = str(ev.get("pool_tag") or "") == "internal" and bool(ev.get("swept"))
        if winner_internal:
            if not bool(ev.get("at_poi")):
                # location for internal requires at_poi
                loc_ok = any(
                    bool(c.get("selected")) and bool(c.get("would_location")) for c in internals
                )
                if not loc_ok:
                    n_internal_winner_loc_fail += 1
            bias_ok = any(
                bool(c.get("selected")) and bool(c.get("would_bias")) for c in internals
            )
            loc_ok = any(
                bool(c.get("selected")) and bool(c.get("would_location")) for c in internals
            )
            if loc_ok and not bias_ok:
                n_internal_winner_bias_fail += 1

    buckets = {
        "no_internal_polar_sweep": max(0, n_scans - n_with_internal) if n_scans else 0,
        "internal_suppressed_by_selection": n_suppressed,
        "location_veto": n_internal_winner_loc_fail,
        "bias_veto": n_internal_winner_bias_fail,
        "later_lifecycle": max(0, continuation_swept - continuation_retrace),
    }
    if n_scans == 0:
        if internal_swept == 0:
            primary = "no_internal_polar_or_selection_suppressed"
        elif continuation_retrace == 0 and continuation_swept == 0:
            primary = "location_or_bias_veto"
        elif continuation_retrace == 0:
            primary = "later_lifecycle"
        else:
            primary = "no_internal_polar_or_selection_suppressed"
        note = "legacy_artifact_no_scan_telemetry"
    else:
        primary = max(buckets, key=lambda k: buckets[k])
        note = ""

    return {
        "n_sweep_scans": n_scans,
        "scans_with_internal_candidate": n_with_internal,
        "scans_internal_selected": n_internal_selected,
        "scans_internal_suppressed_by_outer": n_suppressed,
        "suppressed_would_location": n_suppressed_would_loc,
        "suppressed_would_bias": n_suppressed_would_bias,
        "internal_winner_location_fail": n_internal_winner_loc_fail,
        "internal_winner_bias_fail": n_internal_winner_bias_fail,
        "swept_internal_kind": internal_swept,
        "swept_continuation_family": continuation_swept,
        "retrace_continuation_family": continuation_retrace,
        "lifecycle_drop_continuation": max(0, continuation_swept - continuation_retrace),
        "bucket_counts": buckets if n_scans else {},
        "primary_bucket": primary,
        "note": note,
    }


def _half_mid(ts_values: list[Any]) -> pd.Timestamp | None:
    parsed = pd.to_datetime(pd.Series(ts_values), utc=True, errors="coerce").dropna()
    if parsed.empty:
        return None
    return parsed.median()


def _half_of(ts: Any, mid: pd.Timestamp | None) -> str:
    t = pd.to_datetime(ts, utc=True, errors="coerce")
    if pd.isna(t) or mid is None:
        return "unknown"
    return "early" if t < mid else "late"


def _artifact_lookback(run: Path) -> int:
    for name in ("run_config.json", "summary.json"):
        path = run / name
        if not path.exists():
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "lookback" in meta:
            try:
                return int(meta["lookback"])
            except (TypeError, ValueError):
                continue
        nested = meta.get("meta") if isinstance(meta.get("meta"), dict) else {}
        if "lookback" in nested:
            try:
                return int(nested["lookback"])
            except (TypeError, ValueError):
                continue
    return 800


def _artifact_ls_param(run: Path, key: str) -> str:
    for name in ("run_config.json", "summary.json"):
        path = run / name
        if not path.exists():
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        rp = meta.get("resolved_params")
        if not isinstance(rp, dict):
            nested = meta.get("meta") if isinstance(meta.get("meta"), dict) else {}
            rp = nested.get("resolved_params") if isinstance(nested, dict) else {}
        if not isinstance(rp, dict):
            continue
        for block_key, block in rp.items():
            if block_key == "profile" or not isinstance(block, dict):
                continue
            ls = ((block.get("strategies") or {}).get("liquidity_sweep") or {})
            val = str(ls.get(key) or "").strip()
            if val:
                return val
    return ""


def _artifact_ls_flag(run: Path, key: str) -> bool:
    """Boolean LS strategy flag from run_config / summary resolved_params."""
    for name in ("run_config.json", "summary.json"):
        path = run / name
        if not path.exists():
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        rp = meta.get("resolved_params")
        if not isinstance(rp, dict):
            nested = meta.get("meta") if isinstance(meta.get("meta"), dict) else {}
            rp = nested.get("resolved_params") if isinstance(nested, dict) else {}
        if not isinstance(rp, dict):
            continue
        for block_key, block in rp.items():
            if block_key == "profile" or not isinstance(block, dict):
                continue
            ls = ((block.get("strategies") or {}).get("liquidity_sweep") or {})
            if key not in ls:
                continue
            val = ls.get(key)
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in ("1", "true", "yes")
    return False


def _artifact_family_mode(run: Path) -> str:
    return _artifact_ls_param(run, "family_mode")


def _ls10_hypothesis(
    *,
    reconcile: dict[str, Any],
    kind_halves: dict[str, Any],
    suppressed_halves: dict[str, int],
    select_reasons: dict[str, int] | None = None,
    lookback: int = 800,
    n_bias_shadow: int = 0,
) -> dict[str, Any]:
    """Exactly one next-cycle variable. After LS12 shadow GUARD, hold LS10 freeze."""
    early_n = int(kind_halves.get("early", {}).get("n", 0) or 0)
    late_n = int(kind_halves.get("late", {}).get("n", 0) or 0)
    early_sup = int(suppressed_halves.get("early") or 0)
    late_sup = int(suppressed_halves.get("late") or 0)
    picker_live = int((select_reasons or {}).get("prefer_internal_innermost") or 0) > 0
    adequate = early_n >= MIN_HALF_N and late_n >= MIN_HALF_N
    lookback_n = int(lookback or 800)
    n_shadow = int(n_bias_shadow or 0)
    if n_shadow > 0:
        variable = "hold_ls10_lookback_800"
        rationale = (
            "LS12 GUARD is in this artifact: bias-failed internals are journalled "
            "(ls_internal_bias_shadow), not executed. Do not lift require_bias_aligned, "
            "do not freeze lookback 2880, do not retune BE/trail. "
            f"bias_shadow_n={n_shadow}; primary={reconcile.get('primary_bucket')}."
        )
    elif picker_live and lookback_n >= 2880:
        variable = "continuation_without_at_poi"
        rationale = (
            "LS11 lookback 2880 is already in this artifact. Next GUARD is LS12 "
            "continuation without redundant at_poi — only if internals reached SWEPT. "
            f"Primary continuation bucket={reconcile.get('primary_bucket')}."
        )
        if int(reconcile.get("swept_internal_kind") or 0) == 0:
            rationale += (
                " Internals still never SWEPT — do not run LS12; keep picker and lookback."
            )
    elif picker_live:
        variable = "lookback_2880_parity"
        rationale = (
            "LS10 picker (prefer_internal_innermost) is already in this artifact. "
            "Next PURE variable is lookback 2880 vs frozen 800; keep picker, "
            "_location_ok, RR, stop, expiry, BE, and trail unchanged. "
            f"Primary continuation bucket={reconcile.get('primary_bucket')}."
        )
    else:
        variable = "sweep_selection_prefer_internal"
        adequate = adequate and (
            (early_sup >= MIN_HALF_N and late_sup >= MIN_HALF_N)
            or reconcile.get("swept_internal_kind") == 0
        )
        rationale = (
            "LS10 is the only predeclared variable: keep min-RR/stop/expiry/lookback 800; "
            "prefer a causal internal/innermost polar sweep over min-excess outer/H1. "
            f"Primary continuation bucket={reconcile.get('primary_bucket')}."
        )
    if not adequate:
        rationale += (
            f" Sample below MIN_HALF_N={MIN_HALF_N} in a window — do not freeze the next gate."
        )
    return {
        "variable": variable,
        "adequate_n": bool(adequate),
        "min_slice_n": MIN_SLICE_N,
        "min_half_n": MIN_HALF_N,
        "early": {
            "n_trades": early_n,
            "internal_suppressed_scans": early_sup,
            **kind_halves.get("early", {}),
        },
        "late": {
            "n_trades": late_n,
            "internal_suppressed_scans": late_sup,
            **kind_halves.get("late", {}),
        },
        "rationale": rationale,
        "lookback": lookback_n,
        "n_bias_shadow": n_shadow,
    }


def _ls14_hypothesis(
    *,
    confirmed_halves: dict[str, Any],
    rejected_halves: dict[str, Any],
    n_geometry: int,
    fail_reasons: dict[str, int],
    family_mode: str = "",
    target_policy: str = "",
    require_geometry_ready: bool = False,
) -> dict[str, Any]:
    """Exactly one next-cycle variable after LS14 shadow geometry.

    Recommend a family gate only if geometry-confirmed external_reversal is
    positive with adequate n in both time halves. Do not enforce geometry itself
    until LS17 is closed and require_geometry_ready is the isolated variable.
    If the family gate is already live, next PURE is LS16 target-policy A/B.
    If nearest_internal is frozen without the geometry wait, next is LS17-GEO.
    If the wait is already live, compare to bt-ls16-nearest-internal-fn.
    """
    early = confirmed_halves.get("early") or {}
    late = confirmed_halves.get("late") or {}
    early_n = int(early.get("n") or 0)
    late_n = int(late.get("n") or 0)
    adequate = early_n >= MIN_HALF_N and late_n >= MIN_HALF_N
    early_exp = early.get("exp")
    late_exp = late.get("exp")
    both_positive = (
        early_exp is not None
        and late_exp is not None
        and float(early_exp) > 0
        and float(late_exp) > 0
    )
    mode = str(family_mode or "").strip().lower()
    policy = str(target_policy or "").strip().lower()
    require_geo = bool(require_geometry_ready)
    if mode == "external_reversal" and policy == "nearest_internal" and require_geo:
        variable = "lifecycle_exit_study_ls18"
        rationale = (
            "LS17-GEO require_geometry_ready is frozen. Next is LS18 lifecycle/exit "
            "study on this sleeve: attribute SL/TP/TRAIL/TIMEOUT/WEEKEND and MFE "
            "levers. Do not retune BE 0.5R or trail arm 1.25R. Do not freeze "
            "lookback 2880."
        )
    elif mode == "external_reversal" and policy == "nearest_internal":
        variable = "geometry_wait_later_mss"
        rationale = (
            "LS16 nearest_internal and LS17 session/regime HOLD are frozen. Next GUARD "
            "is LS17-GEO: wait in DISPLACEMENT for a strictly later opposing M5 MSS. "
            "Do not freeze lookback 2880, do not retune BE/trail."
        )
    elif mode == "external_reversal":
        variable = "target_policy_nearest_vs_first_external"
        rationale = (
            "LS15 family gate (external_reversal) is already in this artifact. "
            "Next PURE variable is LS16 target-policy A/B (nearest_internal vs "
            "first_external_min_rr) inside the retained family. Do not enforce "
            "geometry_ready, do not freeze lookback 2880, do not retune BE/trail."
        )
    elif adequate and both_positive:
        variable = "family_gate_external_reversal"
        rationale = (
            "LS14 geometry-confirmed external_reversal is positive in both halves "
            "with adequate n. Next PURE variable is LS15 family gate on the "
            "operational kind-based family — still do not enforce geometry_ready. "
            "Do not freeze lookback 2880, do not retune BE/trail."
        )
    else:
        variable = "hold_ls10_do_not_enforce_geometry"
        rationale = (
            "LS14 is shadow-only. Do not enforce geometry_ready and do not family-gate "
            "until geometry-confirmed external_reversal is positive with adequate n "
            "in both halves. Diagnose geometry failures; keep lookback 800, LS10 picker, "
            "BE 0.5R, and trail arm 1.25R."
        )
        if not adequate:
            rationale += (
                f" Sample below MIN_HALF_N={MIN_HALF_N} in a confirmed window."
            )
    return {
        "variable": variable,
        "adequate_n": bool(adequate),
        "min_slice_n": MIN_SLICE_N,
        "min_half_n": MIN_HALF_N,
        "n_geometry": int(n_geometry or 0),
        "family_mode": mode or "shadow",
        "target_policy": policy or "",
        "require_geometry_ready": require_geo,
        "fail_reasons": dict(fail_reasons or {}),
        "confirmed": {
            "early": dict(early),
            "late": dict(late),
        },
        "rejected": {
            "early": dict(rejected_halves.get("early") or {}),
            "late": dict(rejected_halves.get("late") or {}),
        },
        "rationale": rationale,
    }


def _outcome_halves(
    pairs: dict[tuple[str, str], list[float]],
) -> dict[str, dict[str, Any]]:
    """Bucket → {early, late} side stats from (name, half) pnl lists."""
    names = sorted({name for name, _half in pairs})
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        out[name] = {
            "early": _side_stats(pairs.get((name, "early"), [])),
            "late": _side_stats(pairs.get((name, "late"), [])),
        }
    return out


def _ls17_hypothesis(
    *,
    session_halves: dict[str, Any],
    regime_halves: dict[str, Any],
) -> dict[str, Any]:
    """LS17 session/regime fill gate — only after both-half confirmation.

    Geometry enforcement is a separate cycle (ls_geo). Do not copy the TP
    ``trend_up__vol_high`` block onto LS without LS both-half n>=MIN_HALF_N.
    """
    both_neg: list[dict[str, Any]] = []
    both_pos: list[str] = []
    reverses: list[str] = []

    def _walk(dimension: str, buckets: dict[str, Any]) -> None:
        for name, halves in sorted((buckets or {}).items()):
            early = (halves or {}).get("early") or {}
            late = (halves or {}).get("late") or {}
            early_n = int(early.get("n") or 0)
            late_n = int(late.get("n") or 0)
            early_exp = early.get("exp")
            late_exp = late.get("exp")
            label = f"{dimension}:{name}"
            if early_n < MIN_HALF_N or late_n < MIN_HALF_N:
                continue
            if early_exp is None or late_exp is None:
                continue
            if float(early_exp) < 0 and float(late_exp) < 0:
                both_neg.append(
                    {
                        "dimension": dimension,
                        "bucket": str(name),
                        "early": dict(early),
                        "late": dict(late),
                    }
                )
            elif float(early_exp) > 0 and float(late_exp) > 0:
                both_pos.append(label)
            else:
                reverses.append(label)

    _walk("session", session_halves)
    _walk("regime", regime_halves)

    if len(both_neg) == 1:
        hit = both_neg[0]
        variable = f"block_{hit['dimension']}_{hit['bucket']}"
        rationale = (
            f"LS17: {hit['dimension']} {hit['bucket']} is negative in both halves "
            f"with n>={MIN_HALF_N}. Next GUARD is that single fill block. Do not "
            "copy TP trend_up__vol_high onto LS. Do not enforce geometry_ready "
            "(ls_geo is a later cycle)."
        )
    elif len(both_neg) > 1:
        variable = "hold_multiple_both_neg_buckets"
        rationale = (
            "LS17: more than one both-half-negative bucket. One variable per cycle "
            "— hold and pick the worst late-half exp next. Do not enforce geometry."
        )
    else:
        variable = "hold_no_session_or_regime_gate"
        rationale = (
            "LS17 HOLD: no session or regime is negative in both halves with "
            f"MIN_HALF_N={MIN_HALF_N}. Reversals (e.g. london) are not a freeze. "
            "Do not copy PROP_XAU_BLOCK_REGIMES onto LS. Geometry enforcement is "
            "the next fill-gate cycle (ls_geo), not this one and not plan LS18 exits."
        )
    return {
        "variable": variable,
        "decision": "block" if variable.startswith("block_") else "hold",
        "both_neg": both_neg,
        "both_pos": both_pos,
        "reverses": reverses,
        "min_half_n": MIN_HALF_N,
        "next_cycle": {
            "id": LS_GEO_CYCLE_ID,
            "not": ["ls17", "ls18_exits"],
            "pickup_when": list(LS_GEO_PICKUP),
        },
        "rationale": rationale,
    }


def _ls18_hypothesis(
    *,
    by_outcome: dict[str, Any],
    never_be: dict[str, Any],
    be_then_lose: dict[str, Any],
    trail_scratch: dict[str, Any],
    timeout: dict[str, Any],
    timeout_halves: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """LS18 lifecycle/exit study. BE 0.5R and trail arm 1.25R stay locked.

    Recommend a later max-hold A/B only if TIMEOUT is negative in both time
    halves with n>=MIN_HALF_N. Never-ran stop-outs are an entry/stop leak,
    not an exit-policy lever.
    """
    timeout_n = int((timeout or {}).get("n") or 0)
    early = (timeout_halves or {}).get("early") or {}
    late = (timeout_halves or {}).get("late") or {}
    early_n = int(early.get("n") or 0)
    late_n = int(late.get("n") or 0)
    early_exp = early.get("exp")
    late_exp = late.get("exp")
    timeout_drag = (
        early_n >= MIN_HALF_N
        and late_n >= MIN_HALF_N
        and early_exp is not None
        and late_exp is not None
        and float(early_exp) < 0
        and float(late_exp) < 0
    )
    be_n = int((be_then_lose or {}).get("n") or 0)
    trail_n = int((trail_scratch or {}).get("n") or 0)
    if timeout_drag:
        variable = "hold_locked_exits_timeout_note"
        rationale = (
            f"LS18: TIMEOUT is negative in both halves "
            f"(early n={early_n}, late n={late_n}). Do not retune BE/trail. "
            "A later one-variable could A/B MAX_HOLD_BARS_5M vs 96 — not this freeze. "
            "Never-ran <0.5R MFE is an entry leak, not an exit lever."
        )
    else:
        variable = "hold_locked_be_trail"
        rationale = (
            "LS18 HOLD: runners (TP/TRAIL) carry the sleeve. Never-reached 0.5R MFE "
            "is the loss pile and is stop-out, not BE/trail. TIMEOUT is scarce and "
            "not a both-half drag. Keep BE 0.5R, trail arm 1.25R, MAX_HOLD 96, "
            "expire_bars 8. Next is not another LS entry filter — challenge sleeve "
            "stays fundednext_tp_mr until OPS1 soak."
        )
    return {
        "variable": variable,
        "decision": "hold",
        "min_half_n": MIN_HALF_N,
        "locked": {
            "breakeven_mfe_r": BE_R,
            "trail_activate_mfe_r": TRAIL_ARM_R,
            "max_hold_bars_5m": MAX_HOLD_BARS_5M,
        },
        "by_outcome": dict(by_outcome or {}),
        "never_be": dict(never_be or {}),
        "be_then_lose": dict(be_then_lose or {}),
        "trail_scratch": dict(trail_scratch or {}),
        "timeout": dict(timeout or {}),
        "timeout_halves": {
            "early": dict(early),
            "late": dict(late),
        },
        "timeout_n": timeout_n,
        "be_then_lose_n": be_n,
        "trail_scratch_n": trail_n,
        "next_cycle": {
            "id": "ops1_soak",
            "not": [
                "copy_ls_into_challenge",
                "retune_be",
                "retune_trail",
                "ls_entry_filter",
            ],
        },
        "rationale": rationale,
    }


def analyze(run_id: str) -> dict[str, Any]:
    run = BT / run_id
    occ_path = run / "ls_occurrences.jsonl"
    events = _load_jsonl(occ_path)
    setups = [e for e in events if e.get("event") == "ls_setup"]
    shadows = [e for e in events if e.get("event") == "ls_aggressive_shadow"]
    bias_shadows = [e for e in events if e.get("event") == "ls_internal_bias_shadow"]
    evals = [e for e in events if e.get("event") == "ls_eval"]
    scans = [e for e in events if e.get("event") == "ls_sweep_scan"]
    geometries = [e for e in events if e.get("event") == "ls_geometry"]

    funnel: dict[str, int] = Counter()
    expire_from: dict[str, int] = Counter()
    retrace_ids: set[str] = set()
    for e in setups:
        phase = str(e.get("phase") or "")
        funnel[phase] += 1
        if phase == "IDLE":
            reason = str(e.get("last_reason") or "")
            prev = str(e.get("prev_phase") or "")
            expire_from[f"{prev}->{reason}"] += 1
        if phase == "RETRACE":
            sid = str(e.get("setup_id") or e.get("as_of") or "")
            retrace_ids.add(sid)

    eval_reasons: Counter[str] = Counter()
    eval_by_setup: dict[str, str] = {}
    for e in evals:
        sid = str(e.get("setup_id") or "")
        reason = str(e.get("reason") or "")
        if sid:
            eval_by_setup[sid] = reason  # last write wins (emitted after retries)
        eval_reasons[reason] += 1
    terminal_by_id: Counter[str] = Counter(eval_by_setup.values())
    retrace_missing_eval = sorted(sid for sid in retrace_ids if sid and sid not in eval_by_setup)
    families: Counter[str] = Counter(
        str(e.get("family") or "") for e in setups if e.get("phase") == "RETRACE"
    )

    disp_rr = [float(e["range_ratio"]) for e in setups if e.get("phase") == "DISPLACEMENT"]
    disp_body = [float(e["body_ratio"]) for e in setups if e.get("phase") == "DISPLACEMENT"]
    fvg_atr = [float(e["fvg_size_atr"]) for e in setups if e.get("phase") == "MSS"]
    sessions_swept = [str(e.get("session") or "") for e in setups if e.get("phase") == "SWEPT"]
    kinds_swept = [str(e.get("sweep_kind") or "") for e in setups if e.get("phase") == "SWEPT"]
    touch_retrace = [
        int(e.get("bars_in_zone") or 0)
        for e in setups
        if e.get("phase") == "RETRACE"
    ]

    pq, csv = run / "trades.parquet", run / "trades.csv"
    trades: pd.DataFrame
    if pq.exists():
        trades = pd.read_parquet(pq)
    elif csv.exists():
        trades = pd.read_csv(csv)
    else:
        trades = pd.DataFrame()

    trade_block: dict[str, Any] = {"n_rows": 0}
    outcome_by_touch: dict[str, Any] = {}
    outcome_by_session: dict[str, Any] = {}
    outcome_by_family: dict[str, Any] = {}
    outcome_by_kind: dict[str, Any] = {}
    outcome_by_side: dict[str, Any] = {}
    outcome_by_regime: dict[str, Any] = {}
    outcome_by_month: dict[str, Any] = {}
    outcome_by_half: dict[str, Any] = {}
    outcome_by_rr: dict[str, Any] = {}
    outcome_by_stop: dict[str, Any] = {}
    outcome_by_mfe: dict[str, Any] = {}
    outcome_by_geometry: dict[str, Any] = {}
    outcome_by_geometry_half: dict[str, Any] = {
        "confirmed": {"early": {"n": 0}, "late": {"n": 0}},
        "rejected": {"early": {"n": 0}, "late": {"n": 0}},
    }
    outcome_by_session_half: dict[str, Any] = {}
    outcome_by_regime_half: dict[str, Any] = {}
    outcome_by_exit: dict[str, Any] = {}
    outcome_by_bars_held: dict[str, Any] = {}
    never_be: dict[str, Any] = _side_stats([])
    be_then_lose: dict[str, Any] = _side_stats([])
    trail_scratch: dict[str, Any] = _side_stats([])
    timeout_stats: dict[str, Any] = _side_stats([])
    timeout_halves: dict[str, Any] = {
        "early": _side_stats([]),
        "late": _side_stats([]),
    }
    veto_by_family: dict[str, Any] = {}
    attribution_mode: Counter[str] = Counter()
    kind_halves: dict[str, Any] = {"early": {"n": 0}, "late": {"n": 0}}
    suppressed_halves: dict[str, int] = {"early": 0, "late": 0}

    exec_rows: list[tuple[pd.Series, dict[str, Any], float]] = []
    if not trades.empty:
        ls = trades[trades["strategy"] == "liquidity_sweep"].copy() if "strategy" in trades.columns else trades
        executed = ls[(ls["decision"] == "EXECUTED") & ls["pnl_r"].notna()] if "decision" in ls.columns else ls
        vetoed = ls[ls["decision"] == "VETOED"] if "decision" in ls.columns else ls.iloc[0:0]
        r = pd.to_numeric(executed["pnl_r"], errors="coerce") if not executed.empty else pd.Series(dtype=float)
        trade_block = {
            "n_ls_rows": int(len(ls)),
            "n_executed": int(len(executed)),
            "n_vetoed": int(len(vetoed)),
            "veto_reasons": dict(Counter(
                _veto_bucket(x)
                for x in (vetoed["veto_reasons"].tolist() if "veto_reasons" in vetoed.columns else [])
            )),
            "exp_r": None if executed.empty else round(float(r.mean()), 4),
            "pf": None,
            "wr": None if executed.empty else round(float((r > 0).mean()), 4),
            "total_r": None if executed.empty else round(float(r.sum()), 3),
        }
        if not executed.empty:
            gains = float(r[r > 0].sum())
            losses = float((-r[r <= 0]).sum())
            trade_block["pf"] = round(gains / losses, 3) if losses > 0 else (999.0 if gains > 0 else 0.0)

        if not executed.empty:
            for _, row in executed.iterrows():
                attr = _trade_attr(row)
                pnl = float(row["pnl_r"])
                exec_rows.append((row, attr, pnl))
                attribution_mode[str(attr["attribution"])] += 1
        if exec_rows:
            mid = _half_mid([row.get("ts") for row, _, _ in exec_rows])
        else:
            mid = _half_mid([e.get("as_of") or e.get("bar_as_of") for e in setups])

        touch_pnl: dict[str, list[float]] = defaultdict(list)
        sess_pnl: dict[str, list[float]] = defaultdict(list)
        fam_pnl: dict[str, list[float]] = defaultdict(list)
        kind_pnl: dict[str, list[float]] = defaultdict(list)
        side_pnl: dict[str, list[float]] = defaultdict(list)
        regime_pnl: dict[str, list[float]] = defaultdict(list)
        month_pnl: dict[str, list[float]] = defaultdict(list)
        half_pnl: dict[str, list[float]] = defaultdict(list)
        rr_pnl: dict[str, list[float]] = defaultdict(list)
        stop_pnl: dict[str, list[float]] = defaultdict(list)
        mfe_pnl: dict[str, list[float]] = defaultdict(list)
        geo_pnl: dict[str, list[float]] = defaultdict(list)
        geo_half_pnl: dict[tuple[str, str], list[float]] = defaultdict(list)
        sess_half_pnl: dict[tuple[str, str], list[float]] = defaultdict(list)
        regime_half_pnl: dict[tuple[str, str], list[float]] = defaultdict(list)
        exit_pnl: dict[str, list[float]] = defaultdict(list)
        held_pnl: dict[str, list[float]] = defaultdict(list)
        never_be_pnl: list[float] = []
        be_lose_pnl: list[float] = []
        trail_scratch_pnl: list[float] = []
        timeout_pnl: list[float] = []
        timeout_half_pnl: dict[str, list[float]] = defaultdict(list)
        for row, attr, pnl in exec_rows:
            touch_pnl[str(attr.get("bars_in_zone") if attr.get("bars_in_zone") is not None else "unknown")].append(pnl)
            sess_pnl[str(attr["session"])].append(pnl)
            fam_pnl[str(attr["family"])].append(pnl)
            kind_pnl[str(attr["sweep_kind"])].append(pnl)
            side_pnl[str(attr["side"])].append(pnl)
            regime_pnl[str(attr["regime"])].append(pnl)
            month_pnl[str(attr["month"])].append(pnl)
            half = _half_of(row.get("ts"), mid)
            half_pnl[half].append(pnl)
            if attr.get("rr") is not None:
                rr_pnl[_bin_label(float(attr["rr"]), RR_BINS)].append(pnl)
            if attr.get("stop_bps") is not None:
                stop_pnl[_bin_label(float(attr["stop_bps"]), STOP_BPS_BINS)].append(pnl)
            mfe_pnl[_mfe_bucket(attr.get("mfe_r"))].append(pnl)
            sess_half_pnl[(str(attr["session"]), half)].append(pnl)
            regime_half_pnl[(str(attr["regime"]), half)].append(pnl)
            if attr.get("family") == "external_reversal" and attr.get("geometry_ready") is not None:
                bucket = "confirmed" if attr["geometry_ready"] else "rejected"
                geo_pnl[bucket].append(pnl)
                geo_half_pnl[(bucket, half)].append(pnl)
            exit_name = str(attr.get("outcome") or "unknown")
            exit_pnl[exit_name].append(pnl)
            if attr.get("bars_held") is not None:
                held_pnl[_bin_label(float(attr["bars_held"]), BARS_HELD_BINS)].append(pnl)
            mfe = attr.get("mfe_r")
            if mfe is not None:
                if float(mfe) < BE_R:
                    never_be_pnl.append(pnl)
                if float(mfe) >= BE_R and pnl < 0:
                    be_lose_pnl.append(pnl)
                if float(mfe) >= TRAIL_ARM_R and pnl < BE_R:
                    trail_scratch_pnl.append(pnl)
            if exit_name == "TIMEOUT":
                timeout_pnl.append(pnl)
                timeout_half_pnl[half].append(pnl)

        outcome_by_touch = {k: {"n": len(v), "exp": _mean(v)} for k, v in sorted(touch_pnl.items())}
        outcome_by_session = {k: _side_stats(v) for k, v in sorted(sess_pnl.items())}
        outcome_by_family = {k: _side_stats(v) for k, v in sorted(fam_pnl.items())}
        outcome_by_kind = {k: _side_stats(v) for k, v in sorted(kind_pnl.items())}
        outcome_by_side = {k: _side_stats(v) for k, v in sorted(side_pnl.items())}
        outcome_by_regime = {k: _side_stats(v) for k, v in sorted(regime_pnl.items())}
        outcome_by_month = {k: _side_stats(v) for k, v in sorted(month_pnl.items())}
        outcome_by_half = {k: _side_stats(v) for k, v in sorted(half_pnl.items())}
        outcome_by_rr = {k: _side_stats(v) for k, v in sorted(rr_pnl.items())}
        outcome_by_stop = {k: _side_stats(v) for k, v in sorted(stop_pnl.items())}
        outcome_by_mfe = {k: _side_stats(v) for k, v in sorted(mfe_pnl.items())}
        kind_halves = {k: _side_stats(v) for k, v in sorted(half_pnl.items())}
        outcome_by_geometry = {k: _side_stats(v) for k, v in sorted(geo_pnl.items())}
        confirmed_halves = {
            "early": _side_stats(geo_half_pnl.get(("confirmed", "early"), [])),
            "late": _side_stats(geo_half_pnl.get(("confirmed", "late"), [])),
        }
        rejected_halves = {
            "early": _side_stats(geo_half_pnl.get(("rejected", "early"), [])),
            "late": _side_stats(geo_half_pnl.get(("rejected", "late"), [])),
        }
        outcome_by_geometry_half = {
            "confirmed": confirmed_halves,
            "rejected": rejected_halves,
        }
        outcome_by_session_half = _outcome_halves(sess_half_pnl)
        outcome_by_regime_half = _outcome_halves(regime_half_pnl)
        outcome_by_exit = {k: _side_stats(v) for k, v in sorted(exit_pnl.items())}
        outcome_by_bars_held = {k: _side_stats(v) for k, v in sorted(held_pnl.items())}
        never_be = _side_stats(never_be_pnl)
        be_then_lose = _side_stats(be_lose_pnl)
        trail_scratch = _side_stats(trail_scratch_pnl)
        timeout_stats = _side_stats(timeout_pnl)
        timeout_halves = {
            "early": _side_stats(timeout_half_pnl.get("early", [])),
            "late": _side_stats(timeout_half_pnl.get("late", [])),
        }

        if not vetoed.empty:
            veto_pairs: list[tuple[str, float]] = []
            for _, row in vetoed.iterrows():
                attr = _trade_attr(row)
                veto_pairs.append((attr["family"], 0.0))
            veto_by_family = dict(Counter(k for k, _ in veto_pairs))

    mid: pd.Timestamp | None
    if exec_rows:
        mid = _half_mid([row.get("ts") for row, _, _ in exec_rows])
    else:
        mid = _half_mid(
            [e.get("as_of") or e.get("bar_as_of") for e in setups]
            + [e.get("bar_as_of") or e.get("as_of") for e in scans]
        )
    for ev in scans:
        half = _half_of(ev.get("bar_as_of") or ev.get("as_of"), mid)
        if int(ev.get("internal_suppressed_n") or 0) > 0 or ev.get("internal_suppressed"):
            suppressed_halves[half] = int(suppressed_halves.get(half) or 0) + 1

    yaml_hints: list[str] = []
    if disp_rr:
        ge15 = sum(1 for x in disp_rr if x >= 1.5) / len(disp_rr)
        yaml_hints.append(
            f"displacement range_ratio median={_mean(sorted(disp_rr)[len(disp_rr)//2:][:1] or disp_rr)}; "
            f"share>=1.5={ge15:.1%} — do not freeze 1.5 ATR unless this share and trade exp agree"
        )
    if not trade_block.get("n_executed"):
        yaml_hints.append("no executed LS trades — do not retune YAML this cycle")
    elif int(trade_block.get("n_executed") or 0) < 20:
        yaml_hints.append("n_executed < 20 — keep min_range_ratio/min_body_ratio at 0.0")

    reconcile = _continuation_reconcile(scans, setups)
    select_reason_counts = dict(Counter(str(e.get("select_reason") or "") for e in scans))
    artifact_lookback = _artifact_lookback(run)
    ls10 = _ls10_hypothesis(
        reconcile=reconcile,
        kind_halves=kind_halves,
        suppressed_halves=suppressed_halves,
        select_reasons=select_reason_counts,
        lookback=artifact_lookback,
        n_bias_shadow=len(bias_shadows),
    )
    yaml_hints.append(
        f"next variable={ls10['variable']} adequate_n={ls10['adequate_n']} "
        f"(do not enable Edge Store; do not retune BE/trail)"
    )
    geo_fail = Counter(
        str(e.get("geometry_fail_reason") or e.get("fail_reason") or "unknown")
        for e in geometries
        if not e.get("geometry_ready")
    )
    n_geo_known = sum(
        1
        for _, attr, _ in exec_rows
        if attr.get("family") == "external_reversal" and attr.get("geometry_ready") is not None
    )
    ls14 = None
    if geometries or n_geo_known:
        ls14 = _ls14_hypothesis(
            confirmed_halves=outcome_by_geometry_half.get("confirmed") or {},
            rejected_halves=outcome_by_geometry_half.get("rejected") or {},
            n_geometry=len(geometries),
            fail_reasons=dict(geo_fail),
            family_mode=_artifact_family_mode(run),
            target_policy=_artifact_ls_param(run, "target_policy"),
            require_geometry_ready=_artifact_ls_flag(run, "require_geometry_ready"),
        )
        yaml_hints.append(
            f"ls14 next={ls14['variable']} adequate_n={ls14['adequate_n']} "
            f"require_geometry={ls14.get('require_geometry_ready')}"
        )
    ls17 = _ls17_hypothesis(
        session_halves=outcome_by_session_half,
        regime_halves=outcome_by_regime_half,
    )
    yaml_hints.append(
        f"ls17 {ls17['decision']} next={ls17['variable']} "
        f"(geometry is {LS_GEO_CYCLE_ID}, not this cycle)"
    )
    ls18 = _ls18_hypothesis(
        by_outcome=outcome_by_exit,
        never_be=never_be,
        be_then_lose=be_then_lose,
        trail_scratch=trail_scratch,
        timeout=timeout_stats,
        timeout_halves=timeout_halves,
    )
    yaml_hints.append(
        f"ls18 {ls18['decision']} next={ls18['variable']} "
        f"(BE {BE_R}R / trail {TRAIL_ARM_R}R stay locked)"
    )

    suppression = {
        "n_scans": len(scans),
        "internal_suppressed_scans": int(sum(1 for e in scans if e.get("internal_suppressed"))),
        "internal_suppressed_n_sum": int(sum(int(e.get("internal_suppressed_n") or 0) for e in scans)),
        "by_half": dict(suppressed_halves),
        "select_reason": select_reason_counts,
    }

    return {
        "run_id": run_id,
        "occurrence_file": str(occ_path) if occ_path.exists() else None,
        "n_events": len(events),
        "n_setup_transitions": len(setups),
        "n_aggressive_shadow": len(shadows),
        "n_internal_bias_shadow": len(bias_shadows),
        "n_ls_evals": len(evals),
        "n_sweep_scans": len(scans),
        "n_ls_geometry": len(geometries),
        "n_unique_retraces": len(retrace_ids),
        "n_retrace_missing_eval": len(retrace_missing_eval),
        "eval_reasons": dict(eval_reasons),
        "terminal_reason_by_setup": dict(terminal_by_id),
        "family_at_retrace": dict(families),
        "funnel": dict(funnel),
        "expire_from": dict(expire_from),
        "histograms": {
            "displacement_range_ratio": _hist(disp_rr, RANGE_BINS),
            "displacement_body_ratio": _hist(disp_body, BODY_BINS),
            "fvg_size_atr_at_mss": _hist(fvg_atr, FVG_BINS),
            "session_at_sweep": dict(Counter(sessions_swept)),
            "sweep_kind": dict(Counter(kinds_swept)),
            "touch_n_at_retrace": dict(Counter(touch_retrace)),
        },
        "means": {
            "range_ratio_at_disp": _mean(disp_rr),
            "body_ratio_at_disp": _mean(disp_body),
            "fvg_size_atr_at_mss": _mean(fvg_atr),
        },
        "trades": trade_block,
        "attribution_mode": dict(attribution_mode),
        "outcome_by_touch": outcome_by_touch,
        "outcome_by_session": outcome_by_session,
        "outcome_by_family": outcome_by_family,
        "outcome_by_kind": outcome_by_kind,
        "outcome_by_side": outcome_by_side,
        "outcome_by_regime": outcome_by_regime,
        "outcome_by_month": outcome_by_month,
        "outcome_by_half": outcome_by_half,
        "outcome_by_rr": outcome_by_rr,
        "outcome_by_stop_bps": outcome_by_stop,
        "outcome_by_mfe_reach": outcome_by_mfe,
        "outcome_by_geometry": outcome_by_geometry,
        "outcome_by_geometry_half": outcome_by_geometry_half,
        "outcome_by_session_half": outcome_by_session_half,
        "outcome_by_regime_half": outcome_by_regime_half,
        "outcome_by_exit": outcome_by_exit,
        "outcome_by_bars_held": outcome_by_bars_held,
        "never_be": never_be,
        "be_then_lose": be_then_lose,
        "trail_scratch": trail_scratch,
        "timeout": timeout_stats,
        "timeout_halves": timeout_halves,
        "geometry_fail_reasons": dict(geo_fail),
        "veto_family_counts": veto_by_family,
        "simultaneous_sweep": suppression,
        "zero_continuation": reconcile,
        "ls10_hypothesis": ls10,
        "ls14_hypothesis": ls14,
        "ls17_hypothesis": ls17,
        "ls18_hypothesis": ls18,
        "yaml_hints": yaml_hints,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id", help="Sandbox folder under live/backtest/")
    args = p.parse_args(argv)
    try:
        out = analyze(args.run_id)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
