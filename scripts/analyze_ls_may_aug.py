#!/usr/bin/env python3
"""C5 May–Aug vs Feb–Apr slice — LS executed features only.

Usage:
    py -3 scripts/analyze_ls_may_aug.py bt-6m-prop-xau-ls-c5-fn
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"

KIND = {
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
    13.0: "eqh",
    14.0: "eql",
    0.0: "unknown",
}


def _naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)


def _pf(r: pd.Series) -> float | None:
    r = pd.to_numeric(r, errors="coerce").dropna()
    if r.empty:
        return None
    g = float(r[r > 0].sum())
    l = float((-r[r <= 0]).sum())
    if l > 0:
        return round(g / l, 3)
    return 999.0 if g > 0 else 0.0


def _stats(sub: pd.DataFrame) -> dict[str, Any]:
    r = pd.to_numeric(sub["pnl_r"], errors="coerce").dropna()
    u = pd.to_numeric(sub["pnl_usd"], errors="coerce") if "pnl_usd" in sub.columns else None
    return {
        "n": int(len(r)),
        "wr": None if r.empty else round(float((r > 0).mean()), 4),
        "exp": None if r.empty else round(float(r.mean()), 4),
        "tot_r": None if r.empty else round(float(r.sum()), 3),
        "pf": _pf(r),
        "tot_usd": None if u is None or u.empty else round(float(u.sum()), 2),
    }


def _parse_feat(raw: Any) -> dict[str, Any]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return {}
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            val = ast.literal_eval(text)
            return val if isinstance(val, dict) else {}
        except (ValueError, SyntaxError):
            return {}


def _group(ex: pd.DataFrame, col: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, sub in ex.groupby(col, dropna=False, sort=True):
        out[str(key)] = _stats(sub)
    return out


def slice_block(ex: pd.DataFrame) -> dict[str, Any]:
    r = pd.to_numeric(ex["pnl_r"], errors="coerce")
    never = ex["mfe_r"] < 0.5
    return {
        "overall": _stats(ex),
        "never_ran": _stats(ex.loc[never]),
        "by_outcome": _group(ex, "outcome") if "outcome" in ex.columns else {},
        "by_side": _group(ex, "side") if "side" in ex.columns else {},
        "by_regime": _group(ex, "regime") if "regime" in ex.columns else {},
        "by_kind": _group(ex, "sweep_kind"),
        "by_session": _group(ex, "session"),
        "by_min_stop": _group(ex, "min_stop_applied"),
        "by_bias": _group(ex, "bias_aligned"),
        "by_touch": _group(ex, "touch"),
        "range_ratio": {
            "[0,1)": _stats(ex.loc[ex["range_ratio"] < 1]),
            "[1,1.5)": _stats(ex.loc[(ex["range_ratio"] >= 1) & (ex["range_ratio"] < 1.5)]),
            "[1.5,2)": _stats(ex.loc[(ex["range_ratio"] >= 1.5) & (ex["range_ratio"] < 2)]),
            ">=2": _stats(ex.loc[ex["range_ratio"] >= 2]),
        },
        "means": {
            "range_ratio": round(float(ex["range_ratio"].mean()), 3) if len(ex) else None,
            "body_ratio": round(float(ex["body_ratio"].mean()), 3) if len(ex) else None,
            "disp_atr": round(float(ex["disp_atr"].mean()), 3) if len(ex) else None,
            "stop_bps": round(float(ex["stop_bps"].mean()), 2) if len(ex) else None,
            "rr": round(float(ex["rr"].mean()), 3) if "rr" in ex.columns and len(ex) else None,
        },
        "hour_athens_lossy": [
            {**_stats(sub), "hour": int(h)}
            for h, sub in ex.groupby("hour_athens")
            if float(pd.to_numeric(sub["pnl_r"], errors="coerce").sum()) < 0
        ],
    }


def analyze(run_id: str) -> dict[str, Any]:
    run = BT / run_id
    pq, csv = run / "trades.parquet", run / "trades.csv"
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)
    ls = df[df["strategy"] == "liquidity_sweep"].copy()
    ex = ls[(ls["decision"] == "EXECUTED") & ls["pnl_r"].notna()].copy()
    ex["pnl_r"] = pd.to_numeric(ex["pnl_r"], errors="coerce")
    ex["pnl_usd"] = pd.to_numeric(ex["pnl_usd"], errors="coerce")
    ex["mfe_r"] = pd.to_numeric(ex["mfe_r"], errors="coerce")
    ex["exit_ts"] = _naive(ex["exit_ts"])
    ex["ts"] = _naive(ex["ts"] if "ts" in ex.columns else ex["exit_ts"])
    ex["month"] = ex["exit_ts"].dt.to_period("M").astype(str)
    feats = ex["features"].map(_parse_feat) if "features" in ex.columns else pd.Series([{}] * len(ex), index=ex.index)
    ex["range_ratio"] = feats.map(lambda d: float(d.get("range_ratio") or 0))
    ex["body_ratio"] = feats.map(lambda d: float(d.get("body_ratio") or 0))
    ex["disp_atr"] = feats.map(lambda d: float(d.get("disp_atr") or 0))
    ex["stop_bps"] = feats.map(lambda d: float(d.get("stop_bps") or 0))
    ex["min_stop_applied"] = feats.map(lambda d: int(float(d.get("min_stop_applied") or 0)))
    ex["bias_aligned"] = feats.map(lambda d: int(float(d.get("bias_aligned") or 0)))
    ex["bars_in_zone"] = feats.map(lambda d: int(float(d.get("bars_in_zone") or 0)))
    ex["touch"] = ex["bars_in_zone"].map(lambda x: "first" if x <= 1 else "later")
    ex["sweep_kind"] = feats.map(lambda d: KIND.get(float(d.get("sweep_kind_code") or 0), "unknown"))
    sess_code = feats.map(lambda d: float(d.get("session") or 0) if not isinstance(d.get("session"), str) else d.get("session"))
    # session may be string in occurrences; in freeze it may be missing — hour instead
    def _sess(d: dict) -> str:
        s = d.get("session")
        if isinstance(s, str) and s:
            return s
        code = float(s or 0)
        return {1.0: "asia", 2.0: "london", 3.0: "ny"}.get(code, "unknown")

    ex["session"] = feats.map(_sess)
    # Athens hour from entry ts
    try:
        from zoneinfo import ZoneInfo

        ath = ZoneInfo("Europe/Athens")
        ex["hour_athens"] = ex["ts"].dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT") if ex["ts"].dt.tz is None else ex["ts"]
        ex["hour_athens"] = pd.to_datetime(ex["ts"], utc=True).dt.tz_convert(ath).dt.hour
    except Exception:
        ex["hour_athens"] = pd.to_datetime(ex["ts"], utc=True).dt.hour

    if "rr" in ex.columns:
        ex["rr"] = pd.to_numeric(ex["rr"], errors="coerce")

    good = ex[ex["month"].isin(["2026-02", "2026-03", "2026-04"])]
    late = ex[ex["month"].isin(["2026-05", "2026-06", "2026-07", "2026-08"])]
    may = ex[ex["month"] == "2026-05"]
    jul = ex[ex["month"] == "2026-07"]

    monthly = []
    for m, sub in ex.groupby("month", sort=True):
        monthly.append({**_stats(sub), "month": m})

    return {
        "run_id": run_id,
        "monthly": monthly,
        "feb_apr": slice_block(good),
        "may_aug": slice_block(late),
        "may_only": slice_block(may),
        "jul_only": slice_block(jul),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id", nargs="?", default="bt-6m-prop-xau-ls-c5-fn")
    args = p.parse_args(argv)
    try:
        print(json.dumps(analyze(args.run_id), indent=2))
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
