#!/usr/bin/env python3
"""Cycle 6 Phase A — LS exit autopsy on an existing FN ledger.

Reads trades from a sandbox. Does not change YAML, BE, or trail.
Default authority run: bt-6m-prop-xau-ls-c5-fn.

Usage:
    py -3 scripts/analyze_ls_cycle6.py bt-6m-prop-xau-ls-c5-fn
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"

BE_R = 0.5
TRAIL_ARM_R = 1.25
MIN_RR = 1.6


def _naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)


def _pf(r: pd.Series) -> float | None:
    if r.empty:
        return None
    gains = float(r[r > 0].sum())
    losses = float((-r[r <= 0]).sum())
    if losses > 0:
        return round(gains / losses, 3)
    return 999.0 if gains > 0 else 0.0


def _stats(r: pd.Series, usd: pd.Series | None = None) -> dict[str, Any]:
    r = pd.to_numeric(r, errors="coerce")
    if usd is not None:
        frame = pd.DataFrame({"r": r, "u": pd.to_numeric(usd, errors="coerce")}).dropna(subset=["r"])
        r = frame["r"]
        u = frame["u"]
    else:
        r = r.dropna()
        u = None
    out: dict[str, Any] = {
        "n": int(len(r)),
        "wr": None if r.empty else round(float((r > 0).mean()), 4),
        "exp_r": None if r.empty else round(float(r.mean()), 4),
        "tot_r": None if r.empty else round(float(r.sum()), 3),
        "pf": _pf(r),
    }
    if u is not None:
        out["tot_usd"] = None if u.empty else round(float(u.sum()), 2)
    return out


def _bucket_stats(ex: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
    sub = ex.loc[mask]
    return _stats(sub["pnl_r"], sub["pnl_usd"] if "pnl_usd" in sub.columns else None)


def analyze(run_id: str) -> dict[str, Any]:
    run = BT / run_id
    pq, csv = run / "trades.parquet", run / "trades.csv"
    if pq.exists():
        df = pd.read_parquet(pq)
    elif csv.exists():
        df = pd.read_csv(csv)
    else:
        raise FileNotFoundError(f"no trades in {run}")

    ls = df[df["strategy"] == "liquidity_sweep"].copy() if "strategy" in df.columns else df
    ex = ls[(ls["decision"] == "EXECUTED") & ls["pnl_r"].notna()].copy()
    if ex.empty:
        return {"run_id": run_id, "error": "no executed LS trades"}

    ex["pnl_r"] = pd.to_numeric(ex["pnl_r"], errors="coerce")
    if "pnl_usd" in ex.columns:
        ex["pnl_usd"] = pd.to_numeric(ex["pnl_usd"], errors="coerce")
    else:
        ex["pnl_usd"] = math.nan
    ex["mfe_r"] = pd.to_numeric(ex["mfe_r"], errors="coerce") if "mfe_r" in ex.columns else 0.0
    ex["mae_r"] = pd.to_numeric(ex["mae_r"], errors="coerce") if "mae_r" in ex.columns else math.nan
    ex["bars_held"] = pd.to_numeric(ex["bars_held"], errors="coerce") if "bars_held" in ex.columns else math.nan
    ex["giveback_r"] = ex["mfe_r"] - ex["pnl_r"]
    ex["exit_ts"] = _naive(ex["exit_ts"] if "exit_ts" in ex.columns else ex["ts"])
    ex["month"] = ex["exit_ts"].dt.to_period("M").astype(str)
    outcome = ex["outcome"].fillna("?").astype(str) if "outcome" in ex.columns else pd.Series(["?"] * len(ex), index=ex.index)

    be_reached = ex["mfe_r"] >= BE_R
    trail_armed = ex["mfe_r"] >= TRAIL_ARM_R
    tp_territory = ex["mfe_r"] >= MIN_RR
    never_ran = ex["mfe_r"] < BE_R
    be_then_lose = be_reached & (ex["pnl_r"] < 0)
    trail_then_scratch = trail_armed & (ex["pnl_r"] < BE_R)
    trail_gave_vs_arm = trail_armed & (ex["pnl_r"] < TRAIL_ARM_R)
    mfe_hit_tp_not_tp = tp_territory & (outcome != "TP")

    monthly: list[dict[str, Any]] = []
    for month, sub in ex.groupby("month", sort=True):
        row = _stats(sub["pnl_r"], sub["pnl_usd"])
        row["month"] = month
        monthly.append(row)

    outcome_counts = dict(Counter(outcome.tolist()))
    by_outcome: dict[str, Any] = {}
    for name, sub in ex.groupby(outcome, sort=True):
        by_outcome[str(name)] = _stats(sub["pnl_r"], sub["pnl_usd"])

    bars = ex["bars_held"].dropna()
    bars_held = {
        "n": int(len(bars)),
        "median": None if bars.empty else round(float(bars.median()), 1),
        "p90": None if bars.empty else round(float(bars.quantile(0.9)), 1),
        "mean": None if bars.empty else round(float(bars.mean()), 1),
    }

    hints: list[str] = []
    be_lose = _bucket_stats(ex, be_then_lose)
    trail_scratch = _bucket_stats(ex, trail_then_scratch)
    if (be_lose.get("n") or 0) >= 10 and (be_lose.get("tot_r") or 0) <= -2.0:
        hints.append(
            "BE-then-lose is large — Phase B candidate is BE=0 vs C5 (one variable). "
            "Do not change trail in the same run."
        )
    if (trail_scratch.get("n") or 0) >= 10 and (trail_scratch.get("tot_r") or 0) < 0:
        hints.append(
            "Trail-armed then <0.5R is large and net-negative — Phase B candidate is trail off vs C5."
        )
    if not hints:
        hints.append(
            "BE/trail buckets are not a clear lever — skip Phase B; P6 demo soak on C5 YAML. "
            "Do not chase rolling 35% hit-rate on this 6m tape."
        )
    hints.append("Do not retune min_stop_bps, MAX_COST_PER_R, or 1.5 ATR. Do not buy a challenge.")

    return {
        "run_id": run_id,
        "thresholds": {"be_r": BE_R, "trail_arm_r": TRAIL_ARM_R, "min_rr": MIN_RR},
        "executed": _stats(ex["pnl_r"], ex["pnl_usd"]),
        "outcome_counts": outcome_counts,
        "by_outcome": by_outcome,
        "monthly": monthly,
        "mfe_buckets": {
            "never_ran_mfe_lt_0.5": _bucket_stats(ex, never_ran),
            "be_reached_mfe_ge_0.5": _bucket_stats(ex, be_reached),
            "trail_armed_mfe_ge_1.25": _bucket_stats(ex, trail_armed),
            "tp_territory_mfe_ge_1.6": _bucket_stats(ex, tp_territory),
        },
        "exit_levers": {
            "be_then_lose": be_lose,
            "trail_armed_then_lt_0.5R": trail_scratch,
            "trail_armed_then_lt_1.25R": _bucket_stats(ex, trail_gave_vs_arm),
            "mfe_ge_1.6_but_not_TP": _bucket_stats(ex, mfe_hit_tp_not_tp),
        },
        "giveback": {
            "mean_mfe_minus_pnl_r": round(float(ex["giveback_r"].mean()), 4),
            "median_mfe_minus_pnl_r": round(float(ex["giveback_r"].median()), 4),
        },
        "bars_held_5m": bars_held,
        "hints": hints,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "run_id",
        nargs="?",
        default="bt-6m-prop-xau-ls-c5-fn",
        help="Sandbox folder under live/backtest/ (default: C5 FN authority)",
    )
    args = p.parse_args(argv)
    try:
        out = analyze(args.run_id)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
