#!/usr/bin/env python3
"""Phase 2/3 sleeve gate analyzer (full-12m + last-6m)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"
LAST6_START = pd.Timestamp("2026-01-22")


def _naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)


def _stats(ex: pd.DataFrame) -> dict:
    if ex.empty:
        return {"n": 0, "wins": 0, "wr": 0.0, "exp": 0.0, "tot_r": 0.0, "pf": 0.0, "pnl_usd": 0.0}
    r = pd.to_numeric(ex["pnl_r"], errors="coerce")
    wins = int((r > 0).sum())
    gains = float(r[r > 0].sum())
    losses = float((-r[r <= 0]).sum())
    pf = (gains / losses) if losses > 0 else (999.0 if gains > 0 else 0.0)
    return {
        "n": int(len(ex)),
        "wins": wins,
        "wr": round(wins / len(ex), 4),
        "exp": round(float(r.mean()), 4),
        "tot_r": round(float(r.sum()), 3),
        "pf": round(pf, 3),
        "pnl_usd": round(float(pd.to_numeric(ex["pnl_usd"], errors="coerce").sum()), 2),
    }


def analyze(run_id: str, *, symbol: str | None = None) -> dict:
    run = BT / run_id
    pq, csv = run / "trades.parquet", run / "trades.csv"
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    ex["exit_ts"] = _naive(ex["exit_ts"])
    if symbol:
        ex = ex[ex["symbol"].astype(str).str.upper() == symbol.upper()]
    by_strat = (
        ex.groupby("strategy").apply(lambda g: pd.Series(_stats(g)), include_groups=False)
        .to_dict(orient="index")
        if len(ex)
        else {}
    )
    full = _stats(ex)
    last6 = _stats(ex[ex["exit_ts"] >= LAST6_START])
    return {
        "run_id": run_id,
        "symbol_filter": symbol,
        "meta_symbols": (meta.get("meta") or {}).get("symbols"),
        "risk_pct": (meta.get("meta") or {}).get("base_risk_pct"),
        "full_12m": full,
        "last_6m": last6,
        "by_strategy_12m": by_strat,
        "summary_pf": meta.get("profit_factor"),
        "summary_exp": (meta.get("executed") or {}).get("expectancy_r"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--min-n6", type=int, default=15)
    ap.add_argument("--min-pf6", type=float, default=1.3)
    ap.add_argument("--min-exp6", type=float, default=0.10)
    args = ap.parse_args()
    rep = analyze(args.run_id, symbol=args.symbol)
    print(json.dumps(rep, indent=2, default=str))
    s6 = rep["last_6m"]
    # Plan: if n6 < 15, judge on 12m but flag low-frequency
    use = s6 if s6["n"] >= args.min_n6 else rep["full_12m"]
    window = "last_6m" if s6["n"] >= args.min_n6 else "full_12m_FALLBACK"
    ok = use["n"] >= args.min_n6 or (window.startswith("full") and use["n"] >= args.min_n6)
    # For fallback, still require n>=15 on 12m
    n_ok = use["n"] >= (args.min_n6 if window == "last_6m" else 15)
    pf_ok = use["pf"] >= args.min_pf6
    exp_ok = use["exp"] >= args.min_exp6
    passed = n_ok and pf_ok and exp_ok
    print(
        f"\nGATE window={window} n={use['n']} pf={use['pf']} exp={use['exp']} "
        f"-> {'PASS' if passed else 'FAIL'} "
        f"(need n>={args.min_n6 if window=='last_6m' else 15}, "
        f"pf>={args.min_pf6}, exp>={args.min_exp6})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
