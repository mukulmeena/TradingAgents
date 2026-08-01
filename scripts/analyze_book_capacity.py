#!/usr/bin/env python3
"""Phase 3 combined-book gate vs frozen v1e baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"
LAST6 = pd.Timestamp("2026-01-22")
DAILY_DD_CAP = 0.02
MAX_DD_CAP = 0.06


def _naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)


def _load(run_id: str) -> tuple[pd.DataFrame, dict]:
    run = BT / run_id
    df = pd.read_parquet(run / "trades.parquet") if (run / "trades.parquet").exists() else pd.read_csv(run / "trades.csv")
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    ex["exit_ts"] = _naive(ex["exit_ts"])
    for c in ("pnl_r", "pnl_usd", "equity_before", "equity_after"):
        ex[c] = pd.to_numeric(ex[c], errors="coerce")
    return ex.sort_values("exit_ts"), meta


def _stats(ex: pd.DataFrame) -> dict:
    if ex.empty:
        return {"n": 0, "exp": 0.0, "pf": 0.0, "tot_r": 0.0, "wr": 0.0, "pnl_usd": 0.0}
    r = ex["pnl_r"]
    gains = float(r[r > 0].sum())
    losses = float((-r[r <= 0]).sum())
    pf = gains / losses if losses > 0 else 999.0
    return {
        "n": int(len(ex)),
        "exp": round(float(r.mean()), 4),
        "pf": round(pf, 3),
        "tot_r": round(float(r.sum()), 3),
        "wr": round(float((r > 0).mean()), 4),
        "pnl_usd": round(float(ex["pnl_usd"].sum()), 2),
    }


def _curve_dd(ex: pd.DataFrame, start_eq: float) -> tuple[float, float]:
    eq = float(start_eq)
    rows = []
    for _, r in ex.iterrows():
        eq += float(r["pnl_usd"])
        rows.append({"exit_ts": r["exit_ts"], "equity": eq, "pnl_usd": float(r["pnl_usd"])})
    curve = pd.DataFrame(rows)
    if curve.empty:
        return 0.0, 0.0
    peak = curve["equity"].cummax()
    max_dd = float(((peak - curve["equity"]) / peak).max())
    # daily DD from day-open
    curve["date"] = curve["exit_ts"].dt.floor("D")
    worst = 0.0
    prev = start_eq
    for _, g in curve.groupby("date"):
        day_open = prev
        day_min = float(g["equity"].min())
        worst = max(worst, max(0.0, (day_open - day_min) / day_open))
        prev = float(g["equity"].iloc[-1])
    return max_dd, worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--baseline", default="bt-12m-exp-lift-v1e")
    ap.add_argument("--new-symbol", required=True, help="e.g. LINK-USD")
    ap.add_argument("--min-pf", type=float, default=1.55)
    ap.add_argument("--min-exp", type=float, default=0.17)
    ap.add_argument("--min-sym-exp", type=float, default=0.05)
    ap.add_argument("--min-sym-n", type=int, default=20)
    args = ap.parse_args()

    ex, meta = _load(args.run_id)
    base, bmeta = _load(args.baseline)
    start = float((meta.get("meta") or {}).get("starting_equity") or 10000)

    full = _stats(ex)
    last6 = _stats(ex[ex["exit_ts"] >= LAST6])
    base_full = _stats(base)
    base_6 = _stats(base[base["exit_ts"] >= LAST6])

    sym = args.new_symbol.upper()
    # accept USD or USDT form
    alts = {sym, sym.replace("-USDT", "-USD"), sym.replace("-USD", "-USDT")}
    sex = ex[ex["symbol"].astype(str).str.upper().isin(alts)]
    sym_full = _stats(sex)
    sym_6 = _stats(sex[sex["exit_ts"] >= LAST6])

    max_dd, daily_dd = _curve_dd(ex, start)
    max_dd6, daily_dd6 = _curve_dd(ex[ex["exit_ts"] >= LAST6], float(ex.loc[ex["exit_ts"] >= LAST6, "equity_before"].iloc[0]) if (ex["exit_ts"] >= LAST6).any() else start)

    # Gates (last-6m authority for book quality; symbol n on 12m)
    g_sym_n = sym_full["n"] >= args.min_sym_n
    g_sym_exp = sym_full["exp"] >= args.min_sym_exp
    g_pf = last6["pf"] >= args.min_pf
    g_exp = last6["exp"] >= args.min_exp
    g_daily = daily_dd < DAILY_DD_CAP and daily_dd6 < DAILY_DD_CAP
    g_max = max_dd < MAX_DD_CAP and max_dd6 < MAX_DD_CAP
    # also don't tank vs baseline last6
    g_vs_base = last6["pf"] >= base_6["pf"] * 0.95 and last6["exp"] >= base_6["exp"] * 0.95

    passed = all([g_sym_n, g_sym_exp, g_pf, g_exp, g_daily, g_max, g_vs_base])

    rep = {
        "run_id": args.run_id,
        "new_symbol": sym,
        "book_12m": full,
        "book_last6m": last6,
        "baseline_last6m": base_6,
        "symbol_12m": sym_full,
        "symbol_last6m": sym_6,
        "max_dd_12m": round(max_dd, 4),
        "max_dd_last6m": round(max_dd6, 4),
        "daily_dd_12m": round(daily_dd, 4),
        "daily_dd_last6m": round(daily_dd6, 4),
        "gates": {
            "symbol_n_12m": g_sym_n,
            "symbol_exp_12m": g_sym_exp,
            "book_pf_last6m": g_pf,
            "book_exp_last6m": g_exp,
            "daily_dd": g_daily,
            "max_dd": g_max,
            "vs_baseline_last6m": g_vs_base,
            "PASS": passed,
        },
    }
    print(json.dumps(rep, indent=2))
    print("GATES:", {k: ("PASS" if v else "FAIL") for k, v in rep["gates"].items()})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
