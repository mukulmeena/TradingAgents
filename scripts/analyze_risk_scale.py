#!/usr/bin/env python3
"""Phase 1 gate analyzer: risk-scale runs vs frozen v1e baseline.

Checks:
  1. Trade-list identity (executed signal_ids == v1e)
  2. Daily equity DD < 2% (full-12m and last-6m)
  3. Max equity DD < 6%
  4. Monthly return tables
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"
BASELINE = "bt-12m-exp-lift-v1e"
DAILY_DD_CAP = 0.02
MAX_DD_CAP = 0.06
LAST6_START = pd.Timestamp("2026-01-22")


def _to_naive_utc(s: pd.Series) -> pd.Series:
    ts = pd.to_datetime(s, utc=True, errors="coerce")
    return ts.dt.tz_localize(None)


def _load_ex(run_id: str) -> tuple[pd.DataFrame, dict]:
    run = BT / run_id
    pq, csv = run / "trades.parquet", run / "trades.csv"
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    ex["exit_ts"] = _to_naive_utc(ex["exit_ts"])
    ex["ts"] = _to_naive_utc(ex["ts"])
    ex = ex.sort_values("exit_ts")
    for c in ("pnl_usd", "pnl_r", "equity_before", "equity_after"):
        if c in ex.columns:
            ex[c] = pd.to_numeric(ex[c], errors="coerce")
    return ex, meta


def _equity_curve(ex: pd.DataFrame, start_eq: float) -> pd.DataFrame:
    """Build equity series stamped at exit_ts from pnl_usd (enrich path)."""
    eq = float(start_eq)
    rows = []
    for _, r in ex.iterrows():
        eq = eq + float(r["pnl_usd"])
        rows.append({"exit_ts": r["exit_ts"], "equity": eq, "pnl_usd": float(r["pnl_usd"])})
    return pd.DataFrame(rows)


def _max_dd(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (peak - equity) / peak.replace(0, pd.NA)
    return float(dd.max()) if len(dd) else 0.0


def _daily_dd(curve: pd.DataFrame) -> pd.DataFrame:
    """Per-UTC-day drawdown from that day's opening equity to the day's trough.

    This matches the scorecard 'Daily Drawdown' (intraday loss vs start-of-day),
    not the multi-day peak-to-trough stamped onto a calendar day.
    """
    if curve.empty:
        return pd.DataFrame(columns=["date", "day_dd", "day_ret", "equity_end"])
    c = curve.copy()
    c["date"] = c["exit_ts"].dt.floor("D")
    day_rows = []
    # Reconstruct start-of-day equity: equity just before first trade of the day
    # = equity after last trade of prior day (or start).
    prev_end = None
    for date, g in c.groupby("date"):
        g = g.sort_values("exit_ts")
        # Opening equity = equity before first fill of the day
        # equity_after first trade - pnl of first trade ≈ equity entering day
        day_open = float(g["equity"].iloc[0] - g["pnl_usd"].iloc[0]) if "pnl_usd" in g.columns else (
            float(prev_end) if prev_end is not None else float(g["equity"].iloc[0])
        )
        if prev_end is not None:
            day_open = float(prev_end)
        day_min = float(g["equity"].min())
        day_end = float(g["equity"].iloc[-1])
        day_dd = max(0.0, (day_open - day_min) / day_open) if day_open > 0 else 0.0
        day_ret = (day_end - day_open) / day_open if day_open > 0 else 0.0
        day_rows.append({
            "date": date,
            "day_dd": day_dd,
            "day_ret": day_ret,
            "equity_end": day_end,
        })
        prev_end = day_end
    return pd.DataFrame(day_rows)


def _monthly(ex: pd.DataFrame) -> pd.DataFrame:
    g = ex.copy()
    g["ym"] = g["exit_ts"].dt.to_period("M").astype(str)
    out = g.groupby("ym").agg(n=("pnl_r", "count"), pnl_usd=("pnl_usd", "sum"), tot_r=("pnl_r", "sum"))
    # approximate monthly return vs equity at month start
    return out


def analyze(run_id: str, baseline_id: str = BASELINE) -> dict:
    base_ex, base_meta = _load_ex(baseline_id)
    ex, meta = _load_ex(run_id)
    start_eq = float((meta.get("meta") or {}).get("starting_equity") or 10_000)
    risk = float((meta.get("meta") or {}).get("base_risk_pct") or meta.get("base_risk_pct"))

    base_fp = (
        base_ex["ts"].astype(str)
        + "|"
        + base_ex["symbol"].astype(str)
        + "|"
        + base_ex["strategy"].astype(str)
        + "|"
        + base_ex["side"].astype(str)
    )
    run_fp = (
        ex["ts"].astype(str)
        + "|"
        + ex["symbol"].astype(str)
        + "|"
        + ex["strategy"].astype(str)
        + "|"
        + ex["side"].astype(str)
    )
    # signal_ids are random UUIDs per run — identity = fingerprint + pnl_r
    id_match = (
        set(base_fp) == set(run_fp)
        and len(base_ex) == len(ex)
        and float((base_ex["pnl_r"].reset_index(drop=True) - ex["pnl_r"].reset_index(drop=True)).abs().max()) < 1e-9
    )

    curve = _equity_curve(ex, start_eq)
    max_dd = _max_dd(curve["equity"]) if len(curve) else 0.0
    daily = _daily_dd(curve)
    worst_daily = float(daily["day_dd"].max()) if len(daily) else 0.0
    top5 = daily.nlargest(5, "day_dd") if len(daily) else daily

    # last-6m slice
    mask6 = ex["exit_ts"] >= LAST6_START
    ex6 = ex.loc[mask6]
    curve6 = _equity_curve(ex6, float(ex6["equity_before"].iloc[0]) if len(ex6) else start_eq) if len(ex6) else curve.iloc[0:0]
    # Better: take full curve filtered to last-6m for DD continuity
    curve6_cont = curve[curve["exit_ts"] >= LAST6_START].copy()
    if len(curve6_cont):
        # rebase peak for window-local max DD, and daily DD within window using global peak continuity
        max_dd_6 = _max_dd(curve6_cont["equity"])
        daily6 = _daily_dd(curve6_cont)
        worst_daily_6 = float(daily6["day_dd"].max()) if len(daily6) else 0.0
    else:
        max_dd_6 = worst_daily_6 = 0.0
        daily6 = daily.iloc[0:0]

    end_eq = float(curve["equity"].iloc[-1]) if len(curve) else start_eq
    months = max(1.0, (ex["exit_ts"].max() - ex["exit_ts"].min()).days / 30.4375) if len(ex) else 12.0
    # Prefer meta months
    months_meta = float((meta.get("meta") or {}).get("months") or 12.0)
    monthly_ret = (end_eq / start_eq) ** (1.0 / months_meta) - 1.0

    # last-6m pnl / starting equity of window
    if len(ex6):
        eq0_6 = float(ex6["equity_before"].iloc[0])
        eq1_6 = float(ex6["equity_after"].iloc[-1])
        months_6 = 6.0
        monthly_ret_6 = (eq1_6 / eq0_6) ** (1.0 / months_6) - 1.0 if eq0_6 > 0 else 0.0
    else:
        monthly_ret_6 = 0.0
        eq0_6 = eq1_6 = start_eq

    gate_id = id_match
    gate_daily_12 = worst_daily < DAILY_DD_CAP
    gate_daily_6 = worst_daily_6 < DAILY_DD_CAP
    gate_max_12 = max_dd < MAX_DD_CAP
    gate_max_6 = max_dd_6 < MAX_DD_CAP
    # Plan: pass/fail on last-6m authority for DD; identity always required
    passed = gate_id and gate_daily_6 and gate_max_6 and gate_daily_12 and gate_max_12

    report = {
        "run_id": run_id,
        "risk_pct": risk,
        "n": int(len(ex)),
        "n_baseline": int(len(base_ex)),
        "signal_ids_match": gate_id,
        "missing_vs_base": sorted(set(base_fp) - set(run_fp))[:5],
        "extra_vs_base": sorted(set(run_fp) - set(base_fp))[:5],
        "pf": meta.get("profit_factor"),
        "exp": (meta.get("executed") or {}).get("expectancy_r"),
        "wr": (meta.get("executed") or {}).get("win_rate"),
        "total_r": (meta.get("executed") or {}).get("total_r"),
        "end_equity": end_eq,
        "overall_pnl": end_eq - start_eq,
        "monthly_ret_12m": monthly_ret,
        "monthly_ret_last6m": monthly_ret_6,
        "max_dd_12m": max_dd,
        "max_dd_last6m": max_dd_6,
        "worst_daily_dd_12m": worst_daily,
        "worst_daily_dd_last6m": worst_daily_6,
        "top5_daily_dd": top5.to_dict(orient="records"),
        "gates": {
            "trade_list_identity": gate_id,
            "daily_dd_12m": gate_daily_12,
            "daily_dd_last6m": gate_daily_6,
            "max_dd_12m": gate_max_12,
            "max_dd_last6m": gate_max_6,
            "PASS": passed,
        },
    }
    return report


def _print(rep: dict) -> None:
    g = rep["gates"]
    print(f"\n=== {rep['run_id']}  risk={rep['risk_pct']} ===")
    print(f"n={rep['n']} (base={rep['n_baseline']})  ids_match={rep['signal_ids_match']}")
    print(f"PF={rep['pf']}  exp={rep['exp']}  WR={rep['wr']}  totR={rep['total_r']}")
    print(f"equity_end=${rep['end_equity']:,.2f}  pnl=${rep['overall_pnl']:,.2f}")
    print(f"monthly_ret  12m={rep['monthly_ret_12m']:.2%}  last6m={rep['monthly_ret_last6m']:.2%}")
    print(f"max_dd       12m={rep['max_dd_12m']:.2%}  last6m={rep['max_dd_last6m']:.2%}  "
          f"(cap {MAX_DD_CAP:.0%})")
    print(f"worst_daily  12m={rep['worst_daily_dd_12m']:.2%}  last6m={rep['worst_daily_dd_last6m']:.2%}  "
          f"(cap {DAILY_DD_CAP:.0%})")
    print("top5 daily DD:")
    for row in rep["top5_daily_dd"]:
        print(f"  {row['date']}: {row['day_dd']:.2%}")
    print("GATES:", {k: ("PASS" if v else "FAIL") for k, v in g.items()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="+")
    ap.add_argument("--baseline", default=BASELINE)
    args = ap.parse_args(argv)
    results = []
    for rid in args.run_ids:
        rep = analyze(rid, args.baseline)
        _print(rep)
        results.append(rep)
    # Pick highest risk that PASSes
    passed = [r for r in results if r["gates"]["PASS"]]
    if passed:
        winner = max(passed, key=lambda r: r["risk_pct"])
        print(f"\n>>> WINNER: {winner['run_id']} risk={winner['risk_pct']} "
              f"monthly_12m={winner['monthly_ret_12m']:.2%} "
              f"monthly_6m={winner['monthly_ret_last6m']:.2%}")
    else:
        print("\n>>> NO RISK LEVEL PASSED ALL GATES — keep BASE_RISK_PCT=0.50")
    out = BT / "_phase1_risk_scale_report.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
