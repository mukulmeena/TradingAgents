#!/usr/bin/env python3
"""Phase 4 heat gate: compare heat2 vs heat1 (1-slot) baseline."""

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
MAX_DD_CAP = 0.065  # Phase 4 allowance


def _naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)


def _load(run_id: str) -> tuple[pd.DataFrame, dict]:
    run = BT / run_id
    df = pd.read_parquet(run / "trades.parquet") if (run / "trades.parquet").exists() else pd.read_csv(run / "trades.csv")
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    ex["exit_ts"] = _naive(ex["exit_ts"])
    ex["ts"] = _naive(ex["ts"])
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


def _dds(ex: pd.DataFrame, start_eq: float) -> tuple[float, float]:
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
    curve["date"] = curve["exit_ts"].dt.floor("D")
    worst = 0.0
    prev = start_eq
    for _, g in curve.groupby("date"):
        day_open = prev
        day_min = float(g["equity"].min())
        worst = max(worst, max(0.0, (day_open - day_min) / day_open))
        prev = float(g["equity"].iloc[-1])
    return max_dd, worst


def _max_concurrent(ex: pd.DataFrame) -> int:
    events = []
    for _, r in ex.iterrows():
        events.append((r["ts"], 1))
        events.append((r["exit_ts"], -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur = mx = 0
    for _, d in events:
        cur += d
        mx = max(mx, cur)
    return mx


def _monthly_ret(ex: pd.DataFrame, months: float = 12.0) -> float:
    if ex.empty:
        return 0.0
    start = float(ex["equity_before"].iloc[0])
    end = float(ex["equity_after"].iloc[-1])
    if start <= 0:
        return 0.0
    return (end / start) ** (1.0 / months) - 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("heat2_run")
    ap.add_argument("--baseline", default="bt-12m-book-heat1")
    args = ap.parse_args()

    h2, m2 = _load(args.heat2_run)
    h1, m1 = _load(args.baseline)
    start2 = float((m2.get("meta") or {}).get("starting_equity") or 10000)
    start1 = float((m1.get("meta") or {}).get("starting_equity") or 10000)

    s2_12, s1_12 = _stats(h2), _stats(h1)
    s2_6 = _stats(h2[h2["exit_ts"] >= LAST6])
    s1_6 = _stats(h1[h1["exit_ts"] >= LAST6])
    dd2, daily2 = _dds(h2, start2)
    dd1, daily1 = _dds(h1, start1)
    dd2_6, daily2_6 = _dds(h2[h2["exit_ts"] >= LAST6], float(h2.loc[h2["exit_ts"] >= LAST6, "equity_before"].iloc[0]) if (h2["exit_ts"] >= LAST6).any() else start2)
    dd1_6, daily1_6 = _dds(h1[h1["exit_ts"] >= LAST6], float(h1.loc[h1["exit_ts"] >= LAST6, "equity_before"].iloc[0]) if (h1["exit_ts"] >= LAST6).any() else start1)

    mr2_12 = _monthly_ret(h2, 12)
    mr1_12 = _monthly_ret(h1, 12)
    mr2_6 = _monthly_ret(h2[h2["exit_ts"] >= LAST6], 6) if (h2["exit_ts"] >= LAST6).any() else 0.0
    mr1_6 = _monthly_ret(h1[h1["exit_ts"] >= LAST6], 6) if (h1["exit_ts"] >= LAST6).any() else 0.0

    # Gates (last-6m authority for return; quality within 5% of 1-slot on last-6m)
    g_ret = mr2_6 > mr1_6
    g_exp = abs(s2_6["exp"] - s1_6["exp"]) / max(abs(s1_6["exp"]), 1e-6) <= 0.05 or s2_6["exp"] >= s1_6["exp"]
    # Plan: per-trade exp/PF within 5% of 1-slot
    g_pf = abs(s2_6["pf"] - s1_6["pf"]) / max(s1_6["pf"], 1e-6) <= 0.05 or s2_6["pf"] >= s1_6["pf"]
    # Also check 12m quality drift not severe
    g_exp12 = abs(s2_12["exp"] - s1_12["exp"]) / max(abs(s1_12["exp"]), 1e-6) <= 0.05 or s2_12["exp"] >= s1_12["exp"] * 0.95
    g_daily = daily2 < DAILY_DD_CAP and daily2_6 < DAILY_DD_CAP
    g_max = dd2 < MAX_DD_CAP and dd2_6 < MAX_DD_CAP
    g_cap = _max_concurrent(h2) <= int((m2.get("meta") or {}).get("max_concurrent_positions") or 2)

    passed = g_ret and g_exp and g_pf and g_daily and g_max

    rep = {
        "heat2": args.heat2_run,
        "heat1": args.baseline,
        "heat2_12m": s2_12,
        "heat1_12m": s1_12,
        "heat2_last6m": s2_6,
        "heat1_last6m": s1_6,
        "monthly_ret_12m": {"heat2": mr2_12, "heat1": mr1_12},
        "monthly_ret_last6m": {"heat2": mr2_6, "heat1": mr1_6},
        "max_concurrent_observed": {"heat2": _max_concurrent(h2), "heat1": _max_concurrent(h1)},
        "max_dd": {"heat2_12m": dd2, "heat2_6m": dd2_6, "heat1_12m": dd1, "heat1_6m": dd1_6},
        "daily_dd": {"heat2_12m": daily2, "heat2_6m": daily2_6, "heat1_12m": daily1, "heat1_6m": daily1_6},
        "gates": {
            "monthly_ret_last6m_up": g_ret,
            "exp_within_5pct_last6m": g_exp,
            "pf_within_5pct_last6m": g_pf,
            "exp_12m_ok": g_exp12,
            "daily_dd": g_daily,
            "max_dd": g_max,
            "concurrent_capped": g_cap,
            "PASS": passed,
        },
    }
    print(json.dumps(rep, indent=2, default=str))
    print("GATES:", {k: ("PASS" if v else "FAIL") for k, v in rep["gates"].items()})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
