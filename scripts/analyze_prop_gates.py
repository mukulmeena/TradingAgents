#!/usr/bin/env python3
"""Prop-constraint gate analyzer for Stellar 2-Step $100K research runs.

Hard gates: last-6m n/PF/exp, DLL day, static MLL, Quick Strike.
Soft speed: Phase1 median trading days + hit rate — flexible (not ≤7 TD),
but fails if clears are too slow.
Exit 0 = PASS, 1 = FAIL, 2 = load error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"
LAST6_START = pd.Timestamp("2026-01-22")
DLL_INTERNAL = 0.04
MLL_INTERNAL = 0.08
MIN_N6 = 40
MIN_PF6 = 1.3
MIN_EXP6 = 0.0
QUICK_STRIKE_MAX = 0.10
# Soft challenge-speed (flexible days; not a hard ≤7 rule).
SOFT_PHASE1_HIT_RATE_MIN = 0.35
SOFT_PHASE1_MEDIAN_MAX_TD = 45  # ~2 months of trading days — acceptable
SOFT_PHASE1_TOO_SLOW_TD = 60  # beyond this = "takes too long"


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


def _equity_dd(ex: pd.DataFrame, starting: float) -> dict:
    if ex.empty or "equity_after" not in ex.columns:
        return {
            "max_dd": 0.0,
            "worst_day": 0.0,
            "min_equity": float(starting),
            "static_mll_breach": False,
            "static_mll_internal_breach": False,
        }
    rows = ex.sort_values("exit_ts")
    eq = pd.to_numeric(rows["equity_after"], errors="coerce")
    peak = float(starting)
    max_dd = 0.0
    min_eq = float(starting)
    for v in eq:
        if pd.isna(v):
            continue
        v = float(v)
        min_eq = min(min_eq, v)
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
    day = rows["exit_ts"].dt.floor("D")
    prev = float(starting)
    worst_day = 0.0
    for _, g in rows.groupby(day, sort=True):
        end = float(pd.to_numeric(g["equity_after"], errors="coerce").iloc[-1])
        day_ret = (end - prev) / prev if prev > 0 else 0.0
        if day_ret < worst_day:
            worst_day = day_ret
        prev = end
    firm_floor = float(starting) * (1.0 - 0.10)
    internal_floor = float(starting) * (1.0 - MLL_INTERNAL)
    return {
        "max_dd": round(max_dd, 4),
        "worst_day": round(abs(worst_day), 4),
        "min_equity": round(min_eq, 2),
        "static_mll_breach": min_eq < firm_floor - 1e-9,
        "static_mll_internal_breach": min_eq < internal_floor - 1e-9,
    }


def _quick_strike_share(ex: pd.DataFrame) -> float:
    if ex.empty or "entry_ts" not in ex.columns or "exit_ts" not in ex.columns:
        return 0.0
    e = ex.copy()
    e["entry_ts"] = _naive(e["entry_ts"])
    e["exit_ts"] = _naive(e["exit_ts"])
    hold = (e["exit_ts"] - e["entry_ts"]).dt.total_seconds()
    pnl = pd.to_numeric(e["pnl_usd"], errors="coerce").fillna(0.0)
    wins = pnl > 0
    gross = float(pnl[wins].sum())
    if gross <= 0:
        return 0.0
    qs = float(pnl[wins & (hold <= 30)].sum())
    return round(qs / gross, 4)


def _phase1_speed(ex: pd.DataFrame, starting: float) -> dict:
    """Rolling Phase1 (+8%) speed summary — soft bars only."""
    if ex.empty or "equity_after" not in ex.columns:
        return {
            "hit_rate": 0.0,
            "median_trading_days": None,
            "p75_trading_days": None,
            "n_windows_hit": 0,
        }
    rows = ex.sort_values("exit_ts")
    day_end = (
        rows.assign(_day=rows["exit_ts"].dt.floor("D"))
        .groupby("_day", sort=True)["equity_after"]
        .last()
        .dropna()
    )
    keys = list(day_end.index)
    vals = [float(v) for v in day_end.values]
    hits_td: list[int] = []
    for i, start_day in enumerate(keys):
        start_eq = vals[i - 1] if i > 0 else float(starting)
        sub = rows[rows["exit_ts"] >= start_day]
        if sub.empty:
            continue
        trading_days: set = set()
        cur_day = None
        day_start = float(start_eq)
        prev_eq = float(start_eq)
        breached = False
        hit_td = None
        for _, row in sub.iterrows():
            d = row["exit_ts"].floor("D")
            if cur_day is None:
                cur_day = d
                day_start = float(start_eq)
            elif d != cur_day:
                day_start = float(prev_eq)
                cur_day = d
            trading_days.add(d)
            prev_eq = float(row["equity_after"])
            day_loss = max(0.0, day_start - prev_eq) / float(starting)
            mll = max(0.0, start_eq - prev_eq) / start_eq if start_eq > 0 else 0.0
            if day_loss > DLL_INTERNAL + 1e-9 or mll > MLL_INTERNAL + 1e-9:
                breached = True
                break
            if (prev_eq - start_eq) / start_eq >= 0.08 - 1e-12:
                hit_td = len(trading_days)
                break
        if hit_td is not None and not breached:
            hits_td.append(int(hit_td))
    if not hits_td:
        return {
            "hit_rate": 0.0,
            "median_trading_days": None,
            "p75_trading_days": None,
            "n_windows_hit": 0,
            "n_start_days": len(keys),
        }
    s = pd.Series(hits_td)
    return {
        "hit_rate": round(len(hits_td) / max(1, len(keys)), 4),
        "median_trading_days": float(s.median()),
        "p75_trading_days": float(s.quantile(0.75)),
        "n_windows_hit": len(hits_td),
        "n_start_days": len(keys),
    }


def analyze(run_id: str) -> dict:
    run = BT / run_id
    pq, csv = run / "trades.parquet", run / "trades.csv"
    if not pq.exists() and not csv.exists():
        raise FileNotFoundError(f"no trades in {run}")
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    starting = float(meta.get("meta", {}).get("starting_equity") or meta.get("starting_equity") or 100000)
    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    ex["exit_ts"] = _naive(ex["exit_ts"])
    full = _stats(ex)
    last6 = _stats(ex[ex["exit_ts"] >= LAST6_START])
    dd = _equity_dd(ex, starting)
    qs = _quick_strike_share(ex)
    speed = _phase1_speed(ex, starting)
    med = speed.get("median_trading_days")
    hit = float(speed.get("hit_rate") or 0.0)
    speed_ok = (
        hit >= SOFT_PHASE1_HIT_RATE_MIN
        and med is not None
        and float(med) <= SOFT_PHASE1_MEDIAN_MAX_TD
        and float(med) <= SOFT_PHASE1_TOO_SLOW_TD
    )
    checks = {
        "n6_ok": last6["n"] >= MIN_N6,
        "pf6_ok": last6["pf"] >= MIN_PF6,
        "exp6_ok": last6["exp"] > MIN_EXP6,
        "worst_day_ok": dd["worst_day"] <= DLL_INTERNAL + 1e-9,
        "static_mll_ok": not dd["static_mll_internal_breach"],
        "quick_strike_ok": qs < QUICK_STRIKE_MAX,
        "speed_soft_ok": speed_ok,
    }
    passed = all(checks.values())
    return {
        "run_id": run_id,
        "prop_mode": meta.get("meta", {}).get("prop_mode"),
        "starting_equity": starting,
        "full": full,
        "last6": last6,
        "drawdown": dd,
        "quick_strike_win_share": qs,
        "phase1_speed": speed,
        "checks": checks,
        "pass": passed,
        "gates": {
            "min_n6": MIN_N6,
            "min_pf6": MIN_PF6,
            "min_exp6": MIN_EXP6,
            "dll_internal": DLL_INTERNAL,
            "mll_internal": MLL_INTERNAL,
            "quick_strike_max": QUICK_STRIKE_MAX,
            "soft_phase1_hit_rate_min": SOFT_PHASE1_HIT_RATE_MIN,
            "soft_phase1_median_max_td": SOFT_PHASE1_MEDIAN_MAX_TD,
            "soft_phase1_too_slow_td": SOFT_PHASE1_TOO_SLOW_TD,
            "note": "No hard ≤7 TD rule; soft median≤45 TD + hit_rate≥35%.",
        },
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
    print(json.dumps(out, indent=2))
    print("RESULT:", "PASS" if out["pass"] else "FAIL")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
