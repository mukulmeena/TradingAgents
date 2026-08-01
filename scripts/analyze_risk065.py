#!/usr/bin/env python3
"""Option A gate: risk=0.65 on locked heat2 book vs bt-12m-book-heat2.

Gates (pass/fail authority = last-6m for DD; identity is diagnostic):
  1. Worst daily equity DD < 2% (full-12m AND last-6m)
  2. Max equity DD < 6% (full-12m AND last-6m)
  3. Trade fingerprints vs heat2 (expect near-match; heat+equity path may diverge)

If PASS: recommend locking BASE_RISK_PCT=0.65 and MAX_PORTFOLIO_HEAT_PCT=1.30.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"
BASELINE = "bt-12m-book-heat2"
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


def _fp(ex: pd.DataFrame) -> pd.Series:
    return (
        ex["ts"].astype(str)
        + "|"
        + ex["symbol"].astype(str)
        + "|"
        + ex["strategy"].astype(str)
        + "|"
        + ex["side"].astype(str)
    )


def _equity_curve(ex: pd.DataFrame, start_eq: float) -> pd.DataFrame:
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
    if curve.empty:
        return pd.DataFrame(columns=["date", "day_dd", "day_ret", "equity_end"])
    c = curve.copy()
    c["date"] = c["exit_ts"].dt.floor("D")
    day_rows = []
    prev_end = None
    for date, g in c.groupby("date"):
        g = g.sort_values("exit_ts")
        day_open = float(prev_end) if prev_end is not None else float(
            g["equity"].iloc[0] - g["pnl_usd"].iloc[0]
        )
        day_min = float(g["equity"].min())
        day_end = float(g["equity"].iloc[-1])
        day_dd = max(0.0, (day_open - day_min) / day_open) if day_open > 0 else 0.0
        day_ret = (day_end - day_open) / day_open if day_open > 0 else 0.0
        day_rows.append(
            {"date": date, "day_dd": day_dd, "day_ret": day_ret, "equity_end": day_end}
        )
        prev_end = day_end
    return pd.DataFrame(day_rows)


def analyze(run_id: str, baseline_id: str = BASELINE) -> dict:
    base_ex, base_meta = _load_ex(baseline_id)
    ex, meta = _load_ex(run_id)
    start_eq = float((meta.get("meta") or {}).get("starting_equity") or 10_000)
    risk = float((meta.get("meta") or {}).get("base_risk_pct") or 0.0)
    heat = float((meta.get("meta") or {}).get("max_portfolio_heat_pct") or 0.0)
    conc = int((meta.get("meta") or {}).get("max_concurrent_positions") or 0)

    base_fp, run_fp = _fp(base_ex), _fp(ex)
    overlap = len(set(base_fp) & set(run_fp))
    id_match = (
        set(base_fp) == set(run_fp)
        and len(base_ex) == len(ex)
        and float(
            (base_ex["pnl_r"].reset_index(drop=True) - ex["pnl_r"].reset_index(drop=True))
            .abs()
            .max()
        )
        < 1e-9
    )

    curve = _equity_curve(ex, start_eq)
    max_dd = _max_dd(curve["equity"]) if len(curve) else 0.0
    daily = _daily_dd(curve)
    worst_daily = float(daily["day_dd"].max()) if len(daily) else 0.0
    top5 = daily.nlargest(5, "day_dd") if len(daily) else daily

    mask6 = ex["exit_ts"] >= LAST6_START
    ex6 = ex.loc[mask6]
    curve6 = curve[curve["exit_ts"] >= LAST6_START].copy()
    max_dd_6 = _max_dd(curve6["equity"]) if len(curve6) else 0.0
    daily6 = _daily_dd(curve6) if len(curve6) else daily.iloc[0:0]
    worst_daily_6 = float(daily6["day_dd"].max()) if len(daily6) else 0.0

    end_eq = float(curve["equity"].iloc[-1]) if len(curve) else start_eq
    months_meta = float((meta.get("meta") or {}).get("months") or 12.0)
    monthly_ret = (end_eq / start_eq) ** (1.0 / months_meta) - 1.0
    if len(ex6):
        eq0_6 = float(ex6["equity_before"].iloc[0])
        eq1_6 = float(ex6["equity_after"].iloc[-1])
        monthly_ret_6 = (eq1_6 / eq0_6) ** (1.0 / 6.0) - 1.0 if eq0_6 > 0 else 0.0
    else:
        monthly_ret_6 = 0.0

    # Half-year PnL split (diagnostic)
    h2 = ex[ex["exit_ts"] < LAST6_START]
    h1 = ex[ex["exit_ts"] >= LAST6_START]

    gate_daily_12 = worst_daily < DAILY_DD_CAP
    gate_daily_6 = worst_daily_6 < DAILY_DD_CAP
    gate_max_12 = max_dd < MAX_DD_CAP
    gate_max_6 = max_dd_6 < MAX_DD_CAP
    # Identity is diagnostic only for heat-aware sizing (equity path diverges).
    passed = gate_daily_6 and gate_max_6 and gate_daily_12 and gate_max_12

    base_m = base_meta.get("meta") or {}
    return {
        "run_id": run_id,
        "baseline": baseline_id,
        "risk_pct": risk,
        "max_heat_pct": heat,
        "max_concurrent": conc,
        "n": int(len(ex)),
        "n_baseline": int(len(base_ex)),
        "fingerprint_overlap": overlap,
        "fingerprint_match_exact": id_match,
        "pf": meta.get("profit_factor"),
        "exp": (meta.get("executed") or {}).get("expectancy_r"),
        "wr": (meta.get("executed") or {}).get("win_rate"),
        "total_r": (meta.get("executed") or {}).get("total_r"),
        "end_equity": end_eq,
        "overall_pnl": end_eq - start_eq,
        "baseline_pnl": float(base_m.get("overall_pnl_usd") or 0.0),
        "monthly_ret_12m": monthly_ret,
        "monthly_ret_last6m": monthly_ret_6,
        "max_dd_12m": max_dd,
        "max_dd_last6m": max_dd_6,
        "worst_daily_dd_12m": worst_daily,
        "worst_daily_dd_last6m": worst_daily_6,
        "top5_daily_dd": top5.to_dict(orient="records"),
        "h2_25_pnl": float(h2["pnl_usd"].sum()) if len(h2) else 0.0,
        "h1_26_pnl": float(h1["pnl_usd"].sum()) if len(h1) else 0.0,
        "gates": {
            "daily_dd_12m": gate_daily_12,
            "daily_dd_last6m": gate_daily_6,
            "max_dd_12m": gate_max_12,
            "max_dd_last6m": gate_max_6,
            "fingerprint_exact": id_match,
            "PASS": passed,
        },
    }


def _print(rep: dict) -> None:
    g = rep["gates"]
    print(f"\n=== {rep['run_id']} vs {rep['baseline']} ===")
    print(
        f"risk={rep['risk_pct']} heat={rep['max_heat_pct']} "
        f"concurrent={rep['max_concurrent']}"
    )
    print(
        f"n={rep['n']} (base={rep['n_baseline']})  "
        f"fp_overlap={rep['fingerprint_overlap']}  "
        f"fp_exact={rep['fingerprint_match_exact']}"
    )
    print(f"PF={rep['pf']}  exp={rep['exp']}  WR={rep['wr']}  totR={rep['total_r']}")
    print(
        f"equity_end=${rep['end_equity']:,.2f}  pnl=${rep['overall_pnl']:,.2f}  "
        f"(base pnl=${rep['baseline_pnl']:,.2f})"
    )
    print(
        f"monthly_ret  12m={rep['monthly_ret_12m']:.2%}  "
        f"last6m={rep['monthly_ret_last6m']:.2%}"
    )
    print(
        f"max_dd       12m={rep['max_dd_12m']:.2%}  last6m={rep['max_dd_last6m']:.2%}  "
        f"(cap {MAX_DD_CAP:.0%})"
    )
    print(
        f"worst_daily  12m={rep['worst_daily_dd_12m']:.2%}  "
        f"last6m={rep['worst_daily_dd_last6m']:.2%}  "
        f"(cap {DAILY_DD_CAP:.0%})"
    )
    print(
        f"half-year    H2-25=${rep['h2_25_pnl']:,.0f}  H1-26=${rep['h1_26_pnl']:,.0f}"
    )
    print("top5 daily DD:")
    for row in rep["top5_daily_dd"]:
        print(f"  {row['date']}: {row['day_dd']:.2%}")
    print("GATES:", {k: ("PASS" if v else "FAIL") for k, v in g.items()})
    if g["PASS"]:
        print(
            "\n>>> PASS — lock BASE_RISK_PCT=0.65, MAX_PORTFOLIO_HEAT_PCT=1.30"
        )
    else:
        print("\n>>> FAIL — keep BASE_RISK_PCT=0.50, MAX_PORTFOLIO_HEAT_PCT=1.0")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id", nargs="?", default="bt-12m-book-risk065")
    ap.add_argument("--baseline", default=BASELINE)
    args = ap.parse_args(argv)
    rep = analyze(args.run_id, args.baseline)
    _print(rep)
    out = BT / "_optionA_risk065_report.json"
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}")
    return 0 if rep["gates"]["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
