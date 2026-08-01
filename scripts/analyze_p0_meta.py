#!/usr/bin/env python3
"""P0 meta-filter gate: bt-12m-book-p0-meta vs bt-12m-book-risk065.

Keep if last-6m PF & exp >= baseline, DD caps OK, and (12m PnL or last-6m
monthly return) improves. Otherwise recommend revert.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"
BASELINE = "bt-12m-book-risk065"
LAST6 = pd.Timestamp("2026-01-22")
DAILY_DD_CAP = 0.02
MAX_DD_CAP = 0.06


def _naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)


def _load(run_id: str) -> tuple[pd.DataFrame, dict]:
    run = BT / run_id
    pq, csv = run / "trades.parquet", run / "trades.csv"
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    ex["exit_ts"] = _naive(ex["exit_ts"])
    for c in ("pnl_r", "pnl_usd", "equity_before", "equity_after", "p_win"):
        if c in ex.columns:
            ex[c] = pd.to_numeric(ex[c], errors="coerce")
    return ex.sort_values("exit_ts"), meta


def _stats(ex: pd.DataFrame) -> dict:
    if ex.empty:
        return {"n": 0, "exp": 0.0, "pf": 0.0, "tot_r": 0.0, "wr": 0.0, "pnl_usd": 0.0}
    r = ex["pnl_r"]
    gains = float(r[r > 0].sum())
    losses = float((-r[r <= 0]).sum())
    pf = gains / losses if losses > 0 else float("inf")
    return {
        "n": int(len(ex)),
        "exp": float(r.mean()),
        "pf": float(pf),
        "tot_r": float(r.sum()),
        "wr": float((r > 0).mean()),
        "pnl_usd": float(ex["pnl_usd"].sum()),
    }


def _equity_curve(ex: pd.DataFrame, start_eq: float) -> pd.DataFrame:
    eq = float(start_eq)
    rows = []
    for _, r in ex.iterrows():
        eq += float(r["pnl_usd"])
        rows.append({"exit_ts": r["exit_ts"], "equity": eq, "pnl_usd": float(r["pnl_usd"])})
    return pd.DataFrame(rows)


def _max_dd(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (peak - equity) / peak.replace(0, pd.NA)
    return float(dd.max()) if len(dd) else 0.0


def _worst_daily(curve: pd.DataFrame, start_eq: float) -> float:
    if curve.empty:
        return 0.0
    c = curve.copy()
    c["date"] = c["exit_ts"].dt.floor("D")
    worst = 0.0
    prev = float(start_eq)
    for _, g in c.groupby("date"):
        g = g.sort_values("exit_ts")
        day_open = prev
        day_min = float(g["equity"].min())
        worst = max(worst, max(0.0, (day_open - day_min) / day_open) if day_open > 0 else 0.0)
        prev = float(g["equity"].iloc[-1])
    return worst


def analyze(run_id: str, baseline_id: str = BASELINE) -> dict:
    base_ex, base_meta = _load(baseline_id)
    ex, meta = _load(run_id)
    start_eq = float((meta.get("meta") or {}).get("starting_equity") or 10_000)
    base_start = float((base_meta.get("meta") or {}).get("starting_equity") or 10_000)

    s12 = _stats(ex)
    b12 = _stats(base_ex)
    s6 = _stats(ex[ex["exit_ts"] >= LAST6])
    b6 = _stats(base_ex[base_ex["exit_ts"] >= LAST6])

    curve = _equity_curve(ex, start_eq)
    max_dd = _max_dd(curve["equity"]) if len(curve) else 0.0
    worst_d = _worst_daily(curve, start_eq)
    curve6 = curve[curve["exit_ts"] >= LAST6]
    max_dd6 = _max_dd(curve6["equity"]) if len(curve6) else 0.0
    # continuity for daily: use full curve filtered
    worst_d6 = _worst_daily(curve6, float(curve6["equity"].iloc[0] - curve6["pnl_usd"].iloc[0]) if len(curve6) else start_eq)

    end_eq = float(curve["equity"].iloc[-1]) if len(curve) else start_eq
    months = float((meta.get("meta") or {}).get("months") or 12.0)
    monthly_12 = (end_eq / start_eq) ** (1.0 / months) - 1.0
    base_end = float((base_meta.get("meta") or {}).get("ending_equity") or base_start)
    base_monthly_12 = (base_end / base_start) ** (1.0 / months) - 1.0

    ex6 = ex[ex["exit_ts"] >= LAST6]
    bex6 = base_ex[base_ex["exit_ts"] >= LAST6]
    if len(ex6):
        monthly_6 = (float(ex6["equity_after"].iloc[-1]) / float(ex6["equity_before"].iloc[0])) ** (
            1.0 / 6.0
        ) - 1.0
    else:
        monthly_6 = 0.0
    if len(bex6):
        base_monthly_6 = (
            float(bex6["equity_after"].iloc[-1]) / float(bex6["equity_before"].iloc[0])
        ) ** (1.0 / 6.0) - 1.0
    else:
        base_monthly_6 = 0.0

    gate_pf = s6["pf"] >= b6["pf"] - 1e-9
    gate_exp = s6["exp"] >= b6["exp"] - 1e-9
    gate_dd = (
        worst_d < DAILY_DD_CAP
        and worst_d6 < DAILY_DD_CAP
        and max_dd < MAX_DD_CAP
        and max_dd6 < MAX_DD_CAP
    )
    gate_lift = (s12["pnl_usd"] > b12["pnl_usd"]) or (monthly_6 > base_monthly_6)
    passed = gate_pf and gate_exp and gate_dd and gate_lift

    # Veto attribution
    full = pd.read_parquet(BT / run_id / "trades.parquet") if (BT / run_id / "trades.parquet").exists() else None
    pwin_vetoes = 0
    if full is not None:
        v = full[full["decision"] == "VETOED"]
        pwin_vetoes = int(
            v["veto_reasons"].astype(str).str.contains("pwin_veto", na=False).sum()
        )

    return {
        "run_id": run_id,
        "baseline": baseline_id,
        "n": s12["n"],
        "n_base": b12["n"],
        "pwin_vetoes": pwin_vetoes,
        "full_12m": {"run": s12, "base": b12},
        "last_6m": {"run": s6, "base": b6},
        "monthly_12m": monthly_12,
        "monthly_12m_base": base_monthly_12,
        "monthly_6m": monthly_6,
        "monthly_6m_base": base_monthly_6,
        "max_dd_12m": max_dd,
        "max_dd_6m": max_dd6,
        "worst_daily_12m": worst_d,
        "worst_daily_6m": worst_d6,
        "end_equity": end_eq,
        "gates": {
            "last6m_pf": gate_pf,
            "last6m_exp": gate_exp,
            "dd_caps": gate_dd,
            "pnl_or_monthly_lift": gate_lift,
            "PASS": passed,
        },
    }


def _print(rep: dict) -> None:
    g = rep["gates"]
    r12, b12 = rep["full_12m"]["run"], rep["full_12m"]["base"]
    r6, b6 = rep["last_6m"]["run"], rep["last_6m"]["base"]
    print(f"\n=== P0 {rep['run_id']} vs {rep['baseline']} ===")
    print(f"n={rep['n']} (base={rep['n_base']})  pwin_vetoes={rep['pwin_vetoes']}")
    print(
        f"12m  PF={r12['pf']:.3f}/{b12['pf']:.3f}  exp={r12['exp']:.4f}/{b12['exp']:.4f}  "
        f"pnl=${r12['pnl_usd']:.0f}/${b12['pnl_usd']:.0f}"
    )
    print(
        f"L6m  PF={r6['pf']:.3f}/{b6['pf']:.3f}  exp={r6['exp']:.4f}/{b6['exp']:.4f}  "
        f"pnl=${r6['pnl_usd']:.0f}/${b6['pnl_usd']:.0f}"
    )
    print(
        f"monthly  12m={rep['monthly_12m']:.2%}/{rep['monthly_12m_base']:.2%}  "
        f"L6m={rep['monthly_6m']:.2%}/{rep['monthly_6m_base']:.2%}"
    )
    print(
        f"DD  max={rep['max_dd_12m']:.2%}/{rep['max_dd_6m']:.2%}  "
        f"day={rep['worst_daily_12m']:.2%}/{rep['worst_daily_6m']:.2%}"
    )
    print("GATES:", {k: ("PASS" if v else "FAIL") for k, v in g.items()})
    if g["PASS"]:
        print("\n>>> KEEP P0 — set PWIN_ENFORCE=True")
    else:
        print("\n>>> REVERT P0 — restore prior allowlist, leave PWIN_ENFORCE=False")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id", nargs="?", default="bt-12m-book-p0-meta")
    ap.add_argument("--baseline", default=BASELINE)
    args = ap.parse_args(argv)
    rep = analyze(args.run_id, args.baseline)
    _print(rep)
    out = BT / "_p0_meta_gate_report.json"
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}")
    return 0 if rep["gates"]["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
