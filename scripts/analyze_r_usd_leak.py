#!/usr/bin/env python3
"""Phase 0: reconcile R multiples vs USD PnL on a sandbox backtest run.

Explains capture vs two reference models:
  A) Naive risk-to-stop:  theory = pnl_r × equity_before × base_risk_pct
  B) Model A actual:      theory = pnl_r × |entry−stop| × size
     (= pnl_r × effective_risk_dollars)

Also attributes residual gaps to fees, soft-size multipliers, and reserved
notional (available-equity damping).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(run_id: str) -> tuple[pd.DataFrame, dict]:
    run = ROOT / "tradingagents" / "live" / "backtest" / run_id
    pq = run / "trades.parquet"
    csv = run / "trades.csv"
    if pq.exists():
        df = pd.read_parquet(pq)
    else:
        df = pd.read_csv(csv)
    meta = {}
    summary_path = run / "summary.json"
    if summary_path.exists():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
    return df, meta


def main(run_id: str) -> int:
    df, meta = _load(run_id)
    risk_pct = float(
        (meta.get("meta") or {}).get("base_risk_pct")
        or meta.get("base_risk_pct")
        or 0.5
    )
    start_eq = float(
        (meta.get("meta") or {}).get("starting_equity")
        or meta.get("starting_equity")
        or 10_000.0
    )
    end_eq = float(
        (meta.get("meta") or {}).get("ending_equity")
        or meta.get("ending_equity")
        or 0.0
    )

    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    ex = ex.sort_values("exit_ts" if "exit_ts" in ex.columns else "ts")
    print(f"run={run_id}  executed={len(ex)}  base_risk_pct={risk_pct}  "
          f"(Model A = {risk_pct:.0%} of available equity as notional)")
    print(f"equity: ${start_eq:,.2f} -> ${end_eq:,.2f}  "
          f"overall_pnl=${end_eq - start_eq:,.2f}")

    # --- Core columns ---
    ex["equity_before"] = pd.to_numeric(ex["equity_before"], errors="coerce")
    ex["pnl_r"] = pd.to_numeric(ex["pnl_r"], errors="coerce")
    ex["pnl_usd"] = pd.to_numeric(ex["pnl_usd"], errors="coerce")
    ex["fees_usd"] = pd.to_numeric(ex.get("fees_usd", 0), errors="coerce").fillna(0.0)
    ex["size"] = pd.to_numeric(ex["size"], errors="coerce")
    ex["entry"] = pd.to_numeric(ex["entry"], errors="coerce")
    ex["stop_loss"] = pd.to_numeric(ex["stop_loss"], errors="coerce")

    ex["stop_dist"] = (ex["entry"] - ex["stop_loss"]).abs()
    ex["stop_frac"] = ex["stop_dist"] / ex["entry"].replace(0, pd.NA)
    ex["notional"] = ex["size"].abs() * ex["entry"]
    ex["eff_risk_usd"] = ex["stop_dist"] * ex["size"].abs()  # 1R in dollars
    ex["eff_risk_pct_eq"] = ex["eff_risk_usd"] / ex["equity_before"]

    # Model A expected notional (ignore reserved for baseline)
    ex["model_a_notional"] = ex["equity_before"] * risk_pct
    ex["notional_vs_model_a"] = ex["notional"] / ex["model_a_notional"].replace(0, pd.NA)

    # Two theories
    ex["theory_naive"] = ex["pnl_r"] * ex["equity_before"] * risk_pct
    ex["theory_sized"] = ex["pnl_r"] * ex["eff_risk_usd"]  # pre-fee
    ex["pnl_usd_gross"] = ex["pnl_usd"] + ex["fees_usd"]

    ex["gap_naive"] = ex["pnl_usd"] - ex["theory_naive"]
    ex["gap_sized"] = ex["pnl_usd_gross"] - ex["theory_sized"]
    ex["capture_naive"] = ex["pnl_usd"] / ex["theory_naive"].replace(0, pd.NA)
    ex["capture_sized"] = ex["pnl_usd_gross"] / ex["theory_sized"].replace(0, pd.NA)

    total_r = float(ex["pnl_r"].sum())
    total_usd = float(ex["pnl_usd"].sum())
    total_fees = float(ex["fees_usd"].sum())
    theory_naive_sum = float(ex["theory_naive"].sum())
    theory_sized_sum = float(ex["theory_sized"].sum())

    print("\n=== AGGREGATE ===")
    print(f"total_r            = {total_r:.3f}")
    print(f"total pnl_usd      = ${total_usd:,.2f}  (fees=${total_fees:,.2f})")
    print(f"theory_naive       = ${theory_naive_sum:,.2f}  "
          f"(pnl_r × equity × {risk_pct})  "
          f"capture={total_usd / theory_naive_sum if theory_naive_sum else 0:.1%}")
    print(f"theory_sized       = ${theory_sized_sum:,.2f}  "
          f"(pnl_r * |entry-stop| * size)  "
          f"capture_gross={(total_usd + total_fees) / theory_sized_sum if theory_sized_sum else 0:.1%}")
    print(f"naive-actual gap   = ${theory_naive_sum - total_usd:,.2f}")
    print(f"sized-gross gap    = ${theory_sized_sum - (total_usd + total_fees):,.2f}")

    # False reading used in the plan draft: treat 0.50 as "0.5% risk-to-stop"
    false_pct = risk_pct / 100.0 if risk_pct >= 0.1 else risk_pct
    # If config stores 0.50 meaning 50%, the mistaken 0.5%-of-equity theory is:
    mistaken = float((ex["pnl_r"] * ex["equity_before"] * 0.005).sum())
    print(f"mistaken_0.5pct    = ${mistaken:,.2f}  "
          f"(if one misread 0.50 as 0.5% risk-to-stop)  "
          f"capture={total_usd / mistaken if mistaken else 0:.1%}")

    print("\n=== EFFECTIVE RISK (1R in $ / % of equity) ===")
    print(ex[["eff_risk_usd", "eff_risk_pct_eq", "stop_frac", "notional_vs_model_a"]]
          .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(4).to_string())

    print("\n=== BY SYMBOL ===")
    g = ex.groupby("symbol").agg(
        n=("pnl_r", "count"),
        tot_r=("pnl_r", "sum"),
        tot_usd=("pnl_usd", "sum"),
        mean_stop_frac=("stop_frac", "mean"),
        mean_eff_risk_pct=("eff_risk_pct_eq", "mean"),
        mean_notional_ratio=("notional_vs_model_a", "mean"),
        sum_theory_naive=("theory_naive", "sum"),
        sum_theory_sized=("theory_sized", "sum"),
        sum_fees=("fees_usd", "sum"),
    )
    g["capture_vs_naive"] = g["tot_usd"] / g["sum_theory_naive"]
    g["capture_vs_sized"] = (g["tot_usd"] + g["sum_fees"]) / g["sum_theory_sized"]
    print(g.round(3).to_string())

    print("\n=== BY STRATEGY ===")
    g2 = ex.groupby("strategy").agg(
        n=("pnl_r", "count"),
        tot_r=("pnl_r", "sum"),
        tot_usd=("pnl_usd", "sum"),
        mean_stop_frac=("stop_frac", "mean"),
        mean_eff_risk_pct=("eff_risk_pct_eq", "mean"),
        mean_notional_ratio=("notional_vs_model_a", "mean"),
    )
    print(g2.round(4).to_string())

    # Soft-size / reserved damping: notional << model_a_notional
    soft = ex[ex["notional_vs_model_a"] < 0.95]
    print(f"\n=== NOTIONAL DAMPING (notional < 95% of equity×risk_pct) ===")
    print(f"n={len(soft)}/{len(ex)} ({len(soft)/len(ex):.1%})")
    if len(soft):
        print(soft.groupby("strategy")["notional_vs_model_a"]
              .describe()[["count", "mean", "50%", "min"]].round(3).to_string())

    # Per-trade sized residual (should be ~0 if enrich_equity used size path)
    abs_gap = ex["gap_sized"].abs()
    print(f"\n=== SIZED RESIDUAL (|pnl_usd_gross - pnl_r*eff_risk|) ===")
    print(f"mean=${abs_gap.mean():.6f}  max=${abs_gap.max():.6f}  "
          f"n_gt_1cent={(abs_gap > 0.01).sum()}")

    # Attribution of naive gap
    # theory_naive = pnl_r × equity × risk_pct
    # theory_sized = pnl_r × equity × risk_pct × stop_frac × (notional/(equity×risk_pct))
    #              = theory_naive × stop_frac × notional_ratio
    # So factor = stop_frac × notional_ratio explains the structural gap.
    ex["struct_factor"] = ex["stop_frac"] * ex["notional_vs_model_a"]
    print("\n=== STRUCTURAL FACTOR (stop_frac × notional_ratio) ===")
    print("This is the expected capture of 'naive risk-to-stop' under Model A.")
    print(ex["struct_factor"].describe(percentiles=[0.1, 0.5, 0.9]).round(4).to_string())
    weighted = (ex["pnl_r"] * ex["equity_before"] * risk_pct * ex["struct_factor"]).sum()
    print(f"R-weighted structural theory = ${weighted:,.2f}  "
          f"(vs actual gross ${total_usd + total_fees:,.2f})")

    # Classification printout
    print("\n=== CLASSIFICATION ===")
    print(
        "1. CONCEPTUAL MISMATCH (not a bug): BASE_RISK_PCT is Model A notional\n"
        "   fraction (e.g. 0.50 = 50% of available equity), NOT risk-to-stop.\n"
        "   Effective 1R ≈ equity × risk_pct × stop_frac. Median stop_frac\n"
        f"   here = {ex['stop_frac'].median():.2%} → median 1R ≈ "
        f"{ex['eff_risk_pct_eq'].median():.2%} of equity."
    )
    print(
        "2. SAFETY CAP / soft-size: trades with notional_ratio < 1 come from\n"
        "   BREAKOUT_SOFT_SIZE_MULT / reserved_notional / insufficient equity.\n"
        f"   Affected {len(soft)}/{len(ex)} trades — KEEP (intentional)."
    )
    print(
        f"3. COST: fees_usd total ${total_fees:,.2f} "
        f"({total_fees / max(abs(total_usd), 1):.1%} of |pnl|). "
        f"lighter profile → near-zero; KEEP."
    )
    print(
        "4. BUG check: sized residual should be ~0 (pnl_usd built from size).\n"
        f"   max |gap| = ${abs_gap.max():.6f} → "
        + ("PASS (no bug)" if abs_gap.max() < 0.05 else "INVESTIGATE")
    )
    print(
        "\nRECOMMENDATION FOR PHASE 1 PROJECTIONS:\n"
        "  Do NOT multiply total_r × risk_pct × equity.\n"
        "  Use: expected_usd ≈ total_r × median(eff_risk_usd), or simply\n"
        "  scale observed pnl_usd linearly with risk_pct (Model A is linear\n"
        "  in risk_pct when reserved_notional≈0).\n"
        f"  Observed $/R = ${total_usd / total_r if total_r else 0:,.2f} "
        f"at risk_pct={risk_pct}."
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id", nargs="?", default="bt-12m-exp-lift-v1e")
    args = ap.parse_args()
    sys.exit(main(args.run_id))
