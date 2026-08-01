#!/usr/bin/env python3
"""Phase 5 tuning analysis: per-symbol expectancy vs quality-score buckets,
cost drag per trade, and suggested reject_below overrides."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main(run_id: str) -> None:
    run = ROOT / "tradingagents" / "live" / "backtest" / run_id
    df = pd.read_csv(run / "trades.csv")
    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    print(f"run={run_id} executed={len(ex)}")

    # Cost drag: stop distance in bps of price vs round-trip friction
    ex["stop_bps"] = (ex["entry"] - ex["stop_loss"]).abs() / ex["entry"] * 10_000
    print("\nStop distance (bps of price) by symbol:")
    print(ex.groupby("symbol")["stop_bps"].describe()[["mean", "50%", "min"]].round(1))

    ex["fees_r"] = ex["fees_usd"] / (
        (ex["entry"] - ex["stop_loss"]).abs() * ex["size"]
    ).replace(0, float("nan"))
    print("\nMean fee drag in R by symbol:")
    print(ex.groupby("symbol")["fees_r"].mean().round(3))

    # Expectancy by quality-score bucket per symbol (net USD basis)
    ex["score_bucket"] = pd.cut(
        ex["quality_score"], bins=[0, 63, 66, 69, 72, 75, 100], right=False
    )
    print("\nNet pnl_usd expectancy by symbol x score bucket:")
    piv = ex.pivot_table(
        index="symbol",
        columns="score_bucket",
        values="pnl_usd",
        aggfunc=["mean", "count"],
        observed=False,
    ).round(2)
    print(piv.to_string())

    print("\nNet pnl_r (slippage-adjusted, ex-fee) by symbol x bucket:")
    piv2 = ex.pivot_table(
        index="symbol",
        columns="score_bucket",
        values="pnl_r",
        aggfunc="mean",
        observed=False,
    ).round(3)
    print(piv2.to_string())

    total_fees = ex["fees_usd"].sum()
    print(f"\nTotals: pnl_usd={ex['pnl_usd'].sum():.2f} fees_usd={total_fees:.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bt-p5-3m-binance")
