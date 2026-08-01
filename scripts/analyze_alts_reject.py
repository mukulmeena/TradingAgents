#!/usr/bin/env python3
"""Per-symbol score-bucket analysis for reject_below tuning."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALTS = ["SOL-USD", "XRP-USD", "BNB-USD", "DOGE-USD"]


def main(run_id: str) -> None:
    df = pd.read_csv(ROOT / "tradingagents/live/backtest" / run_id / "trades.csv")
    resolved = df[df["pnl_r"].notna()].copy()
    ex = resolved[resolved["decision"] == "EXECUTED"]
    print(f"run={run_id} executed={len(ex)} wr={(ex.pnl_r > 0).mean():.3f} exp={ex.pnl_r.mean():.3f}")
    print("\n=== EXECUTED by symbol ===")
    for s, g in ex.groupby("symbol"):
        print(
            f"{s}: n={len(g)} wr={(g.pnl_r > 0).mean():.3f} "
            f"exp={g.pnl_r.mean():.3f} tot={g.pnl_r.sum():.2f}"
        )

    bins = [0, 55, 58, 60, 63, 66, 69, 72, 75, 100]
    print("\n=== Score buckets (resolved; score_gate + executed) ===")
    for sym in ALTS + ["BTC-USD", "ETH-USD", "PAXG-USDT"]:
        part = resolved[resolved["symbol"] == sym].copy()
        if part.empty or "quality_score" not in part.columns:
            print(f"\n{sym}: no data")
            continue
        part["bucket"] = pd.cut(part["quality_score"], bins=bins, right=False)
        print(f"\n{sym} n={len(part)}")
        for b, g in part.groupby("bucket", observed=False):
            if len(g) == 0:
                continue
            exg = g[g["decision"] == "EXECUTED"]
            sg = g[g["veto_reasons"].astype(str).str.contains("score_gate", na=False)]
            print(
                f"  {b}: all n={len(g)} exp={g.pnl_r.mean():+.3f} | "
                f"score_gate n={len(sg)} exp={sg.pnl_r.mean() if len(sg) else float('nan'):+.3f} | "
                f"exec n={len(exg)} wr={(exg.pnl_r > 0).mean() if len(exg) else float('nan'):.2f} "
                f"exp={exg.pnl_r.mean() if len(exg) else float('nan'):+.3f}"
            )

    # Suggest threshold: lowest threshold where cumulative executed-like
    # (all trades at/above thr with positive mean and wr>=0.45) works
    print("\n=== Suggested reject_below (scan) ===")
    for sym in ALTS:
        part = resolved[
            (resolved["symbol"] == sym) & resolved["quality_score"].notna()
        ].copy()
        if part.empty:
            continue
        best = None
        for thr in range(55, 81):
            g = part[part["quality_score"] >= thr]
            if len(g) < 5:
                continue
            wr = (g.pnl_r > 0).mean()
            exp = g.pnl_r.mean()
            if exp > 0 and wr >= 0.45:
                best = (thr, len(g), wr, exp)
                break  # lowest thr that meets criteria (more trades)
        if best:
            thr, n, wr, exp = best
            print(f"{sym}: reject_below={thr} -> n={n} wr={wr:.3f} exp={exp:.3f}")
        else:
            # find best wr among thr with n>=5
            cands = []
            for thr in range(55, 81):
                g = part[part["quality_score"] >= thr]
                if len(g) < 3:
                    continue
                cands.append((thr, len(g), (g.pnl_r > 0).mean(), g.pnl_r.mean()))
            if cands:
                # maximize exp then wr
                cands.sort(key=lambda x: (x[3], x[2]), reverse=True)
                thr, n, wr, exp = cands[0]
                print(
                    f"{sym}: NO thr meets both; best exp thr={thr} "
                    f"n={n} wr={wr:.3f} exp={exp:.3f}"
                )
            else:
                print(f"{sym}: insufficient data")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bt-p5-3m-alts-v1")
