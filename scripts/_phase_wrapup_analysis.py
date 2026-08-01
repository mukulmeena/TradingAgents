"""One-off: phase wrap-up analysis — DD comparison, MFE capture, decay."""
import pandas as pd
from pathlib import Path

BT = Path("tradingagents/live/backtest")
LAST6 = pd.Timestamp("2026-01-22", tz="UTC")


def load(rid):
    df = pd.read_parquet(BT / rid / "trades.parquet")
    ex = df[(df.decision == "EXECUTED") & df.pnl_r.notna()].copy()
    ex["exit_ts"] = pd.to_datetime(ex.exit_ts, utc=True)
    return ex


def dd(ex, start=10000.0):
    eq = start
    rows = []
    for _, r in ex.sort_values("exit_ts").iterrows():
        eq += float(r.pnl_usd)
        rows.append((r.exit_ts, eq))
    c = pd.DataFrame(rows, columns=["t", "equity"])
    peak = c["equity"].cummax()
    mdd = float(((peak - c["equity"]) / peak).max())
    c["d"] = c["t"].dt.floor("D")
    worst = 0.0
    prev = start
    for _, g in c.groupby("d"):
        worst = max(worst, max(0, (prev - g["equity"].min()) / prev))
        prev = float(g["equity"].iloc[-1])
    return mdd, worst


for rid in ["bt-12m-exp-lift-v1e", "bt-12m-book-sui", "bt-12m-book-heat2"]:
    ex = load(rid)
    m, w = dd(ex)
    h1 = ex[ex.exit_ts < LAST6]
    h2 = ex[ex.exit_ts >= LAST6]
    print(
        f"{rid}: pnl={ex.pnl_usd.sum():7.0f} maxDD={m:.2%} dailyDD={w:.2%} | "
        f"H2-25 R={h1.pnl_r.sum():6.1f} (n={len(h1)})  H1-26 R={h2.pnl_r.sum():5.1f} (n={len(h2)})"
    )

ex = load("bt-12m-book-heat2")
ex["mfe_r"] = pd.to_numeric(ex.mfe_r, errors="coerce")
w = ex[ex.pnl_r > 0]
l = ex[ex.pnl_r <= 0]
print()
print("heat2 avg win R", round(w.pnl_r.mean(), 3), "avg loss R", round(l.pnl_r.mean(), 3))
cap = (w.pnl_r / w.mfe_r.replace(0, float("nan"))).mean()
print("winners: mean MFE", round(w.mfe_r.mean(), 2), "captured frac", round(cap, 2))
print(
    "losers : mean MFE", round(l.mfe_r.mean(), 2),
    "| MFE>=0.5R:", int((l.mfe_r >= 0.5).sum()), "of", len(l),
    "| MFE>=1R:", int((l.mfe_r >= 1.0).sum()),
)
print("losers with MFE>=1R lost R total:", round(l[l.mfe_r >= 1.0].pnl_r.sum(), 1))
print()
print(ex.groupby("outcome").pnl_r.agg(["count", "sum", "mean"]).round(2).to_string())
print()
# hypothetical: risk 0.65 linear scaling of v1e-book DD
for rid in ["bt-12m-book-sui", "bt-12m-book-heat2"]:
    ex = load(rid)
    m, w = dd(ex)
    for mult in (1.3, 1.5):
        print(f"{rid} at risk {0.5*mult:.2f}: est pnl ~{ex.pnl_usd.sum()*mult:6.0f}  est dailyDD ~{w*mult:.2%}  est maxDD ~{m*mult:.2%}")
