#!/usr/bin/env python3
"""Offline Y2 meta screen: train on Y1 variants, score frozen model on Y2 labels.

Avoids a full backtest per iter. Promote only if Y2 AUC>=0.55 and soft-size
counterfactual PnL lift vs flat size on Y2 executed rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.live.config import MODELS_DIR  # noqa: E402
from tradingagents.ml.dataset import build_dataset  # noqa: E402
from tradingagents.ml.model import MetaModel  # noqa: E402
from tradingagents.ml.trainer import walk_forward_train  # noqa: E402

Y1_END = "2025-07-22"
SOLID_AUC = 0.55


def _score_y2(model_dir: Path, run: str) -> dict:
    ds = build_dataset(
        run=run,
        allowlist=None,
        end_before=None,
        executed_only=False,
        min_rows=50,
    )
    # Y2 = ts >= Y1_END
    cut = np.datetime64(Y1_END)
    mask = ds.timestamps >= cut
    if int(mask.sum()) < 30:
        return {"error": "too few Y2 rows", "n": int(mask.sum())}

    model = MetaModel.load(model_dir)
    # Re-vectorize with model spec by predicting via pipeline on aligned X —
    # training X layout may differ from model spec; use row-wise predict from parquet.
    df = pd.read_parquet(
        ROOT / "tradingagents" / "live" / "backtest" / run / "trades.parquet"
    )
    df = df[df["pnl_r"].notna()].copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None)
    y2 = df[df["ts"] >= pd.Timestamp(Y1_END)].copy()
    y2["pnl_r"] = pd.to_numeric(y2["pnl_r"], errors="coerce")

    probs = []
    for _, rec in y2.iterrows():
        feats = rec.get("features")
        if isinstance(feats, str):
            try:
                feats = json.loads(feats)
            except Exception:
                feats = {}
        elif not isinstance(feats, dict):
            feats = {}
        p = model.predict_p_win(
            feats,
            strategy=str(rec.get("strategy") or ""),
            regime=str(rec.get("regime") or ""),
            side=str(rec.get("side") or ""),
            symbol=str(rec.get("symbol") or ""),
            quality_score=float(rec.get("quality_score") or 0.0),
            rr=float(rec.get("rr") or 0.0),
            ts=rec["ts"],
        )
        probs.append(p)
    y2["p_win"] = probs
    y = (y2["pnl_r"] > 0).astype(float)
    try:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y, y2["p_win"]))
    except Exception:
        auc = float("nan")
    corr = float(np.corrcoef(y2["p_win"], y)[0, 1]) if len(y2) > 2 else 0.0

    # Soft-size counterfactual on EXECUTED Y2 only (Model A proxy: pnl_usd * mult)
    ex = y2[y2["decision"].astype(str).str.upper() == "EXECUTED"].copy()
    ex["pnl_usd"] = pd.to_numeric(ex.get("pnl_usd"), errors="coerce").fillna(0.0)
    base = float(ex["pnl_usd"].sum())
    soft = 0.0
    for _, r in ex.iterrows():
        soft += float(r["pnl_usd"]) * float(model.size_multiplier(float(r["p_win"])))
    return {
        "n_y2": int(len(y2)),
        "n_exec": int(len(ex)),
        "auc": round(auc, 4) if auc == auc else None,
        "corr": round(corr, 4),
        "mean_pwin_win": round(float(y2.loc[y2["pnl_r"] > 0, "p_win"].mean()), 4),
        "mean_pwin_loss": round(float(y2.loc[y2["pnl_r"] <= 0, "p_win"].mean()), 4),
        "pnl_flat_usd": round(base, 2),
        "pnl_soft_usd": round(soft, 2),
        "soft_lift_usd": round(soft - base, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bt-24m-book-labels")
    ap.add_argument("--max-iters", type=int, default=10)
    args = ap.parse_args()

    out = MODELS_DIR / "meta_iter"
    out.mkdir(parents=True, exist_ok=True)
    log_path = MODELS_DIR / "meta_y2_screen_log.jsonl"

    grid = [
        dict(deploy_model="gbm", train_days=60, test_days=7, step_days=7, C=0.5, executed_only=False, strategy_filter=None),
        dict(deploy_model="logistic", train_days=60, test_days=7, step_days=7, C=0.5, executed_only=False, strategy_filter=None),
        dict(deploy_model="gbm", train_days=60, test_days=7, step_days=7, C=1.0, executed_only=True, strategy_filter=None, min_rows=40),
        dict(deploy_model="gbm", train_days=60, test_days=7, step_days=7, C=1.0, executed_only=False, strategy_filter="breakout", min_rows=40),
        dict(deploy_model="gbm", train_days=90, test_days=14, step_days=14, C=0.3, executed_only=False, strategy_filter=None),
        dict(deploy_model="auto", train_days=45, test_days=7, step_days=7, C=0.5, executed_only=False, strategy_filter=None, min_rows=40),
        # no time features: pass via build only if we add flag — skip for now
    ]

    best = None
    for i, p in enumerate(grid[: args.max_iters], 1):
        print(f"\n=== Y2-SCREEN {i}/{len(grid)} {p}", flush=True)
        try:
            result = walk_forward_train(
                run=args.run,
                end_before=Y1_END,
                use_allowlist=False,
                compare_gbm=True,
                out_root=out,
                **p,
            )
        except Exception as exc:  # noqa: BLE001
            print("TRAIN FAIL", exc, flush=True)
            continue
        y1_auc = result["metadata"].get("mean_auc")
        y2 = _score_y2(Path(result["model_dir"]), args.run)
        print(f"  Y1_auc={y1_auc}  Y2={y2}", flush=True)
        rec = {
            "iter": i,
            "params": p,
            "y1_auc": y1_auc,
            "y1_uplift": result["metadata"].get("mean_uplift_r"),
            "model_dir": result["model_dir"],
            "y2": y2,
        }
        y2_auc = float(y2.get("auc") or 0)
        lift = float(y2.get("soft_lift_usd") or -1e9)
        solid = y2_auc >= SOLID_AUC and lift > 0
        rec["solid"] = solid
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        score = y2_auc + (0.01 if lift > 0 else 0)
        if best is None or score > best.get("_score", -1):
            best = {**rec, "_score": score}
            (MODELS_DIR / "latest-y1-best.txt").write_text(
                Path(result["model_dir"]).name, encoding="utf-8"
            )
        if solid:
            (MODELS_DIR / "latest-y1.txt").write_text(
                Path(result["model_dir"]).name, encoding="utf-8"
            )
            print(">>> SOLID on Y2 screen", result["model_dir"], flush=True)
            print(json.dumps(best, indent=2, default=str))
            return 0

    print("\n>>> No Y2-SOLID model. Best:", json.dumps(best, indent=2, default=str))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
