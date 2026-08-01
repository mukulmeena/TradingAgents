#!/usr/bin/env python3
"""Iterative meta-model training until SOLID criteria or max iters.

Feedback loop (plan): each failed iter adjusts params for the next run.
Logs every attempt to live/models/meta_iter_log.jsonl.

SOLID:
  mean OOF AUC >= 0.55
  mean OOF uplift_r >= 0
  n_folds >= 5

Usage:
  python scripts/iterate_meta_train.py --run bt-24m-book-labels --end-before 2025-07-22
  python scripts/iterate_meta_train.py --run bt-12m-book-risk065 --end-before 2026-01-22 --max-iters 8
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.live.config import MODELS_DIR  # noqa: E402
from tradingagents.ml.trainer import walk_forward_train  # noqa: E402

SOLID_AUC = 0.55
SOLID_UPLIFT = 0.0
SOLID_FOLDS = 5


def _is_solid(meta: dict[str, Any]) -> bool:
    auc = meta.get("mean_auc")
    uplift = meta.get("mean_uplift_r")
    folds = int(meta.get("n_folds") or 0)
    if auc is None:
        return False
    if uplift is None:
        uplift = -1.0
    return (
        float(auc) >= SOLID_AUC
        and float(uplift) >= SOLID_UPLIFT
        and folds >= SOLID_FOLDS
    )


def _next_params(prev: dict[str, Any], meta: dict[str, Any], iter_i: int) -> dict[str, Any]:
    """Map training symptoms → next hyperparams."""
    nxt = deepcopy(prev)
    auc = float(meta.get("mean_auc") or 0.0)
    uplift = float(meta.get("mean_uplift_r") or -1.0)
    auc_std = float(meta.get("auc_std") or 0.0)
    n_rows = int(meta.get("n_rows") or 0)
    err = str(meta.get("error") or "")
    reason: list[str] = []

    # Fold / sample failures first
    if "No walk-forward folds" in err or n_rows > 0 and auc == 0.0 and meta.get("n_folds") == 0:
        td = int(prev.get("train_days", 90))
        if td > 60:
            nxt["train_days"] = 60
            nxt["test_days"] = 7
            nxt["step_days"] = 7
            nxt["executed_only"] = False
            nxt["strategy_filter"] = None
            reason.append("no folds → WF 60/7/7 + all resolved")
        elif td > 45:
            nxt["train_days"] = 45
            nxt["test_days"] = 7
            nxt["step_days"] = 7
            reason.append("no folds → WF 45/7/7")
        else:
            nxt["train_days"] = 30
            nxt["test_days"] = 7
            nxt["step_days"] = 7
            nxt["min_rows"] = 40
            reason.append("no folds → WF 30/7/7")
        nxt["_feedback"] = "; ".join(reason)
        return nxt

    if auc < 0.52:
        if prev.get("train_days", 90) < 120 and int(prev.get("train_days", 90)) >= 60:
            # Prefer longer window only when we already have folds
            nxt["train_days"] = max(int(prev.get("train_days", 90)), 90)
            if int(prev.get("train_days", 90)) == 90:
                nxt["train_days"] = 120
                nxt["test_days"] = 14
                nxt["step_days"] = 14
                reason.append("auc<0.52 → train_days=120")
            else:
                nxt["C"] = 0.5
                reason.append("auc<0.52 → C=0.5")
        elif not prev.get("executed_only"):
            nxt["executed_only"] = True
            nxt["train_days"] = min(int(prev.get("train_days", 90)), 60)
            nxt["test_days"] = 7
            nxt["step_days"] = 7
            reason.append("auc<0.52 → executed_only + WF 60/7/7")
        elif prev.get("strategy_filter") is None:
            nxt["strategy_filter"] = "breakout"
            nxt["executed_only"] = False
            nxt["train_days"] = 60
            nxt["test_days"] = 7
            nxt["step_days"] = 7
            nxt["min_rows"] = 40
            reason.append("auc<0.52 → strategy_filter=breakout WF60")
        elif prev.get("strategy_filter") == "breakout":
            nxt["strategy_filter"] = "range_mean_reversion"
            nxt["train_days"] = 60
            nxt["test_days"] = 7
            nxt["step_days"] = 7
            reason.append("auc<0.52 → strategy_filter=MR WF60")
        else:
            nxt["strategy_filter"] = None
            nxt["executed_only"] = False
            nxt["C"] = 0.5
            nxt["compare_gbm"] = True
            nxt["train_days"] = 60
            nxt["test_days"] = 7
            nxt["step_days"] = 7
            reason.append("auc<0.52 → reset all-resolved C=0.5")
    elif auc < SOLID_AUC:
        if float(prev.get("C", 1.0)) > 0.5:
            nxt["C"] = 0.5
            reason.append("0.52<=auc<0.55 → C=0.5")
        elif float(prev.get("C", 1.0)) > 0.3:
            nxt["C"] = 0.3
            reason.append("0.52<=auc<0.55 → C=0.3")
        elif prev.get("strategy_filter") is None:
            nxt["strategy_filter"] = "breakout"
            nxt["deploy_model"] = "gbm"
            nxt["executed_only"] = False
            nxt["train_days"] = 60
            nxt["test_days"] = 7
            nxt["step_days"] = 7
            nxt["min_rows"] = 40
            reason.append("0.52<=auc<0.55 → breakout-only GBM")
        elif prev.get("strategy_filter") == "breakout" and prev.get("deploy_model") != "gbm":
            nxt["deploy_model"] = "gbm"
            reason.append("0.52<=auc<0.55 → force GBM deploy")
        elif prev.get("executed_only") is False:
            nxt["executed_only"] = True
            nxt["deploy_model"] = "gbm"
            reason.append("0.52<=auc<0.55 → executed_only GBM")
        else:
            nxt["strategy_filter"] = "range_mean_reversion"
            nxt["deploy_model"] = "gbm"
            nxt["executed_only"] = False
            reason.append("0.52<=auc<0.55 → MR-only GBM")
    elif uplift < SOLID_UPLIFT:
        nxt["executed_only"] = True
        nxt["C"] = min(float(prev.get("C", 1.0)), 0.5)
        nxt["train_days"] = min(int(prev.get("train_days", 90)), 60)
        nxt["test_days"] = 7
        nxt["step_days"] = 7
        reason.append("uplift<0 → executed_only + WF60")
    elif auc_std > 0.12:
        nxt["train_days"] = 60
        nxt["test_days"] = 7
        nxt["step_days"] = 7
        reason.append("fold instability → 60/7/7")
    elif n_rows < 200:
        nxt["use_allowlist"] = False
        nxt["executed_only"] = False
        reason.append("n_rows<200 → all pairs + shadow")
    else:
        nxt["compare_gbm"] = True
        nxt["deploy_model"] = "gbm"
        nxt["C"] = 0.3
        nxt["train_days"] = 60
        nxt["test_days"] = 7
        nxt["step_days"] = 7
        reason.append(f"iter={iter_i} marginal → deploy GBM WF60")

    nxt["_feedback"] = "; ".join(reason) if reason else "no change"
    return nxt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Iterate meta training until SOLID")
    ap.add_argument("--run", required=True, help="Label backtest run_id or path")
    ap.add_argument(
        "--end-before",
        default=None,
        help="Keep labels with ts < this (Year-1 cutoff, e.g. 2025-07-22)",
    )
    ap.add_argument("--max-iters", type=int, default=12)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=MODELS_DIR / "meta_iter",
        help="Artifact root for iterative runs",
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    out_root: Path = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = MODELS_DIR / "meta_iter_log.jsonl"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    params: dict[str, Any] = {
        "train_days": 60,
        "test_days": 7,
        "step_days": 7,
        "C": 1.0,
        "use_allowlist": False,  # locked book pairs from the label run
        "executed_only": False,
        "strategy_filter": None,
        "compare_gbm": True,
        "deploy_model": "auto",
        "min_rows": 50,
        "end_before": args.end_before,
        "_feedback": "seed WF 60/7/7 auto-model",
    }

    best: dict[str, Any] | None = None
    solid_hit = False

    for i in range(1, int(args.max_iters) + 1):
        print(f"\n=== META ITER {i}/{args.max_iters} ===")
        print(f"params: {json.dumps({k: v for k, v in params.items() if not k.startswith('_')})}")
        print(f"feedback_in: {params.get('_feedback')}")
        try:
            result = walk_forward_train(
                run=args.run,
                include_live=False,
                train_days=int(params["train_days"]),
                test_days=int(params["test_days"]),
                step_days=int(params["step_days"]),
                compare_gbm=bool(params.get("compare_gbm")),
                out_root=out_root,
                use_allowlist=bool(params.get("use_allowlist")),
                C=float(params.get("C", 1.0)),
                end_before=params.get("end_before"),
                executed_only=bool(params.get("executed_only")),
                strategy_filter=params.get("strategy_filter"),
                min_rows=int(params.get("min_rows", 50)),
                deploy_model=str(params.get("deploy_model", "auto")),
            )
        except Exception as exc:  # noqa: BLE001
            logging.exception("iter %d failed", i)
            rec = {
                "iter": i,
                "ok": False,
                "error": str(exc),
                "params": params,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            params = _next_params(
                params,
                {
                    "mean_auc": 0.0,
                    "mean_uplift_r": -1.0,
                    "n_folds": 0,
                    "n_rows": 0,
                    "error": str(exc),
                },
                i,
            )
            continue

        meta = result["metadata"]
        auc = meta.get("mean_auc")
        uplift = meta.get("mean_uplift_r")
        gbm = (meta.get("gbm_comparison") or {}).get("mean_auc")
        print(
            f"result: n={meta.get('n_rows')} folds={meta.get('n_folds')} "
            f"auc={auc} uplift={uplift} thr={meta.get('recommended_threshold')} "
            f"gbm_auc={gbm} dir={result['model_dir']}"
        )

        rec = {
            "iter": i,
            "ok": True,
            "params": {k: v for k, v in params.items()},
            "mean_auc": auc,
            "mean_uplift_r": uplift,
            "auc_std": meta.get("auc_std"),
            "n_rows": meta.get("n_rows"),
            "n_folds": meta.get("n_folds"),
            "recommended_threshold": meta.get("recommended_threshold"),
            "gbm_mean_auc": gbm,
            "model_dir": result["model_dir"],
            "solid": _is_solid(meta),
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

        if best is None or float(auc or 0) > float(best.get("mean_auc") or 0):
            best = rec
            (MODELS_DIR / "latest-y1-best.txt").write_text(
                Path(result["model_dir"]).name, encoding="utf-8"
            )
            # also copy pointer relative to out_root name
            (out_root / "best.txt").write_text(
                Path(result["model_dir"]).name, encoding="utf-8"
            )

        if _is_solid(meta):
            solid_hit = True
            (MODELS_DIR / "latest-y1.txt").write_text(
                Path(result["model_dir"]).name, encoding="utf-8"
            )
            print(f"\n>>> SOLID at iter {i}: {result['model_dir']}")
            break

        params = _next_params(params, meta, i)

    summary = {
        "solid": solid_hit,
        "best": best,
        "log": str(log_path),
    }
    (out_root / "iter_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print("\n=== ITER SUMMARY ===")
    print(json.dumps(summary, indent=2, default=str))
    if not solid_hit:
        print(
            "\n>>> SOLID not reached — best kept at latest-y1-best.txt; "
            "M3 soft BT deferred unless you override."
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
