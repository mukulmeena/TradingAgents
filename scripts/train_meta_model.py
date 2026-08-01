#!/usr/bin/env python3
"""Train Phase 4 meta-model on cached backtest trades (walk-forward).

Usage:
    python scripts/train_meta_model.py
    python scripts/train_meta_model.py --run bt-20260715-220811
    python scripts/train_meta_model.py --include-live --compare-gbm
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.live.config import BACKTEST_ROOT, MODELS_DIR  # noqa: E402
from tradingagents.ml.dataset import latest_backtest_run  # noqa: E402
from tradingagents.ml.trainer import walk_forward_train  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train meta-model on backtest trades")
    p.add_argument(
        "--run",
        help="Backtest run_id or path (default: latest under live/backtest/)",
    )
    p.add_argument(
        "--include-live",
        action="store_true",
        help="Also append resolved rows from the live ledger",
    )
    p.add_argument("--train-days", type=int, default=90)
    p.add_argument("--test-days", type=int, default=14)
    p.add_argument("--step-days", type=int, default=14)
    p.add_argument(
        "--compare-gbm",
        action="store_true",
        help="Also report GradientBoosting AUC (not deployed)",
    )
    p.add_argument(
        "--all-pairs",
        action="store_true",
        help="Disable META_TRAIN_ALLOWLIST (train on all symbol×strategy)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=MODELS_DIR,
        help=f"Artifact root (default: {MODELS_DIR})",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    run = args.run
    if run is None:
        latest = latest_backtest_run(BACKTEST_ROOT)
        if latest is None:
            print(
                f"ERROR: no backtest runs under {BACKTEST_ROOT}. "
                "Run scripts/backtest_walkforward.py first.",
                file=sys.stderr,
            )
            return 2
        run = latest
        print(f"Using latest backtest: {run}")

    try:
        result = walk_forward_train(
            run=run,
            include_live=args.include_live,
            train_days=args.train_days,
            test_days=args.test_days,
            step_days=args.step_days,
            compare_gbm=args.compare_gbm,
            out_root=args.out_dir,
            use_allowlist=not args.all_pairs,
        )
    except Exception as exc:  # noqa: BLE001
        logging.exception("training failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    meta = result["metadata"]
    print("\n=== Meta-model training report ===")
    print(f"rows={meta['n_rows']}  folds={meta['n_folds']}  "
          f"win_rate={meta['dataset'].get('win_rate')}")
    print(f"mean_auc={meta.get('mean_auc')}  mean_brier={meta.get('mean_brier')}  "
          f"mean_uplift_r={meta.get('mean_uplift_r')}")
    print(f"recommended_threshold={result['recommended_threshold']}")
    print("\nPer-fold:")
    for fr in meta["fold_reports"]:
        print(
            f"  fold {fr['fold']}: n_test={fr['n_test']} auc={fr['auc']} "
            f"brier={fr['brier']} base_exp={fr['baseline_expectancy_r']} "
            f"gated={fr['gated_at_0.55']} uplift={fr['uplift_r']}"
        )
    if meta.get("gbm_comparison"):
        print(f"\nGBM comparison: {json.dumps(meta['gbm_comparison'])}")
    print(f"\nwrote: {result['model_dir']}")
    print(f"latest -> {args.out_dir / 'latest.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
