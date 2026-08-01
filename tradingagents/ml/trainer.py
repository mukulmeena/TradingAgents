"""Walk-forward trainer for the Phase 4 meta-model."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tradingagents.live.config import (
    MODELS_DIR,
    PWIN_MULT_HIGH,
    PWIN_MULT_LOW,
    PWIN_MULT_MID,
    PWIN_SIZE_HIGH,
    PWIN_SIZE_LOW,
    PWIN_THRESHOLD,
)
from tradingagents.ml.dataset import Dataset, build_dataset

logger = logging.getLogger(__name__)


def _build_pipeline(*, C: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


def _fold_indices(
    timestamps: np.ndarray,
    *,
    train_days: int = 90,
    test_days: int = 14,
    step_days: int = 14,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pure time-based folds — never shuffle."""
    ts = timestamps.astype("datetime64[ns]")
    if len(ts) == 0:
        return []
    t_min = ts.min()
    t_max = ts.max()
    train_td = np.timedelta64(train_days, "D")
    test_td = np.timedelta64(test_days, "D")
    step_td = np.timedelta64(step_days, "D")

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    # Sparse curated books (~0.3–0.5 trades/day) can't hit 80/20 in a 90d
    # window; scale floors with sample size while keeping a usable minimum.
    min_train = 80 if len(ts) >= 400 else max(30, min(80, len(ts) // 4))
    min_test = 20 if len(ts) >= 400 else max(10, min(20, len(ts) // 12))
    # First test window starts after enough train history
    test_start = t_min + train_td
    while test_start + test_td <= t_max + np.timedelta64(1, "D"):
        train_end = test_start
        train_start = train_end - train_td
        test_end = test_start + test_td
        train_mask = (ts >= train_start) & (ts < train_end)
        test_mask = (ts >= test_start) & (ts < test_end)
        tr = np.where(train_mask)[0]
        te = np.where(test_mask)[0]
        if len(tr) >= min_train and len(te) >= min_test:
            folds.append((tr, te))
        test_start = test_start + step_td
    return folds


def _expectancy_at_threshold(
    y: np.ndarray, pnl: np.ndarray, proba: np.ndarray, threshold: float
) -> dict[str, float]:
    take = proba >= threshold
    n = int(take.sum())
    if n == 0:
        return {"n": 0, "win_rate": 0.0, "expectancy_r": 0.0, "total_r": 0.0}
    subset_pnl = pnl[take]
    subset_y = y[take]
    return {
        "n": n,
        "win_rate": float(subset_y.mean()),
        "expectancy_r": float(subset_pnl.mean()),
        "total_r": float(subset_pnl.sum()),
    }


def _pick_threshold(
    y: np.ndarray, pnl: np.ndarray, proba: np.ndarray
) -> tuple[float, dict[str, Any]]:
    """Choose threshold maximizing expectancy×log(n) with a usable sample size."""
    baseline = {
        "n": int(len(y)),
        "win_rate": float(y.mean()),
        "expectancy_r": float(pnl.mean()),
        "total_r": float(pnl.sum()),
    }
    min_n = max(50, int(0.01 * len(y)))  # at least 1% of OOF rows (or 50)
    best_t = 0.45
    best_score = -1e18
    curve: list[dict[str, Any]] = []
    for t in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        stats = _expectancy_at_threshold(y, pnl, proba, t)
        stats["threshold"] = t
        curve.append(stats)
        if stats["n"] < min_n:
            continue
        # Require non-worse expectancy than taking everything
        if stats["expectancy_r"] < baseline["expectancy_r"]:
            continue
        score = stats["expectancy_r"] * np.log1p(stats["n"])
        if score > best_score:
            best_score = score
            best_t = t
    # Fallback: if nothing cleared the bar, pick best expectancy among n>=30
    if best_score < -1e17:
        for stats in curve:
            if stats["n"] < 30:
                continue
            score = stats["expectancy_r"] * np.log1p(stats["n"])
            if score > best_score:
                best_score = score
                best_t = float(stats["threshold"])
    return float(best_t), {"baseline": baseline, "curve": curve, "min_n": min_n}


def walk_forward_train(
    *,
    run: str | Path | None = None,
    include_live: bool = False,
    train_days: int = 90,
    test_days: int = 14,
    step_days: int = 14,
    compare_gbm: bool = False,
    out_root: Path | None = None,
    use_allowlist: bool = True,
    C: float = 1.0,
    end_before: str | None = None,
    executed_only: bool = False,
    strategy_filter: str | None = None,
    min_rows: int = 50,
    deploy_model: str = "logistic",
) -> dict[str, Any]:
    """Train + calibrate meta-model; write versioned artifact.

    ``deploy_model``: ``logistic`` | ``gbm`` | ``auto`` (pick higher OOF AUC).
    """
    from tradingagents.live.config import META_TRAIN_ALLOWLIST as _DEFAULT_AL

    al = _DEFAULT_AL if use_allowlist else None
    ds = build_dataset(
        run=run,
        include_live=include_live,
        allowlist=al,
        end_before=end_before,
        executed_only=executed_only,
        strategy_filter=strategy_filter,
        min_rows=min_rows,
    )
    folds = _fold_indices(
        ds.timestamps, train_days=train_days, test_days=test_days, step_days=step_days
    )
    if not folds:
        raise RuntimeError(
            f"No walk-forward folds produced (n={ds.n_rows}). "
            "Need longer history or smaller train/test windows."
        )

    oof_proba = np.full(ds.n_rows, np.nan)
    fold_reports: list[dict[str, Any]] = []
    C = float(C)

    for i, (tr, te) in enumerate(folds):
        pipe = _build_pipeline(C=C)
        pipe.fit(ds.X[tr], ds.y[tr])
        # Calibrate on a held-out tail of the train window (sklearn 1.6+: FrozenEstimator)
        cal_cut = max(1, int(len(tr) * 0.8))
        fit_idx, cal_idx = tr[:cal_cut], tr[cal_cut:]
        if len(cal_idx) < 20:
            proba = pipe.predict_proba(ds.X[te])[:, 1]
        else:
            try:
                from sklearn.frozen import FrozenEstimator

                base = _build_pipeline(C=C)
                base.fit(ds.X[fit_idx], ds.y[fit_idx])
                calibrated = CalibratedClassifierCV(
                    FrozenEstimator(base), method="isotonic"
                )
                calibrated.fit(ds.X[cal_idx], ds.y[cal_idx])
                proba = calibrated.predict_proba(ds.X[te])[:, 1]
            except Exception:  # noqa: BLE001 — fall back to uncalibrated
                logger.warning("fold %d calibration failed — using raw proba", i)
                proba = pipe.predict_proba(ds.X[te])[:, 1]

        oof_proba[te] = proba
        y_te, pnl_te = ds.y[te], ds.pnl_r[te]
        try:
            auc = float(roc_auc_score(y_te, proba))
        except ValueError:
            auc = float("nan")
        brier = float(brier_score_loss(y_te, proba))
        base_exp = float(pnl_te.mean())
        gated = _expectancy_at_threshold(y_te, pnl_te, proba, PWIN_THRESHOLD)
        fold_reports.append(
            {
                "fold": i,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "auc": round(auc, 4) if auc == auc else None,
                "brier": round(brier, 4),
                "baseline_expectancy_r": round(base_exp, 4),
                "gated_at_0.55": gated,
                "uplift_r": round(gated["expectancy_r"] - base_exp, 4)
                if gated["n"]
                else None,
                "train_start": str(ds.timestamps[tr[0]]),
                "train_end": str(ds.timestamps[tr[-1]]),
                "test_start": str(ds.timestamps[te[0]]),
                "test_end": str(ds.timestamps[te[-1]]),
            }
        )

    # OOF-based threshold selection
    valid = ~np.isnan(oof_proba)
    recommended, threshold_report = _pick_threshold(
        ds.y[valid], ds.pnl_r[valid], oof_proba[valid]
    )

    # Aggregate fold metrics (logistic OOF)
    aucs = [f["auc"] for f in fold_reports if f["auc"] is not None]
    briers = [f["brier"] for f in fold_reports]
    uplifts = [f["uplift_r"] for f in fold_reports if f["uplift_r"] is not None]
    mean_auc_log = float(np.mean(aucs)) if aucs else 0.0

    gbm_report = None
    mean_auc_gbm = None
    if compare_gbm or deploy_model in {"gbm", "auto"}:
        gbm_report = _compare_gbm(ds, folds)
        mean_auc_gbm = gbm_report.get("mean_auc")

    chosen = str(deploy_model or "logistic").lower()
    if chosen == "auto":
        chosen = (
            "gbm"
            if mean_auc_gbm is not None and float(mean_auc_gbm) > mean_auc_log + 0.01
            else "logistic"
        )

    if chosen == "gbm":
        from sklearn.ensemble import GradientBoostingClassifier

        final_base = GradientBoostingClassifier(random_state=42)
        final = CalibratedClassifierCV(final_base, method="isotonic", cv=3)
        final.fit(ds.X, ds.y)
        model_type = "CalibratedClassifierCV(GradientBoostingClassifier, isotonic)"
        mean_auc_deployed = float(mean_auc_gbm) if mean_auc_gbm is not None else mean_auc_log
    else:
        final_base = _build_pipeline(C=C)
        final = CalibratedClassifierCV(final_base, method="isotonic", cv=3)
        final.fit(ds.X, ds.y)
        model_type = "CalibratedClassifierCV(LogisticRegression, isotonic)"
        mean_auc_deployed = mean_auc_log

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_root = Path(out_root) if out_root is not None else MODELS_DIR
    model_dir = out_root / f"meta-{stamp}"
    # Avoid collisions when iters finish in the same second.
    if model_dir.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        model_dir = out_root / f"meta-{stamp}"
    model_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(final, model_dir / "model.pkl")

    metadata: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_type": model_type,
        "deploy_model": chosen,
        "feature_spec": ds.spec.to_dict(),
        "dataset": ds.meta,
        "n_rows": ds.n_rows,
        "n_folds": len(fold_reports),
        "fold_reports": fold_reports,
        "mean_auc": round(mean_auc_deployed, 4),
        "mean_auc_logistic": round(mean_auc_log, 4) if aucs else None,
        "mean_brier": round(float(np.mean(briers)), 4) if briers else None,
        "mean_uplift_r": round(float(np.mean(uplifts)), 4) if uplifts else None,
        "auc_std": round(float(np.std(aucs)), 4) if len(aucs) > 1 else None,
        "recommended_threshold": recommended,
        "threshold_report": threshold_report,
        "train_days": train_days,
        "test_days": test_days,
        "step_days": step_days,
        "C": C,
        "end_before": end_before,
        "executed_only": executed_only,
        "strategy_filter": strategy_filter,
        "use_allowlist": use_allowlist,
        "pwin_size_low": PWIN_SIZE_LOW,
        "pwin_size_high": PWIN_SIZE_HIGH,
        "pwin_mult_low": PWIN_MULT_LOW,
        "pwin_mult_mid": PWIN_MULT_MID,
        "pwin_mult_high": PWIN_MULT_HIGH,
        "gbm_comparison": gbm_report,
        "label_note": (
            "y = 1[pnl_r > 0]. Shadow (triple-barrier) and executed (trail/partial) "
            "labels mixed — decision is NOT a feature."
        ),
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    (out_root / "latest.txt").write_text(model_dir.name, encoding="utf-8")

    return {
        "model_dir": str(model_dir),
        "metadata": metadata,
        "n_folds": len(fold_reports),
        "recommended_threshold": recommended,
    }


def _compare_gbm(ds: Dataset, folds: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Report-only GradientBoosting comparison (not deployed)."""
    try:
        from sklearn.ensemble import GradientBoostingClassifier
    except ImportError:
        return {"error": "GradientBoostingClassifier unavailable"}

    aucs: list[float] = []
    for tr, te in folds:
        clf = GradientBoostingClassifier(random_state=42)
        clf.fit(ds.X[tr], ds.y[tr])
        proba = clf.predict_proba(ds.X[te])[:, 1]
        try:
            aucs.append(float(roc_auc_score(ds.y[te], proba)))
        except ValueError:
            continue
    return {
        "model": "GradientBoostingClassifier",
        "n_folds": len(aucs),
        "mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "note": "report-only — deployment stays logistic until GBM wins consistently",
    }
