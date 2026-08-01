"""Meta-model load + microsecond P(win) inference (no pandas on hot path)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from tradingagents.live.config import MODELS_DIR
from tradingagents.ml.dataset import FeatureSpec, vectorize_row
from tradingagents.quant.types import FeatureSnapshot

logger = logging.getLogger(__name__)


def resolve_model_dir(path: str | Path | None = None) -> Path | None:
    """Resolve ``latest``, a stamp dir name, or an absolute path under MODELS_DIR."""
    if path is None or str(path).strip().lower() in {"", "latest"}:
        pointer = MODELS_DIR / "latest.txt"
        if not pointer.exists():
            # fall back to newest meta-* dir
            if not MODELS_DIR.exists():
                return None
            dirs = sorted(
                [p for p in MODELS_DIR.iterdir() if p.is_dir() and p.name.startswith("meta-")],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            return dirs[0] if dirs else None
        target = pointer.read_text(encoding="utf-8").strip()
        resolved = Path(target)
        if not resolved.is_absolute():
            resolved = MODELS_DIR / target
        return resolved if resolved.exists() else None

    p = Path(path)
    if p.exists():
        return p
    candidate = MODELS_DIR / str(path)
    return candidate if candidate.exists() else None


class MetaModel:
    """Calibrated classifier wrapper for live / backtest inference."""

    def __init__(
        self,
        pipeline: Any,
        spec: FeatureSpec,
        *,
        threshold: float = 0.55,
        metadata: dict[str, Any] | None = None,
        path: Path | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.spec = spec
        self.threshold = float(threshold)
        self.metadata = dict(metadata or {})
        self.path = path

    @classmethod
    def load(cls, path: str | Path | None = "latest") -> MetaModel:
        model_dir = resolve_model_dir(path)
        if model_dir is None:
            raise FileNotFoundError(f"Meta-model not found for path={path!r}")
        pipe_path = model_dir / "model.pkl"
        meta_path = model_dir / "metadata.json"
        if not pipe_path.exists():
            raise FileNotFoundError(f"model.pkl missing in {model_dir}")
        pipeline = joblib.load(pipe_path)
        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        spec = FeatureSpec.from_dict(meta["feature_spec"])
        threshold = float(meta.get("recommended_threshold", 0.55))
        return cls(pipeline, spec, threshold=threshold, metadata=meta, path=model_dir)

    def predict_p_win(
        self,
        features: dict[str, float] | FeatureSnapshot,
        *,
        strategy: str,
        regime: str,
        side: str,
        symbol: str,
        quality_score: float = 0.0,
        rr: float = 0.0,
        ts: Any | None = None,
    ) -> float:
        feats = features.values if isinstance(features, FeatureSnapshot) else dict(features or {})
        # Inject orthogonal time features when the trained spec expects them.
        if "utc_hour" in self.spec.numeric_keys or "utc_dow" in self.spec.numeric_keys:
            from datetime import datetime, timezone

            if ts is None:
                t = datetime.now(timezone.utc)
            elif hasattr(ts, "to_pydatetime"):
                t = ts.to_pydatetime()
            else:
                t = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts))
            if t.tzinfo is not None:
                t = t.astimezone(timezone.utc)
            feats = dict(feats)
            feats.setdefault("utc_hour", float(t.hour))
            feats.setdefault("utc_dow", float(t.weekday()))
        vec = vectorize_row(
            features=feats,
            strategy=strategy,
            regime=regime,
            side=side,
            symbol=symbol,
            quality_score=quality_score,
            rr=rr,
            spec=self.spec,
        ).reshape(1, -1)
        try:
            proba = self.pipeline.predict_proba(vec)[0, 1]
        except Exception:  # noqa: BLE001
            logger.exception("MetaModel predict_proba failed — returning 0.5")
            return 0.5
        return float(np.clip(proba, 0.0, 1.0))

    def size_multiplier(self, p_win: float) -> float:
        """Tiered confidence mult from config thresholds stored in metadata or defaults."""
        from tradingagents.live.config import (
            PWIN_MULT_HIGH,
            PWIN_MULT_LOW,
            PWIN_MULT_MID,
            PWIN_SIZE_HIGH,
            PWIN_SIZE_LOW,
        )

        low = float(self.metadata.get("pwin_size_low", PWIN_SIZE_LOW))
        high = float(self.metadata.get("pwin_size_high", PWIN_SIZE_HIGH))
        if p_win < low:
            return float(self.metadata.get("pwin_mult_low", PWIN_MULT_LOW))
        if p_win >= high:
            return float(self.metadata.get("pwin_mult_high", PWIN_MULT_HIGH))
        return float(self.metadata.get("pwin_mult_mid", PWIN_MULT_MID))
