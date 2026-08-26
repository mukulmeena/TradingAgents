"""Market Context Service — refresh HTF context only on 1h/4h/1d closes."""

from __future__ import annotations

import logging
from typing import Any

from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.events import CandleCloseEvent
from tradingagents.quant.data import aggregate_ohlcv
from tradingagents.quant.features.engine import FeatureEngine
from tradingagents.quant.market_context.pipeline import MarketContextPipeline
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.types import Timeframe

logger = logging.getLogger(__name__)

_CONTEXT_TFS = frozenset({Timeframe.H1, Timeframe.H4, Timeframe.D1})


class MarketContextService:
    def __init__(
        self,
        assets: dict[str, AssetRuntime],
        params: ParameterManager | None = None,
        feature_engine: FeatureEngine | None = None,
    ):
        self.assets = assets
        self.params = params or ParameterManager()
        self.features = feature_engine or FeatureEngine()
        self.pipeline = MarketContextPipeline(feature_engine=self.features)

    def on_candle_close(self, event: CandleCloseEvent) -> None:
        if event.timeframe not in _CONTEXT_TFS:
            return
        runtime = self.assets.get(event.asset.upper())
        if runtime is None:
            return
        self.refresh(runtime, force_tf=event.timeframe)

    def refresh(self, runtime: AssetRuntime, *, force_tf: Timeframe | None = None) -> None:
        with runtime.lock:
            if runtime.bars_5m is None or runtime.bars_5m.empty:
                logger.warning("No 5m bars for context refresh: %s", runtime.asset)
                return
            params = self.params.load(runtime.asset_class, symbol=runtime.asset)
            frames = {
                Timeframe.M5: runtime.bars_5m,
                Timeframe.M15: aggregate_ohlcv(runtime.bars_5m, Timeframe.M15),
                Timeframe.H1: aggregate_ohlcv(runtime.bars_5m, Timeframe.H1),
                Timeframe.H4: aggregate_ohlcv(runtime.bars_5m, Timeframe.H4),
                Timeframe.D1: aggregate_ohlcv(runtime.bars_5m, Timeframe.D1),
            }
            # Compute features for context TFs (and keep 15m warm)
            features_by_tf = {}
            for tf, bars in frames.items():
                snap = self.features.compute(bars, tf, params)
                features_by_tf[tf] = snap
                runtime.set_features(tf, snap)

            # Use per-asset cache, not the global singleton
            self.pipeline.cache = runtime.market_context_cache
            ctx = self.pipeline.build(
                runtime.asset,
                frames,
                features_by_tf,
                params,
                force_refresh=True,
            )
            stamp = event_ts(force_tf, runtime)
            extras: dict[str, Any] = dict(ctx.extras)
            extras["refreshed_on"] = force_tf.value if force_tf else "manual"
            ctx.extras = extras
            ctx.last_updated = stamp or ctx.last_updated
            runtime.set_context(ctx)
            logger.debug(
                "Market context updated %s on %s: bias=%s "
                "4h=%s/%+.0f 1h=%s/%+.0f score=%.1f",
                runtime.asset,
                force_tf.value if force_tf else "?",
                ctx.daily_bias.value,
                ctx.regime_4h.value,
                ctx.trend_direction_4h,
                ctx.trend_1h.value,
                ctx.trend_direction_1h,
                ctx.market_context_score,
            )


def event_ts(force_tf: Timeframe | None, runtime: AssetRuntime) -> str:
    if force_tf is not None:
        return runtime.last_candle_times.get(force_tf.value, "")
    return runtime.last_candle_times.get(Timeframe.D1.value, "")
