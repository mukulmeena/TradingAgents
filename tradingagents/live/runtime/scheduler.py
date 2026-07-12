"""Background scheduler — low-priority tasks off the trading path."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Callable

from tradingagents.live.config import (
    ALT_DATA_REFRESH_SECONDS,
    NEWS_REFRESH_SECONDS,
    REPORT_SECONDS,
)
from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.bg_data import (
    refresh_alt_data_bundle,
    refresh_sentiment_bundle,
)
from tradingagents.live.runtime.console import console
from tradingagents.live.runtime.persistence import write_continuous_status_snapshot

logger = logging.getLogger(__name__)


class BackgroundScheduler:
    """Independent timers for news/sentiment/alt-data/reports/WFO stubs."""

    def __init__(
        self,
        assets: dict[str, AssetRuntime],
        *,
        news_seconds: float = NEWS_REFRESH_SECONDS,
        alt_seconds: float = ALT_DATA_REFRESH_SECONDS,
        report_seconds: float = REPORT_SECONDS,
        report_callback: Callable[[dict[str, AssetRuntime]], None] | None = None,
    ):
        self.assets = assets
        self.news_seconds = news_seconds
        self.alt_seconds = alt_seconds
        self.report_seconds = report_seconds
        self.report_callback = report_callback or write_continuous_status_snapshot
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._stop.clear()
        specs = [
            ("bg-news", self.news_seconds, self._refresh_news),
            ("bg-alt", self.alt_seconds, self._refresh_alt_data),
            ("bg-report", self.report_seconds, self._generate_reports),
        ]
        for name, interval, fn in specs:
            t = threading.Thread(
                target=self._loop, args=(interval, fn), name=name, daemon=True
            )
            t.start()
            self._threads.append(t)
        # Immediate first refresh so signals have cache soon after start
        threading.Thread(target=self._bootstrap_caches, name="bg-bootstrap", daemon=True).start()
        logger.debug("BackgroundScheduler started")

    def _bootstrap_caches(self) -> None:
        try:
            self._refresh_news()
            self._refresh_alt_data()
        except Exception:  # noqa: BLE001
            logger.exception("Background bootstrap failed")

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2)
        self._threads.clear()
        logger.debug("BackgroundScheduler stopped")

    def _loop(self, interval: float, fn: Callable[[], None]) -> None:
        self._stop.wait(min(5.0, interval))
        while not self._stop.is_set():
            try:
                fn()
            except Exception:  # noqa: BLE001
                logger.exception("Background task failed: %s", fn.__name__)
            self._stop.wait(interval)

    def _refresh_news(self) -> None:
        stamp = datetime.now(timezone.utc).isoformat()
        for runtime in self.assets.values():
            try:
                bundle = refresh_sentiment_bundle(runtime.asset)
                bundle["refreshed_at"] = stamp
                with runtime.lock:
                    runtime.sentiment_cache = bundle
            except Exception:  # noqa: BLE001
                logger.exception("Sentiment refresh failed for %s", runtime.asset)
        console("Background: sentiment/news cache refreshed")

    def _refresh_alt_data(self) -> None:
        stamp = datetime.now(timezone.utc).isoformat()
        for runtime in self.assets.values():
            try:
                bundle = refresh_alt_data_bundle(
                    runtime.asset, asset_class=runtime.asset_class
                )
                bundle["refreshed_at"] = stamp
                with runtime.lock:
                    runtime.alt_data_cache = bundle
            except Exception:  # noqa: BLE001
                logger.exception("Alt-data refresh failed for %s", runtime.asset)
        console("Background: alt-data cache refreshed")

    def _generate_reports(self) -> None:
        if self.report_callback:
            self.report_callback(self.assets)
            return
        for runtime in self.assets.values():
            logger.debug(
                "Perf %s trades=%d wins=%d losses=%d pnl=%.4f open=%d",
                runtime.asset,
                runtime.stats.trades,
                runtime.stats.wins,
                runtime.stats.losses,
                runtime.stats.realized_pnl,
                len(runtime.positions),
            )

    def run_wfo_offline_hook(self) -> None:
        """Future: Walk-Forward Optimization must stay offline — never call live."""
        logger.info(
            "WFO offline hook invoked (no-op). Implement optimizer separately "
            "and approve params via ParameterManager."
        )
