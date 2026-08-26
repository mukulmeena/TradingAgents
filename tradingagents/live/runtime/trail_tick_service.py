"""Interval MT5 tick trail — manage open positions between M5 closes.

Daemon thread; no pandas. Polls mid price and calls
``PositionManagementService.manage(..., count_bar=False)``.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from tradingagents.live.config import PROP_TRAIL_TICK_SECONDS
from tradingagents.live.runtime.console import console

logger = logging.getLogger(__name__)


class TrailTickService:
    """Poll MT5 ticks and ratchet trail/breakeven without advancing bars_held."""

    def __init__(
        self,
        assets: dict[str, Any],
        position_service: Any,
        adapter: Any,
        *,
        interval_seconds: float = PROP_TRAIL_TICK_SECONDS,
    ) -> None:
        self.assets = assets
        self.position_service = position_service
        self.adapter = adapter
        self.interval_seconds = max(0.5, float(interval_seconds))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Last good mid per asset — used only for weekend flatten when ticks die.
        self._last_mid: dict[str, float] = {}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="trail-tick", daemon=True
        )
        self._thread.start()
        console(
            f"Trail tick poller ON interval={self.interval_seconds:.1f}s "
            "(count_bar=False)"
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self._tick_once()
            except Exception:  # noqa: BLE001
                logger.exception("trail tick failed")

    def _weekend_flat_now(self) -> bool:
        try:
            from tradingagents.ledger.prop_weekend import in_weekend_flat_window

            return bool(in_weekend_flat_window(None))
        except Exception:  # noqa: BLE001
            return False

    def _tick_once(self) -> None:
        weekend_flat = self._weekend_flat_now()
        for asset, runtime in self.assets.items():
            if not getattr(runtime, "positions", None):
                continue
            mid = None
            try:
                mid = self.adapter.fetch_tick_mid(asset)
            except Exception:  # noqa: BLE001
                logger.debug("fetch_tick_mid failed for %s", asset, exc_info=True)
            if mid is not None and mid > 0:
                self._last_mid[asset] = float(mid)
            elif weekend_flat:
                # Session dead after Friday close — still flatten on last mid.
                mid = self._last_mid.get(asset)
                if mid is None or mid <= 0:
                    continue
            else:
                continue
            # as_of=None → wall clock; covers Fri flatten between M5 closes.
            self.position_service.manage(runtime, float(mid), count_bar=False)
