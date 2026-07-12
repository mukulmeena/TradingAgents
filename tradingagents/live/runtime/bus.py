"""Simple threaded event bus — slow handlers cannot block the publisher."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from tradingagents.live.runtime.events import CandleCloseEvent, EventType
from tradingagents.quant.types import Timeframe

logger = logging.getLogger(__name__)

Handler = Callable[[Any], None]


class EventBus:
    """Pub/sub with optional timeframe filters for candle-close events."""

    def __init__(self, max_workers: int = 8):
        self._handlers: dict[EventType, list[tuple[Handler, frozenset[Timeframe] | None]]] = (
            defaultdict(list)
        )
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="live-bus")
        self._lock = threading.Lock()

    def subscribe(
        self,
        event_type: EventType,
        handler: Handler,
        *,
        timeframes: set[Timeframe] | frozenset[Timeframe] | None = None,
    ) -> None:
        tf_filter = frozenset(timeframes) if timeframes is not None else None
        with self._lock:
            self._handlers[event_type].append((handler, tf_filter))

    def publish(self, event: Any, *, sync: bool = False) -> None:
        event_type = getattr(event, "event_type", None)
        if event_type is None:
            return
        with self._lock:
            handlers = list(self._handlers.get(event_type, []))

        for handler, tf_filter in handlers:
            if isinstance(event, CandleCloseEvent) and tf_filter is not None:
                if event.timeframe not in tf_filter:
                    continue
            if sync:
                self._safe_call(handler, event)
            else:
                self._pool.submit(self._safe_call, handler, event)

    @staticmethod
    def _safe_call(handler: Handler, event: Any) -> None:
        try:
            handler(event)
        except Exception:  # noqa: BLE001 — isolate service failures
            logger.exception("Event handler failed: %s", getattr(handler, "__name__", handler))

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
