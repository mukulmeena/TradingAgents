"""Build a StructureSnapshot from MTF frames (15m clock, closed bars only).

Batch path replays closed M5 through IncrementalStructureEngine so research
and live share the same detectors (LS8 parity).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tradingagents.quant.structure.incremental import DEFAULT_M5_MAX, IncrementalStructureEngine
from tradingagents.quant.structure.types import StructureSnapshot
from tradingagents.quant.types import Timeframe


class StructureEngine:
    """Detectors only — does not emit trades.

    ``build`` is the offline batch adapter (pandas frames in, snapshot out).
    Live callers should persist ``IncrementalStructureEngine`` on the asset.
    """

    def build(
        self,
        frames: dict[Timeframe, pd.DataFrame],
        params: dict[str, Any] | None = None,
        *,
        incremental: IncrementalStructureEngine | None = None,
    ) -> StructureSnapshot:
        inc = incremental
        bars_5m = frames.get(Timeframe.M5)
        if inc is None:
            n = int(len(bars_5m)) if bars_5m is not None else DEFAULT_M5_MAX
            inc = IncrementalStructureEngine(m5_max=n)
            inc.bootstrap_rows(bars_5m)
        else:
            if bars_5m is not None and not bars_5m.empty:
                inc.ingest_row(bars_5m.iloc[-1])
        return inc.snapshot(params)
