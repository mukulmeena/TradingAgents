"""Live runtime configuration (event-driven engine)."""

from __future__ import annotations

from pathlib import Path

LIVE_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = LIVE_ROOT / "reports"
JOURNALS_DIR = LIVE_ROOT / "journals"

# Default analysts kept only so TradingAgentsGraph can build its classic
# workflow object; hybrid mode never invokes that graph.
DEFAULT_ANALYSTS = ("market", "social", "news")

# Poll interval kept for CLI compatibility; live feed is Binance WebSocket
# (event-driven). Used only as a documentation default / future health-check.
DEFAULT_POLL_SECONDS = 15

# Background scheduler intervals (seconds)
NEWS_REFRESH_SECONDS = 900
ALT_DATA_REFRESH_SECONDS = 1800
REPORT_SECONDS = 3600

# Paper position defaults
DEFAULT_POSITION_SIZE = 1.0
TRAIL_ATR_MULTIPLIER = 1.0
PARTIAL_EXIT_RR = 1.0  # take partial when RR >= this
PARTIAL_EXIT_FRACTION = 0.5
MAX_HOLD_BARS_5M = 96  # time-based exit (~8h on 5m)

# ---------------------------------------------------------------------------
# Live trading universe — edit this to choose markets + symbols.
#
# Keys must match quant asset YAML names under tradingagents/quant/config/assets/
# (crypto | forex | gold | stocks | indices). Each symbol gets ParameterManager
# params = defaults.yaml merged with assets/{key}.yaml.
#
# Symbols must be Binance-mappable for the live WS feed (e.g. BTC-USDT → BTCUSDT).
# ---------------------------------------------------------------------------
LIVE_UNIVERSE: dict[str, list[str]] = {
    "crypto": [
        "BTC-USDT",
        "ETH-USDT",
        "BNB-USDT",
    ],
    "forex": [
        "EUR-USDT",
        "GBP-USDT",
    ],
    "gold": [
        "PAXG-USDT",
    ],
}

# Asset-class keys allowed (must have matching assets/*.yaml, or defaults only).
VALID_LIVE_ASSET_CLASSES: frozenset[str] = frozenset(
    {"crypto", "forex", "gold", "stocks", "indices"}
)


def expand_live_universe(
    universe: dict[str, list[str]] | None = None,
) -> list[tuple[str, str]]:
    """Flatten ``{asset_class: [tickers]}`` → ``[(ticker, asset_class), ...]``.

    Skips empty lists and unknown class keys. Preserves declaration order.
    """
    src = LIVE_UNIVERSE if universe is None else universe
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for asset_class, tickers in src.items():
        cls = str(asset_class).strip().lower()
        if cls not in VALID_LIVE_ASSET_CLASSES:
            continue
        if not tickers:
            continue
        for raw in tickers:
            ticker = str(raw).strip()
            if not ticker:
                continue
            key = ticker.upper()
            if key in seen:
                continue
            seen.add(key)
            pairs.append((ticker, cls))
    return pairs
