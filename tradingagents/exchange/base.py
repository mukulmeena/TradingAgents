"""Exchange adapter protocol + fee/slippage model (Phase 5).

The FeeModel is used in two places:
- Backtest / paper: adjust fill prices by slippage and deduct fees from PnL.
- Live execution adapters: record realized slippage vs signal price.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd


@dataclass(frozen=True)
class FeeModel:
    """Per-venue trading friction. All rates in basis points of notional."""

    taker_bps: float = 0.0
    maker_bps: float = 0.0
    slippage_bps: float = 0.0
    name: str = "frictionless"

    def fill_price(self, price: float, *, side: str, is_entry: bool) -> float:
        """Adverse-fill price after slippage.

        LONG entry / SHORT exit are buys → pay up.
        SHORT entry / LONG exit are sells → receive less.
        """
        if self.slippage_bps <= 0:
            return float(price)
        slip = float(price) * self.slippage_bps / 10_000.0
        is_long = side.strip().lower() == "long"
        buying = is_long if is_entry else not is_long
        return float(price) + slip if buying else float(price) - slip

    def fee_usd(self, notional: float, *, maker: bool = False) -> float:
        bps = self.maker_bps if maker else self.taker_bps
        return abs(float(notional)) * bps / 10_000.0

    def round_trip_fee_usd(self, entry_notional: float, exit_notional: float) -> float:
        """Taker fee on both legs (paper positions always fill as taker)."""
        return self.fee_usd(entry_notional) + self.fee_usd(exit_notional)


# Venue friction profiles. Binance spot taker = 10bps (no BNB discount).
# Lighter charges zero trading fees; keep a small slippage floor for realism.
EXCHANGE_PROFILES: dict[str, FeeModel] = {
    "frictionless": FeeModel(name="frictionless"),
    "binance": FeeModel(taker_bps=10.0, maker_bps=10.0, slippage_bps=3.0, name="binance"),
    "binance-testnet": FeeModel(
        taker_bps=10.0, maker_bps=10.0, slippage_bps=3.0, name="binance-testnet"
    ),
    "lighter": FeeModel(taker_bps=0.0, maker_bps=0.0, slippage_bps=2.0, name="lighter"),
    # FundedNext XAUUSD.std (live 2026-08-03): spread 24pts ≈ 0.60 bps/leg;
    # metals commission 0.0016% of notional on open ≈ 1.6 bps once.
    # Model: slip per fill + taker/leg so 2*taker ≈ open-only commission.
    "mt5-cfd": FeeModel(
        taker_bps=0.8,
        maker_bps=0.8,
        slippage_bps=1.0,
        name="mt5-cfd",
    ),
}


def fee_model_for_profile(profile: str | None) -> FeeModel:
    if not profile:
        return EXCHANGE_PROFILES["frictionless"]
    key = profile.strip().lower()
    if key not in EXCHANGE_PROFILES:
        raise ValueError(
            f"Unknown exchange profile {profile!r}. "
            f"Options: {sorted(EXCHANGE_PROFILES)}"
        )
    return EXCHANGE_PROFILES[key]


@dataclass
class OrderResult:
    """Outcome of one order submission attempt (live adapters)."""

    ok: bool
    order_id: str = ""
    status: str = ""
    filled_qty: float = 0.0
    avg_price: float = 0.0
    latency_ms: float = 0.0
    retries: int = 0
    error: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class ExchangeAdapter(Protocol):
    """Minimal surface the engine needs from any execution venue."""

    name: str
    fee_model: FeeModel

    def fetch_klines_5m(self, symbol: str, *, limit: int = 1000) -> pd.DataFrame:
        """REST bootstrap of recent closed 5m bars."""
        ...

    def place_order(
        self,
        symbol: str,
        *,
        side: str,  # BUY | SELL
        quantity: float,
        order_type: str = "MARKET",
        stop_loss: float | None = None,
        take_profit: float | None = None,
    ) -> OrderResult:
        """Submit order. MT5/prop adapters may require stop_loss on opens."""
        ...

    def cancel_order(self, symbol: str, order_id: str) -> OrderResult:
        ...

    def get_balance(self) -> dict[str, float]:
        ...

    def get_positions(self) -> list[dict[str, Any]]:
        ...
