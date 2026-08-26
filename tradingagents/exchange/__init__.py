"""Exchange adapters — fee/slippage models, Binance testnet, Lighter, MT5 CFD."""

from tradingagents.exchange.base import (
    ExchangeAdapter,
    FeeModel,
    OrderResult,
    fee_model_for_profile,
)

__all__ = [
    "ExchangeAdapter",
    "FeeModel",
    "OrderResult",
    "fee_model_for_profile",
    "MT5ExchangeAdapter",
    "to_mt5_symbol",
]


def __getattr__(name: str):
    if name in ("MT5ExchangeAdapter", "to_mt5_symbol"):
        from tradingagents.exchange.mt5 import MT5ExchangeAdapter, to_mt5_symbol

        if name == "MT5ExchangeAdapter":
            return MT5ExchangeAdapter
        return to_mt5_symbol
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
