"""Market-specific adapters for India (NSE/BSE) and US (NYSE/NASDAQ) equities, ETFs, and indices."""

from quant_alpha.markets.adapter import (
    INDIA_MARKET,
    US_MARKET,
    InstrumentSpec,
    MarketAdapter,
    classify_instrument,
    get_market_adapter,
)

__all__ = [
    "INDIA_MARKET",
    "US_MARKET",
    "InstrumentSpec",
    "MarketAdapter",
    "classify_instrument",
    "get_market_adapter",
]
