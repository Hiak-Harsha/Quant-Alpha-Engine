"""Market-specific adapters for India (NSE/BSE) and US (NYSE/NASDAQ) trading rules, sessions, and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import pandas as pd

from quant_alpha.config import is_asia_india_ticker, is_crypto_ticker


@dataclass(frozen=True)
class InstrumentSpec:
    """Canonical instrument metadata across India, US, and global/crypto markets."""

    ticker: str
    market: str       # INDIA | US | CRYPTO | GLOBAL
    exchange: str     # NSE | BSE | NYSE_NASDAQ | CRYPTO | GLOBAL
    currency: str     # INR | USD
    currency_symbol: str
    timezone: str
    long_only_cash: bool


@dataclass(frozen=True)
class MarketAdapter:
    """Market-level session, calendar, currency, and trading-rule adapter."""

    market_id: str
    display_name: str
    currency: str
    currency_symbol: str
    timezone: str
    open_hour: int
    open_minute: int
    close_hour: int
    close_minute: int
    trading_days_per_year: int = 252
    fixed_holidays_mm_dd: Tuple[str, ...] = ()

    def session_status(self, now_utc: pd.Timestamp | None = None) -> Dict[str, object]:
        """Return current market session status in the exchange's local timezone."""
        ts_utc = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.tz_localize("UTC")
        local_ts = ts_utc.tz_convert(self.timezone)
        is_weekday = local_ts.day_of_week < 5
        mm_dd = local_ts.strftime("%m-%d")
        is_holiday = mm_dd in self.fixed_holidays_mm_dd
        after_open = (local_ts.hour > self.open_hour) or (
            local_ts.hour == self.open_hour and local_ts.minute >= self.open_minute
        )
        before_close = (local_ts.hour < self.close_hour) or (
            local_ts.hour == self.close_hour and local_ts.minute <= self.close_minute
        )
        is_open = bool(is_weekday and not is_holiday and after_open and before_close)
        label = (
            f"{self.market_id} OPEN ({self.open_hour:02d}:{self.open_minute:02d}-{self.close_hour:02d}:{self.close_minute:02d})"
            if is_open
            else f"{self.market_id} HOLIDAY" if is_holiday else f"{self.market_id} CLOSED"
        )
        return {
            "market": self.market_id,
            "local_time": local_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "timezone": self.timezone,
            "currency": self.currency,
            "currency_symbol": self.currency_symbol,
            "is_open": is_open,
            "is_holiday": is_holiday,
            "status_label": label,
        }


INDIA_MARKET = MarketAdapter(
    market_id="INDIA",
    display_name="India (NSE / BSE)",
    currency="INR",
    currency_symbol="₹",
    timezone="Asia/Kolkata",
    open_hour=9,
    open_minute=15,
    close_hour=15,
    close_minute=30,
    trading_days_per_year=252,
    fixed_holidays_mm_dd=("01-26", "08-15", "10-02", "12-25"),
)

US_MARKET = MarketAdapter(
    market_id="US",
    display_name="United States (NYSE / NASDAQ)",
    currency="USD",
    currency_symbol="$",
    timezone="America/New_York",
    open_hour=9,
    open_minute=30,
    close_hour=16,
    close_minute=0,
    trading_days_per_year=252,
    fixed_holidays_mm_dd=("01-01", "07-04", "12-25"),
)


def get_market_adapter(market_id: str) -> MarketAdapter:
    """Return the MarketAdapter for 'INDIA' or 'US' (defaults to INDIA)."""
    return US_MARKET if market_id.strip().upper() in {"US", "USA", "NYSE", "NASDAQ"} else INDIA_MARKET


def classify_instrument(ticker: str) -> InstrumentSpec:
    """Resolve canonical market, exchange, currency, timezone, and cash constraints for a ticker."""
    up = ticker.strip().upper()
    if is_crypto_ticker(up):
        return InstrumentSpec(
            ticker=up,
            market="CRYPTO",
            exchange="CRYPTO_SPOT",
            currency="USD",
            currency_symbol="$",
            timezone="UTC",
            long_only_cash=False,
        )
    if up.endswith(".NS") or up in {"^NSEI", "^NSEBANK", "^CNXIT", "^INDIAVIX"}:
        return InstrumentSpec(
            ticker=up,
            market="INDIA",
            exchange="NSE",
            currency="INR",
            currency_symbol="₹",
            timezone="Asia/Kolkata",
            long_only_cash=True,
        )
    if up.endswith(".BO"):
        return InstrumentSpec(
            ticker=up,
            market="INDIA",
            exchange="BSE",
            currency="INR",
            currency_symbol="₹",
            timezone="Asia/Kolkata",
            long_only_cash=True,
        )
    if is_asia_india_ticker(up) or up == "INDA":
        return InstrumentSpec(
            ticker=up,
            market="US" if up == "INDA" else "INDIA",
            exchange="NYSE_ARCA" if up == "INDA" else "NSE",
            currency="USD" if up == "INDA" else "INR",
            currency_symbol="$" if up == "INDA" else "₹",
            timezone="America/New_York" if up == "INDA" else "Asia/Kolkata",
            long_only_cash=True,
        )
    if up.endswith("=F") or up.endswith("=X"):
        return InstrumentSpec(
            ticker=up,
            market="GLOBAL",
            exchange="GLOBAL_MACRO",
            currency="USD",
            currency_symbol="$",
            timezone="UTC",
            long_only_cash=False,
        )
    return InstrumentSpec(
        ticker=up,
        market="US",
        exchange="NYSE_NASDAQ",
        currency="USD",
        currency_symbol="$",
        timezone="America/New_York",
        long_only_cash=False,
    )
