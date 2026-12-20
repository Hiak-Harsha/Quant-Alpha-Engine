"""Multi-source verified live quote consensus (Groww, NSE India, Yahoo Finance, Binance)."""

from __future__ import annotations

import statistics
from typing import Any, Dict, List

import requests

from quant_alpha.data.broker_feed import fetch_groww_l2_microstructure
from quant_alpha.data.live_quotes import fetch_live_quotes

_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}


def _fetch_nse_equity_ltp(ticker: str, timeout: int = 5) -> float:
    t = ticker.upper()
    if not t.endswith(".NS") or t.startswith("^"):
        return 0.0
    symbol = t[:-3]
    try:
        sess = requests.Session()
        sess.get("https://www.nseindia.com", headers=_BROWSER_HEADERS, timeout=timeout)
        url = f"https://www.nseindia.com/api/quote-equity?symbol={symbol}"
        resp = sess.get(url, headers={**_BROWSER_HEADERS, "Referer": f"https://www.nseindia.com/get-quotes/equity?symbol={symbol}"}, timeout=timeout)
        if resp.status_code != 200:
            return 0.0
        data = resp.json()
        px = float((data.get("priceInfo") or {}).get("lastPrice") or 0.0)
        return px if px > 0 else 0.0
    except Exception:
        return 0.0


def _fetch_crypto_binance_ltp(ticker: str, timeout: int = 5) -> float:
    t = ticker.upper()
    pair_map = {"BTC-USD": "BTCUSDT", "ETH-USD": "ETHUSDT", "SOL-USD": "SOLUSDT"}
    pair = pair_map.get(t)
    if not pair:
        return 0.0
    try:
        resp = requests.get(f"https://api.binance.com/api/v3/ticker/price?symbol={pair}", timeout=timeout)
        if resp.status_code != 200:
            return 0.0
        px = float(resp.json().get("price") or 0.0)
        return px if px > 0 else 0.0
    except Exception:
        return 0.0


def fetch_multi_source_quote_consensus(ticker: str) -> Dict[str, Any]:
    """Cross-verify live price across Groww L2, NSE India, Yahoo Finance, and Binance."""
    sym = str(ticker or "").strip().upper()
    sources: Dict[str, float] = {}
    errors: Dict[str, str] = {}

    # 1. Groww live L2 (NSE/BSE)
    if sym.endswith(".NS") or sym.endswith(".BO"):
        try:
            gq = fetch_groww_l2_microstructure(sym)
            if gq.get("connected") and float(gq.get("last_price") or 0.0) > 0:
                sources["groww_l2"] = round(float(gq["last_price"]), 4)
            elif gq.get("error"):
                errors["groww_l2"] = str(gq["error"])[:100]
        except Exception as exc:
            errors["groww_l2"] = str(exc)[:100]

    # 2. NSE India public equity API
    if sym.endswith(".NS") and not sym.startswith("^"):
        nse_px = _fetch_nse_equity_ltp(sym)
        if nse_px > 0:
            sources["nse_india"] = round(nse_px, 4)

    # 3. Binance public spot API for crypto
    if sym.endswith("-USD"):
        bin_px = _fetch_crypto_binance_ltp(sym)
        if bin_px > 0:
            sources["binance"] = round(bin_px, 4)

    # 4. Yahoo Finance fallback / cross-check
    try:
        yq = fetch_live_quotes([sym])
        y_info = yq.get(sym) if isinstance(yq, dict) else None
        y_px = float((y_info or {}).get("price") or 0.0) if isinstance(y_info, dict) else 0.0
        if y_px > 0:
            sources["yahoo_finance"] = round(y_px, 4)
    except Exception as exc:
        errors["yahoo_finance"] = str(exc)[:100]

    prices: List[float] = list(sources.values())
    if not prices:
        return {
            "ticker": sym,
            "consensus_price": 0.0,
            "sources_used": [],
            "source_prices": {},
            "source_spread_bps": 0.0,
            "verified": False,
            "errors": errors,
        }

    med = float(statistics.median(prices))
    spread_bps = ((max(prices) - min(prices)) / med * 10000.0) if (len(prices) >= 2 and med > 0) else 0.0
    return {
        "ticker": sym,
        "consensus_price": round(med, 4),
        "sources_used": list(sources.keys()),
        "source_prices": sources,
        "source_spread_bps": round(spread_bps, 2),
        "verified": len(sources) >= 2 and spread_bps <= 50.0,
        "errors": errors,
    }
