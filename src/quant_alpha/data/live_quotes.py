"""Live quote adapter supporting Zerodha Kite, Alpaca Data API, and Yahoo v8 real-time fallback."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterable, Tuple


def _fetch_zerodha_quotes(tickers: list[str]) -> Dict[str, Dict[str, object]]:
    api_key = os.getenv("ZERODHA_API_KEY", "").strip()
    token = os.getenv("ZERODHA_ACCESS_TOKEN", "").strip()
    if not api_key or not token:
        return {}

    nse_map: Dict[str, str] = {}
    for t in tickers:
        tu = t.upper()
        if tu.endswith(".NS"):
            nse_map[f"NSE:{tu[:-3]}"] = t
        elif tu.endswith(".BO"):
            nse_map[f"BSE:{tu[:-3]}"] = t
    if not nse_map:
        return {}

    qs = "&".join(f"i={urllib.parse.quote(k)}" for k in list(nse_map.keys())[:40])
    req = urllib.request.Request(
        f"https://api.kite.trade/quote?{qs}",
        headers={"X-Kite-Version": "3", "Authorization": f"token {api_key}:{token}"},
    )
    out: Dict[str, Dict[str, object]] = {}
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for k, v in (payload.get("data") or {}).items():
            orig = nse_map.get(k)
            if not orig:
                continue
            ltp = float(v.get("last_price") or 0.0)
            ohlc = v.get("ohlc") or {}
            prev_c = float(ohlc.get("close") or ltp)
            if ltp > 0:
                out[orig] = {"price": ltp, "prev_close": prev_c, "source": "zerodha_kite"}
    except Exception:
        return {}
    return out


def _fetch_alpaca_quotes(tickers: list[str]) -> Dict[str, Dict[str, object]]:
    key = os.getenv("ALPACA_API_KEY", "").strip()
    sec = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if not key or not sec:
        return {}

    us_syms = [t for t in tickers if "." not in t and not t.startswith("^") and "-" not in t and "=" not in t]
    if not us_syms:
        return {}

    qs = urllib.parse.quote(",".join(us_syms[:40]))
    req = urllib.request.Request(
        f"https://data.alpaca.markets/v2/stocks/snapshots?symbols={qs}",
        headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec},
    )
    out: Dict[str, Dict[str, object]] = {}
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for sym, snap in payload.items():
            trade = snap.get("latestTrade") or {}
            prev_bar = snap.get("prevDailyBar") or {}
            ltp = float(trade.get("p") or 0.0)
            prev_c = float(prev_bar.get("c") or ltp)
            if ltp > 0:
                out[sym] = {"price": ltp, "prev_close": prev_c, "source": "alpaca_data"}
    except Exception:
        return {}
    return out


def _fetch_yahoo_v8_quote(ticker: str) -> Tuple[str, Dict[str, object] | None]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?range=2d&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        meta = (data.get("chart", {}).get("result") or [{}])[0].get("meta", {})
        ltp = float(meta.get("regularMarketPrice") or 0.0)
        prev_c = float(meta.get("chartPreviousClose") or meta.get("previousClose") or ltp)
        if ltp > 0:
            return ticker, {"price": ltp, "prev_close": prev_c, "source": "yahoo_v8_live"}
    except Exception:
        pass
    return ticker, None


def fetch_live_quotes(tickers: Iterable[str], max_workers: int = 8) -> Dict[str, Dict[str, object]]:
    """Fetch live quotes prioritizing broker APIs (Zerodha/Alpaca) with fast Yahoo v8 fallback."""
    t_list = list(dict.fromkeys(str(t).strip() for t in tickers if str(t).strip()))
    if not t_list:
        return {}

    quotes: Dict[str, Dict[str, object]] = {}
    quotes.update(_fetch_zerodha_quotes(t_list))
    quotes.update(_fetch_alpaca_quotes([t for t in t_list if t not in quotes]))

    remaining = [t for t in t_list if t not in quotes]
    if remaining:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(remaining))) as pool:
            futs = [pool.submit(_fetch_yahoo_v8_quote, t) for t in remaining]
            for fut in as_completed(futs):
                t, q = fut.result()
                if q is not None:
                    quotes[t] = q
    return quotes
