"""Live broker Level-2 order book & microstructure feature extractor (Groww Trade API v1)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Tuple


def _parse_indian_symbol(ticker: str) -> Tuple[str, str]:
    t = str(ticker or "").strip().upper()
    if t.endswith(".BO"):
        return "BSE", t[:-3]
    if t.endswith(".NS"):
        return "NSE", t[:-3]
    return "NSE", t


def compute_l2_book_metrics(
    bids: List[Dict[str, Any]],
    asks: List[Dict[str, Any]],
    ltp: float = 0.0,
) -> Dict[str, float]:
    """Compute Level-1/Level-5 Order Book Imbalance, spread bps, and micro-price from L2 depth."""
    b_list = [(float(b.get("price", 0.0) or 0.0), float(b.get("quantity", 0.0) or 0.0)) for b in (bids or []) if float(b.get("price", 0.0) or 0.0) > 0]
    a_list = [(float(a.get("price", 0.0) or 0.0), float(a.get("quantity", 0.0) or 0.0)) for a in (asks or []) if float(a.get("price", 0.0) or 0.0) > 0]

    best_bid, bid_q1 = b_list[0] if b_list else (0.0, 0.0)
    best_ask, ask_q1 = a_list[0] if a_list else (0.0, 0.0)

    mid = (best_bid + best_ask) / 2.0 if (best_bid > 0 and best_ask > 0) else float(ltp or 0.0)
    spread_bps = ((best_ask - best_bid) / mid * 10000.0) if (mid > 0 and best_bid > 0 and best_ask > 0) else 0.0

    q1_sum = bid_q1 + ask_q1
    obi_l1 = ((bid_q1 - ask_q1) / q1_sum) if q1_sum > 0 else 0.0
    micro_price = ((best_bid * ask_q1 + best_ask * bid_q1) / q1_sum) if (q1_sum > 0 and best_bid > 0 and best_ask > 0) else mid
    micro_price_dev_bps = ((micro_price - mid) / mid * 10000.0) if mid > 0 else 0.0

    bid_q5 = sum(q for _, q in b_list[:5])
    ask_q5 = sum(q for _, q in a_list[:5])
    q5_sum = bid_q5 + ask_q5
    obi_l5 = ((bid_q5 - ask_q5) / q5_sum) if q5_sum > 0 else 0.0

    return {
        "best_bid": round(best_bid, 4),
        "best_ask": round(best_ask, 4),
        "mid_price": round(mid, 4),
        "micro_price": round(micro_price, 4),
        "spread_bps": round(spread_bps, 2),
        "micro_price_dev_bps": round(micro_price_dev_bps, 2),
        "obi_l1": round(obi_l1, 4),
        "obi_l5": round(obi_l5, 4),
        "bid_depth_5_qty": round(bid_q5, 2),
        "ask_depth_5_qty": round(ask_q5, 2),
    }


def fetch_groww_l2_microstructure(ticker: str) -> Dict[str, Any]:
    """Fetch live Groww Level-2 quote & order-book microstructure for an NSE/BSE ticker."""
    token = os.getenv("GROWW_ACCESS_TOKEN", "").strip()
    if not token:
        return {
            "ticker": ticker,
            "connected": False,
            "source": "unavailable",
            "error": "GROWW_ACCESS_TOKEN is not set in .env.",
        }

    exchange, symbol = _parse_indian_symbol(ticker)
    qs = urllib.parse.urlencode({"exchange": exchange, "segment": "CASH", "trading_symbol": symbol})
    url = f"https://api.groww.in/v1/live-data/quote?{qs}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "X-API-VERSION": "1.0",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        payload = raw.get("payload", raw) if isinstance(raw, dict) else {}
        depth = payload.get("depth", {}) if isinstance(payload, dict) else {}
        ltp = float(payload.get("last_price") or payload.get("ltp") or 0.0)
        book = compute_l2_book_metrics(depth.get("buy", []), depth.get("sell", []), ltp=ltp)
        return {
            "ticker": ticker,
            "exchange": exchange,
            "symbol": symbol,
            "connected": True,
            "source": "groww_live_l2",
            "last_price": ltp,
            "volume": float(payload.get("volume") or 0.0),
            "total_buy_qty": float(payload.get("total_buy_quantity") or 0.0),
            "total_sell_qty": float(payload.get("total_sell_quantity") or 0.0),
            **book,
        }
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        return {
            "ticker": ticker,
            "connected": False,
            "source": "groww_live_l2",
            "error": f"HTTP {exc.code}: {body[:160]}",
        }
    except Exception as exc:
        return {
            "ticker": ticker,
            "connected": False,
            "source": "groww_live_l2",
            "error": str(exc),
        }


def _default_l2_db_path():
    from quant_alpha.config import DATA_CACHE_DIR

    return DATA_CACHE_DIR / "l2_history.db"


def record_l2_snapshot(snapshot: Dict[str, Any], db_path=None) -> bool:
    """Persist a live L2 order-book snapshot to SQLite for future tick-level model training."""
    import sqlite3
    import time

    if not snapshot or not snapshot.get("connected"):
        return False

    path = db_path or _default_l2_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS l2_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                ticker TEXT NOT NULL,
                last_price REAL,
                best_bid REAL,
                best_ask REAL,
                mid_price REAL,
                micro_price REAL,
                spread_bps REAL,
                micro_price_dev_bps REAL,
                obi_l1 REAL,
                obi_l5 REAL,
                bid_depth_5_qty REAL,
                ask_depth_5_qty REAL,
                volume REAL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_l2_ticker_ts ON l2_snapshots (ticker, ts DESC)"
        )
        conn.execute(
            """
            INSERT INTO l2_snapshots (
                ts, ticker, last_price, best_bid, best_ask, mid_price, micro_price,
                spread_bps, micro_price_dev_bps, obi_l1, obi_l5, bid_depth_5_qty,
                ask_depth_5_qty, volume
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                float(snapshot.get("ts") or time.time()),
                str(snapshot.get("ticker", "")).upper(),
                float(snapshot.get("last_price") or 0.0),
                float(snapshot.get("best_bid") or 0.0),
                float(snapshot.get("best_ask") or 0.0),
                float(snapshot.get("mid_price") or 0.0),
                float(snapshot.get("micro_price") or 0.0),
                float(snapshot.get("spread_bps") or 0.0),
                float(snapshot.get("micro_price_dev_bps") or 0.0),
                float(snapshot.get("obi_l1") or 0.0),
                float(snapshot.get("obi_l5") or 0.0),
                float(snapshot.get("bid_depth_5_qty") or 0.0),
                float(snapshot.get("ask_depth_5_qty") or 0.0),
                float(snapshot.get("volume") or 0.0),
            ),
        )
    return True


def get_recent_l2_snapshots(ticker: str, limit: int = 100, db_path=None) -> List[Dict[str, Any]]:
    """Return the most recent persisted L2 microstructure snapshots for a ticker."""
    import sqlite3

    path = db_path or _default_l2_db_path()
    if not path.exists():
        return []
    safe_limit = max(1, min(int(limit), 1000))
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM l2_snapshots WHERE ticker = ? ORDER BY ts DESC LIMIT ?",
            (str(ticker or "").upper(), safe_limit),
        ).fetchall()
    return [dict(r) for r in rows]
