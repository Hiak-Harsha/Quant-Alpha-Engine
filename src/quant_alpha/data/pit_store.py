"""Point-in-time (PIT) multi-source market data, NSE delivery, and survivorship-free universe store."""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import date
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from quant_alpha.config import DATA_CACHE_DIR, ensure_directories

logger = logging.getLogger(__name__)

_NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://www.nseindia.com/",
}


def default_pit_db_path() -> Path:
    ensure_directories()
    return DATA_CACHE_DIR / "pit_store.db"


class PointInTimeStore:
    """SQLite-backed point-in-time OHLCV, delivery-volume, and historical universe membership store."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else default_pit_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        from quant_alpha.db import connect_sqlite

        return connect_sqlite(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlcv_pit (
                    ticker TEXT NOT NULL,
                    bar_date TEXT NOT NULL,
                    source TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL NOT NULL,
                    volume REAL,
                    ingested_at REAL NOT NULL,
                    PRIMARY KEY (ticker, bar_date, source)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS delivery_volume (
                    ticker TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    source TEXT NOT NULL,
                    traded_qty REAL,
                    delivery_qty REAL,
                    delivery_pct REAL,
                    ingested_at REAL NOT NULL,
                    PRIMARY KEY (ticker, trade_date, source)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS universe_membership (
                    universe TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    effective_from TEXT NOT NULL,
                    effective_to TEXT,
                    PRIMARY KEY (universe, ticker, effective_from)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ohlcv_pit_ticker_date ON ohlcv_pit (ticker, bar_date)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_membership_universe ON universe_membership (universe, effective_from)"
            )

    def upsert_ohlcv(self, ticker: str, df: pd.DataFrame, source: str = "yfinance") -> int:
        """Persist normalized OHLCV bars with an ingestion timestamp for point-in-time queries."""
        if df is None or df.empty or "Close" not in df.columns:
            return 0
        now_ts = time.time()
        sym = ticker.upper().strip()
        rows = []
        for idx, row in df.iterrows():
            bar_date = pd.Timestamp(idx).strftime("%Y-%m-%d")
            close_val = float(row["Close"])
            if not pd.notna(close_val) or close_val <= 0:
                continue
            rows.append(
                (
                    sym,
                    bar_date,
                    source,
                    float(row["Open"]) if "Open" in df.columns and pd.notna(row["Open"]) else close_val,
                    float(row["High"]) if "High" in df.columns and pd.notna(row["High"]) else close_val,
                    float(row["Low"]) if "Low" in df.columns and pd.notna(row["Low"]) else close_val,
                    close_val,
                    float(row["Volume"]) if "Volume" in df.columns and pd.notna(row["Volume"]) else 0.0,
                    now_ts,
                )
            )
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO ohlcv_pit (ticker, bar_date, source, open, high, low, close, volume, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, bar_date, source) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    volume=excluded.volume,
                    ingested_at=excluded.ingested_at
                """,
                rows,
            )
        return len(rows)

    def record_universe_membership(
        self,
        universe: str,
        tickers: List[str],
        effective_from: str,
        effective_to: Optional[str] = None,
    ) -> int:
        """Record historical universe constituents to prevent survivorship bias."""
        clean = [str(t).upper().strip() for t in tickers if str(t).strip()]
        if not clean:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO universe_membership (universe, ticker, effective_from, effective_to)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(universe, ticker, effective_from) DO UPDATE SET
                    effective_to=excluded.effective_to
                """,
                [(universe, t, effective_from, effective_to) for t in clean],
            )
        return len(clean)

    def get_universe_as_of(self, universe: str, as_of_date: str) -> List[str]:
        """Return constituents that were members of `universe` on `as_of_date` (YYYY-MM-DD)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT ticker FROM universe_membership
                WHERE universe = ?
                  AND effective_from <= ?
                  AND (effective_to IS NULL OR effective_to >= ?)
                ORDER BY ticker
                """,
                (universe, as_of_date, as_of_date),
            ).fetchall()
        return [r[0] for r in rows]

    def get_ohlcv_as_of(
        self,
        ticker: str,
        as_of_date: str,
        source: Optional[str] = None,
    ) -> pd.DataFrame:
        """Query bars strictly <= `as_of_date` (no look-ahead)."""
        sym = ticker.upper().strip()
        with self._connect() as conn:
            if source:
                rows = conn.execute(
                    """
                    SELECT bar_date, open, high, low, close, volume FROM ohlcv_pit
                    WHERE ticker = ? AND bar_date <= ? AND source = ?
                    ORDER BY bar_date
                    """,
                    (sym, as_of_date, source),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT bar_date, open, high, low, close, volume FROM ohlcv_pit
                    WHERE ticker = ? AND bar_date <= ?
                    GROUP BY bar_date
                    HAVING ingested_at = MAX(ingested_at)
                    ORDER BY bar_date
                    """,
                    (sym, as_of_date),
                ).fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        return df.set_index("Timestamp").sort_index()

    def upsert_delivery_volume(self, df: pd.DataFrame, trade_date: str, source: str = "nse_bhavcopy") -> int:
        """Store NSE daily deliverable quantity & delivery percentage."""
        if df is None or df.empty:
            return 0
        now_ts = time.time()
        rows = []
        for _, row in df.iterrows():
            sym = str(row.get("ticker", "")).upper().strip()
            if not sym:
                continue
            rows.append(
                (
                    sym,
                    trade_date,
                    source,
                    float(row.get("traded_qty") or 0.0),
                    float(row.get("delivery_qty") or 0.0),
                    float(row.get("delivery_pct") or 0.0),
                    now_ts,
                )
            )
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO delivery_volume (ticker, trade_date, source, traded_qty, delivery_qty, delivery_pct, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, trade_date, source) DO UPDATE SET
                    traded_qty=excluded.traded_qty,
                    delivery_qty=excluded.delivery_qty,
                    delivery_pct=excluded.delivery_pct,
                    ingested_at=excluded.ingested_at
                """,
                rows,
            )
        return len(rows)

    def get_status(self) -> Dict[str, Any]:
        """Return summary statistics of the local Point-in-Time database."""
        with self._connect() as conn:
            ohlcv_n, ohlcv_t, min_d, max_d = conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT ticker), MIN(bar_date), MAX(bar_date) FROM ohlcv_pit"
            ).fetchone()
            sources = [r[0] for r in conn.execute("SELECT DISTINCT source FROM ohlcv_pit ORDER BY source").fetchall()]
            deliv_n, deliv_d = conn.execute(
                "SELECT COUNT(*), MAX(trade_date) FROM delivery_volume"
            ).fetchone()
            mem_n, mem_u = conn.execute(
                "SELECT COUNT(*), COUNT(DISTINCT universe) FROM universe_membership"
            ).fetchone()
        return {
            "db_path": str(self.db_path),
            "ohlcv_rows": int(ohlcv_n or 0),
            "ohlcv_tickers": int(ohlcv_t or 0),
            "ohlcv_sources": sources,
            "date_min": min_d,
            "date_max": max_d,
            "delivery_rows": int(deliv_n or 0),
            "delivery_latest_date": deliv_d,
            "membership_rows": int(mem_n or 0),
            "membership_universes": int(mem_u or 0),
        }


def fetch_nse_bhavcopy_delivery(trade_date: date, timeout: int = 10) -> pd.DataFrame:
    """Attempt to fetch public NSE security-wise delivery CSV for `trade_date`.

    Returns a normalized DataFrame [ticker, traded_qty, delivery_qty, delivery_pct],
    or an empty DataFrame if unavailable (never fabricates data).
    """
    stamp = trade_date.strftime("%d%m%Y")
    url = f"https://archives.nseindia.com/products/content/sec_bhavdata_full_{stamp}.csv"
    try:
        resp = requests.get(url, headers=_NSE_HEADERS, timeout=timeout)
        if resp.status_code != 200 or "SYMBOL" not in resp.text[:400]:
            logger.debug("NSE bhavcopy unavailable for %s (HTTP %s)", stamp, resp.status_code)
            return pd.DataFrame()
        raw = pd.read_csv(StringIO(resp.text))
        raw.columns = [str(c).strip().upper() for c in raw.columns]
        if "SERIES" in raw.columns:
            raw = raw[raw["SERIES"].astype(str).str.strip() == "EQ"].copy()
        if "SYMBOL" not in raw.columns or "DELIV_PER" not in raw.columns:
            return pd.DataFrame()
        out = pd.DataFrame(
            {
                "ticker": raw["SYMBOL"].astype(str).str.strip().str.upper() + ".NS",
                "traded_qty": pd.to_numeric(raw.get("TTL_TRD_QNTY", 0), errors="coerce").fillna(0.0),
                "delivery_qty": pd.to_numeric(raw.get("DELIV_QTY", 0), errors="coerce").fillna(0.0),
                "delivery_pct": pd.to_numeric(raw.get("DELIV_PER", 0), errors="coerce").fillna(0.0),
            }
        )
        return out.reset_index(drop=True)
    except Exception as exc:
        logger.debug("NSE bhavcopy fetch failed for %s: %s", stamp, exc)
        return pd.DataFrame()
