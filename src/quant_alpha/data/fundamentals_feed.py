"""Company fundamentals ingestion & WAL-hardened SQLite cache (Screener.in-class metrics)."""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from quant_alpha.config import DATA_CACHE_DIR, ensure_directories
from quant_alpha.db import connect_sqlite

logger = logging.getLogger(__name__)


def default_fundamentals_db_path() -> Path:
    ensure_directories()
    folder = DATA_CACHE_DIR / "fundamentals"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "fundamentals.db"


def _opt_float(val: Any, scale: float = 1.0) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val) * scale
    except (TypeError, ValueError):
        return None
    return round(num, 4) if np.isfinite(num) else None


def _opt_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


class FundamentalsStore:
    """WAL-hardened SQLite cache for company valuation, profitability & balance-sheet metrics."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else default_fundamentals_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path, row_factory=sqlite3.Row)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fundamentals (
                    ticker TEXT PRIMARY KEY,
                    short_name TEXT,
                    sector TEXT,
                    industry TEXT,
                    currency TEXT,
                    market_cap REAL,
                    pe_trailing REAL,
                    pe_forward REAL,
                    pb_ratio REAL,
                    ev_to_ebitda REAL,
                    roe_pct REAL,
                    debt_to_equity REAL,
                    current_ratio REAL,
                    profit_margin_pct REAL,
                    operating_margin_pct REAL,
                    revenue_growth_pct REAL,
                    earnings_growth_pct REAL,
                    dividend_yield_pct REAL,
                    free_cash_flow REAL,
                    beta REAL,
                    fifty_two_week_high REAL,
                    fifty_two_week_low REAL,
                    avg_volume REAL,
                    updated_ts REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_fund_sector ON fundamentals (sector)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_fund_mcap ON fundamentals (market_cap DESC)")

    def upsert(self, record: Dict[str, Any]) -> None:
        ticker = str(record.get("ticker") or "").upper().strip()
        if not ticker:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO fundamentals (
                    ticker, short_name, sector, industry, currency,
                    market_cap, pe_trailing, pe_forward, pb_ratio, ev_to_ebitda,
                    roe_pct, debt_to_equity, current_ratio,
                    profit_margin_pct, operating_margin_pct,
                    revenue_growth_pct, earnings_growth_pct,
                    dividend_yield_pct, free_cash_flow, beta,
                    fifty_two_week_high, fifty_two_week_low, avg_volume, updated_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker,
                    record.get("short_name"),
                    record.get("sector"),
                    record.get("industry"),
                    record.get("currency"),
                    record.get("market_cap"),
                    record.get("pe_trailing"),
                    record.get("pe_forward"),
                    record.get("pb_ratio"),
                    record.get("ev_to_ebitda"),
                    record.get("roe_pct"),
                    record.get("debt_to_equity"),
                    record.get("current_ratio"),
                    record.get("profit_margin_pct"),
                    record.get("operating_margin_pct"),
                    record.get("revenue_growth_pct"),
                    record.get("earnings_growth_pct"),
                    record.get("dividend_yield_pct"),
                    record.get("free_cash_flow"),
                    record.get("beta"),
                    record.get("fifty_two_week_high"),
                    record.get("fifty_two_week_low"),
                    record.get("avg_volume"),
                    float(record.get("updated_ts") or time.time()),
                ),
            )

    def get(self, ticker: str, max_age_hours: Optional[float] = None) -> Optional[Dict[str, Any]]:
        t = str(ticker or "").upper().strip()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM fundamentals WHERE ticker = ?", (t,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        if max_age_hours is not None:
            age_h = (time.time() - float(d.get("updated_ts") or 0.0)) / 3600.0
            if age_h > max_age_hours:
                return None
        return d

    def list_all(self, tickers: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if tickers:
                upper = [str(t).upper().strip() for t in tickers if t]
                if not upper:
                    return []
                placeholders = ",".join("?" for _ in upper)
                rows = conn.execute(
                    f"SELECT * FROM fundamentals WHERE ticker IN ({placeholders}) ORDER BY ticker",
                    tuple(upper),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM fundamentals ORDER BY market_cap DESC").fetchall()
        return [dict(r) for r in rows]


def _parse_yf_info(ticker: str, info: Dict[str, Any]) -> Dict[str, Any]:
    # yfinance reports dividendYield inconsistently (sometimes 0.015, sometimes 1.5); normalize to %
    raw_div = info.get("dividendYield")
    div_pct = _opt_float(raw_div, scale=100.0 if (raw_div is not None and float(raw_div) < 0.25) else 1.0)
    return {
        "ticker": ticker.upper().strip(),
        "short_name": _opt_str(info.get("shortName") or info.get("longName")),
        "sector": _opt_str(info.get("sector")),
        "industry": _opt_str(info.get("industry")),
        "currency": _opt_str(info.get("currency")),
        "market_cap": _opt_float(info.get("marketCap")),
        "pe_trailing": _opt_float(info.get("trailingPE")),
        "pe_forward": _opt_float(info.get("forwardPE")),
        "pb_ratio": _opt_float(info.get("priceToBook")),
        "ev_to_ebitda": _opt_float(info.get("enterpriseToEbitda")),
        "roe_pct": _opt_float(info.get("returnOnEquity"), scale=100.0),
        "debt_to_equity": _opt_float(info.get("debtToEquity")),
        "current_ratio": _opt_float(info.get("currentRatio")),
        "profit_margin_pct": _opt_float(info.get("profitMargins"), scale=100.0),
        "operating_margin_pct": _opt_float(info.get("operatingMargins"), scale=100.0),
        "revenue_growth_pct": _opt_float(info.get("revenueGrowth"), scale=100.0),
        "earnings_growth_pct": _opt_float(info.get("earningsGrowth"), scale=100.0),
        "dividend_yield_pct": div_pct,
        "free_cash_flow": _opt_float(info.get("freeCashflow")),
        "beta": _opt_float(info.get("beta")),
        "fifty_two_week_high": _opt_float(info.get("fiftyTwoWeekHigh")),
        "fifty_two_week_low": _opt_float(info.get("fiftyTwoWeekLow")),
        "avg_volume": _opt_float(info.get("averageVolume")),
        "updated_ts": time.time(),
    }


def compute_edge_scorecard(record: Dict[str, Any], ml_prob_up_pct: Optional[float] = None) -> Dict[str, Any]:
    """Compute a transparent 0-100 composite quality/valuation/momentum scorecard."""
    score = 50.0
    notes: List[str] = []

    roe = record.get("roe_pct")
    if isinstance(roe, (int, float)):
        if roe >= 20:
            score += 14
            notes.append(f"Strong ROE ({roe:.1f}%)")
        elif roe >= 12:
            score += 7
        elif roe < 5:
            score -= 8
            notes.append(f"Weak ROE ({roe:.1f}%)")

    de = record.get("debt_to_equity")
    if isinstance(de, (int, float)):
        if de < 40:
            score += 10
            notes.append(f"Low leverage (D/E {de:.0f}%)")
        elif de > 150:
            score -= 10
            notes.append(f"High leverage (D/E {de:.0f}%)")

    pe = record.get("pe_trailing")
    if isinstance(pe, (int, float)) and pe > 0:
        if pe <= 22:
            score += 10
            notes.append(f"Reasonable P/E ({pe:.1f}x)")
        elif pe >= 60:
            score -= 9
            notes.append(f"Rich P/E ({pe:.1f}x)")

    rg = record.get("revenue_growth_pct")
    if isinstance(rg, (int, float)):
        if rg >= 15:
            score += 8
            notes.append(f"Revenue growth ({rg:.1f}%)")
        elif rg < 0:
            score -= 8
            notes.append(f"Revenue contraction ({rg:.1f}%)")

    pm = record.get("profit_margin_pct")
    if isinstance(pm, (int, float)):
        if pm >= 15:
            score += 6
        elif pm < 0:
            score -= 8

    if isinstance(ml_prob_up_pct, (int, float)):
        # Small bounded tilt from ML probability
        score += float(np.clip((ml_prob_up_pct - 50.0) * 0.4, -8.0, 8.0))

    final = int(round(float(np.clip(score, 0.0, 100.0))))
    tier = "Strong" if final >= 72 else ("Balanced" if final >= 50 else "Cautious")
    return {"edge_score": final, "tier": tier, "highlights": notes[:4]}


def fetch_fundamentals(
    ticker: str,
    refresh: bool = False,
    ttl_hours: float = 24.0,
    store: Optional[FundamentalsStore] = None,
) -> Dict[str, Any]:
    """Return cached or freshly fetched company fundamentals with composite edge scorecard."""
    t_clean = str(ticker or "").upper().strip()
    target_store = store or FundamentalsStore()

    if not refresh:
        cached = target_store.get(t_clean, max_age_hours=ttl_hours)
        if cached is not None:
            cached["edge_scorecard"] = compute_edge_scorecard(cached)
            cached["cached"] = True
            return cached

    try:
        import yfinance as yf

        from quant_alpha.resilience import call_with_resilience

        info = call_with_resilience(
            "yfinance_fundamentals",
            lambda: yf.Ticker(t_clean).info or {},
            fallback=dict,
            max_attempts=2,
            base_delay_sec=0.3,
        )
        if info:
            parsed = _parse_yf_info(t_clean, info)
            target_store.upsert(parsed)
            parsed["edge_scorecard"] = compute_edge_scorecard(parsed)
            parsed["cached"] = False
            return parsed
    except Exception as exc:
        logger.warning("Fundamentals fetch failed for %s: %s", t_clean, exc)

    stale = target_store.get(t_clean, max_age_hours=None)
    if stale is not None:
        stale["edge_scorecard"] = compute_edge_scorecard(stale)
        stale["cached"] = True
        stale["stale"] = True
        return stale

    empty: Dict[str, Any] = {"ticker": t_clean, "available": False}
    empty["edge_scorecard"] = compute_edge_scorecard(empty)
    return empty
