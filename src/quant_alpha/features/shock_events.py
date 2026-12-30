"""Causal geopolitical/breaking-event shock features and SQLite news event history recorder."""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

_EVENT_KEYWORDS = {
    "geopolitical": ("war", "conflict", "missile", "invasion", "sanction", "tariff", "embargo", "strike", "military", "border", "geopolit"),
    "regulatory_legal": ("arrest", "fraud", "probe", "sebi", "sec ", "investigation", "indicted", "lawsuit", "penalty", "ban", "scam"),
    "macro_central_bank": ("rbi", "fed ", "federal reserve", "inflation", "cpi", "rate cut", "rate hike", "gdp", "recession"),
    "corporate_action": ("earnings", "dividend", "split", "bonus", "merger", "acquisition", "buyback", "results", "guidance"),
}


def classify_event_tags(headline: str) -> List[str]:
    """Tag a headline with objective event categories (empty list if general news)."""
    text = str(headline or "").lower()
    tags = []
    for cat, kws in _EVENT_KEYWORDS.items():
        if any(k in text for k in kws):
            tags.append(cat)
    return tags


def compute_geopolitical_shock_features(
    target_df: pd.DataFrame,
    ohlcv_map: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute strictly causal asset tail-shock and cross-asset geopolitical stress indicators."""
    idx = target_df.index
    close = target_df["Close"].astype(float)
    ret = close.pct_change(1).clip(-0.25, 0.25)
    ret_std20 = ret.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    ret_z20 = ((ret - ret.rolling(20, min_periods=5).mean()) / ret_std20).fillna(0.0).clip(-6.0, 6.0)

    feat = pd.DataFrame(index=idx)
    feat["shock_ret_z20"] = ret_z20
    feat["shock_jump_flag"] = (ret_z20.abs() >= 2.0).astype(float)

    if "Volume" in target_df.columns:
        vol = target_df["Volume"].astype(float)
        vol_std = vol.rolling(20, min_periods=5).std().replace(0.0, np.nan)
        feat["shock_vol_z20"] = ((vol - vol.rolling(20, min_periods=5).mean()) / vol_std).fillna(0.0).clip(-5.0, 8.0)
    else:
        feat["shock_vol_z20"] = 0.0

    # Cross-asset geopolitical stress proxies (oil, gold, VIX, India VIX, USD/INR)
    stress_parts = []
    for label, candidates in (
        ("oil", ("CL=F", "BZ=F", "USO")),
        ("gold", ("GC=F", "GLD", "GOLDBEES.NS")),
        ("vix", ("^VIX", "^INDIAVIX")),
        ("fx", ("USDINR=X", "DX-Y.NYB")),
    ):
        src = None
        for k in candidates:
            df_c = ohlcv_map.get(k)
            if df_c is not None and not df_c.empty and "Close" in df_c.columns:
                src = df_c["Close"].astype(float).reindex(idx, method="ffill")
                break
        if src is not None:
            r = src.pct_change(1).clip(-0.25, 0.25)
            z = ((r - r.rolling(20, min_periods=5).mean()) / r.rolling(20, min_periods=5).std().replace(0.0, np.nan)).fillna(0.0).clip(-5.0, 5.0)
            feat[f"shock_{label}_z20"] = z
            stress_parts.append(z.abs())
        else:
            feat[f"shock_{label}_z20"] = 0.0

    if stress_parts:
        feat["geo_stress_score"] = pd.concat(stress_parts, axis=1).mean(axis=1).fillna(0.0)
    else:
        feat["geo_stress_score"] = 0.0

    return feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _default_news_db_path():
    from quant_alpha.config import DATA_CACHE_DIR

    return DATA_CACHE_DIR / "news_history.db"


def _extract_sentiment(row: Any) -> float:
    """Extract a finite sentiment score in [-1.0, 1.0] from scored news rows."""
    for key in ("sentiment_score", "sentiment", "compound"):
        val = row.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(num):
            return float(np.clip(num, -1.0, 1.0))
    return 0.0


def record_news_events(news_df: Optional[pd.DataFrame], db_path=None) -> int:
    """Persist fetched/scored news articles with event tags to SQLite for future training."""
    if news_df is None or news_df.empty:
        return 0
    path = db_path or _default_news_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    inserted = 0
    from quant_alpha.db import connect_sqlite

    with connect_sqlite(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS news_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_ts REAL NOT NULL,
                published_at TEXT,
                ticker TEXT,
                source TEXT,
                title TEXT UNIQUE,
                sentiment REAL,
                event_tags TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_news_ticker ON news_events (ticker, recorded_ts DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_news_published ON news_events (published_at, ticker)")
        now = time.time()
        for _, row in news_df.iterrows():
            title = str(row.get("title") or row.get("headline") or "").strip()
            if not title:
                continue
            tags = ",".join(classify_event_tags(title))
            sentiment = _extract_sentiment(row)
            try:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO news_events
                    (recorded_ts, published_at, ticker, source, title, sentiment, event_tags)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        str(row.get("published") or row.get("published_at") or ""),
                        str(row.get("ticker") or "MACRO").upper(),
                        str(row.get("source") or ""),
                        title,
                        sentiment,
                        tags,
                    ),
                )
                if cur.rowcount:
                    inserted += 1
            except Exception:
                continue
    return inserted


def get_news_event_history(ticker: Optional[str] = None, limit: int = 100, db_path=None) -> List[Dict[str, Any]]:
    """Return recent persisted news & geopolitical event rows from SQLite."""
    path = db_path or _default_news_db_path()
    if not path.exists():
        return []
    safe_limit = max(1, min(int(limit), 500))
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        if ticker:
            rows = conn.execute(
                "SELECT * FROM news_events WHERE ticker = ? ORDER BY recorded_ts DESC LIMIT ?",
                (str(ticker).upper(), safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM news_events ORDER BY recorded_ts DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
    return [dict(r) for r in rows]
