"""ESG (Environmental, Social, Governance) ingestion, WAL SQLite store, and causal feature builder."""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from quant_alpha.config import DATA_CACHE_DIR, ensure_directories
from quant_alpha.db import connect_sqlite

logger = logging.getLogger(__name__)

ESG_FEATURE_COLS = [
    "esg_env_score",
    "esg_soc_score",
    "esg_gov_score",
    "esg_total_score",
    "esg_controversy_level",
]


def default_esg_db_path() -> Path:
    ensure_directories()
    folder = DATA_CACHE_DIR / "esg"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "esg_ratings.db"


class ESGStore:
    """WAL-hardened SQLite store for point-in-time ESG ratings (yfinance, Kaggle CSV, or SEBI BRSR)."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else default_esg_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path, row_factory=sqlite3.Row)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS esg_ratings (
                    ticker TEXT NOT NULL,
                    as_of_date TEXT NOT NULL,
                    source TEXT NOT NULL,
                    env_score REAL,
                    soc_score REAL,
                    gov_score REAL,
                    total_score REAL,
                    controversy_level REAL,
                    ingested_at REAL NOT NULL,
                    PRIMARY KEY (ticker, as_of_date, source)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_esg_ticker_date ON esg_ratings (ticker, as_of_date DESC)")

    def upsert_ratings(self, rows: Iterable[Dict[str, Any]], source: str = "manual") -> int:
        now_ts = time.time()
        inserted = 0
        with self._connect() as conn:
            for r in rows:
                ticker = str(r.get("ticker") or "").upper().strip()
                as_of = str(r.get("as_of_date") or pd.Timestamp.utcnow().strftime("%Y-%m-%d"))[:10]
                if not ticker:
                    continue
                cur = conn.execute(
                    """
                    INSERT OR REPLACE INTO esg_ratings
                    (ticker, as_of_date, source, env_score, soc_score, gov_score, total_score, controversy_level, ingested_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticker,
                        as_of,
                        str(r.get("source") or source),
                        _to_opt_float(r.get("env_score")),
                        _to_opt_float(r.get("soc_score")),
                        _to_opt_float(r.get("gov_score")),
                        _to_opt_float(r.get("total_score")),
                        _to_opt_float(r.get("controversy_level")),
                        now_ts,
                    ),
                )
                if cur.rowcount:
                    inserted += 1
        return inserted

    def load_dataframe(self, tickers: Optional[List[str]] = None) -> pd.DataFrame:
        with self._connect() as conn:
            if tickers:
                upper = [t.upper().strip() for t in tickers if t]
                placeholders = ",".join("?" for _ in upper)
                rows = conn.execute(
                    f"SELECT * FROM esg_ratings WHERE ticker IN ({placeholders}) ORDER BY ticker, as_of_date ASC",
                    tuple(upper),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM esg_ratings ORDER BY ticker, as_of_date ASC").fetchall()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "ticker",
                    "as_of_date",
                    "source",
                    "env_score",
                    "soc_score",
                    "gov_score",
                    "total_score",
                    "controversy_level",
                ]
            )
        return pd.DataFrame([dict(r) for r in rows])

    def status(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n_rows, COUNT(DISTINCT ticker) AS n_tickers, MIN(as_of_date) AS min_date, MAX(as_of_date) AS max_date FROM esg_ratings"
            ).fetchone()
            sources = [
                dict(r)
                for r in conn.execute("SELECT source, COUNT(*) AS count FROM esg_ratings GROUP BY source").fetchall()
            ]
        return {
            "db_path": str(self.db_path),
            "n_rows": int(row["n_rows"] or 0),
            "n_tickers": int(row["n_tickers"] or 0),
            "min_date": row["min_date"],
            "max_date": row["max_date"],
            "sources": sources,
        }


def _to_opt_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


def fetch_yfinance_esg(tickers: Iterable[str], store: Optional[ESGStore] = None) -> int:
    """Best-effort fetch of ESG risk ratings from Yahoo Finance sustainability endpoint."""
    import yfinance as yf

    target_store = store or ESGStore()
    today = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    records: List[Dict[str, Any]] = []
    for raw_t in tickers:
        t = str(raw_t).upper().strip()
        if not t:
            continue
        try:
            sus = yf.Ticker(t).sustainability
            if sus is None or getattr(sus, "empty", True):
                continue
            vals = sus.iloc[:, 0].to_dict() if hasattr(sus, "iloc") else {}
            env = _to_opt_float(vals.get("environmentScore"))
            soc = _to_opt_float(vals.get("socialScore"))
            gov = _to_opt_float(vals.get("governanceScore"))
            tot = _to_opt_float(vals.get("totalEsg"))
            ctr = _to_opt_float(vals.get("highestControversy"))
            if all(v is None for v in (env, soc, gov, tot, ctr)):
                continue
            records.append(
                {
                    "ticker": t,
                    "as_of_date": today,
                    "source": "yfinance",
                    "env_score": env,
                    "soc_score": soc,
                    "gov_score": gov,
                    "total_score": tot,
                    "controversy_level": ctr,
                }
            )
        except Exception as exc:
            logger.debug("ESG fetch skipped for %s: %s", t, exc)
    return target_store.upsert_ratings(records, source="yfinance") if records else 0


def ingest_esg_csv(csv_path: Path | str, source: str = "csv", store: Optional[ESGStore] = None) -> int:
    """Import reproducible ESG ratings from a CSV (supports Kaggle S&P 500 or SEBI BRSR schemas)."""
    path = Path(csv_path)
    if not path.exists():
        return 0
    df = pd.read_csv(path)
    if df.empty:
        return 0
    cols = {c.lower().strip(): c for c in df.columns}

    def _pick(*names: str) -> Optional[str]:
        for n in names:
            if n in cols:
                return cols[n]
        return None

    t_col = _pick("ticker", "symbol")
    if not t_col:
        raise ValueError("ESG CSV must contain a 'ticker' or 'symbol' column.")
    d_col = _pick("as_of_date", "date", "rating_date")
    e_col = _pick("env_score", "environment_score", "environmentscore", "e_score")
    s_col = _pick("soc_score", "social_score", "socialscore", "s_score")
    g_col = _pick("gov_score", "governance_score", "governancescore", "g_score")
    tot_col = _pick("total_score", "total_esg", "totalesg", "esg_score")
    c_col = _pick("controversy_level", "highest_controversy", "highestcontroversy")

    records = []
    for _, row in df.iterrows():
        records.append(
            {
                "ticker": row[t_col],
                "as_of_date": row[d_col] if d_col else pd.Timestamp.utcnow().strftime("%Y-%m-%d"),
                "source": source,
                "env_score": row[e_col] if e_col else None,
                "soc_score": row[s_col] if s_col else None,
                "gov_score": row[g_col] if g_col else None,
                "total_score": row[tot_col] if tot_col else None,
                "controversy_level": row[c_col] if c_col else None,
            }
        )
    return (store or ESGStore()).upsert_ratings(records, source=source)


def build_causal_esg_features(
    target_ticker: str,
    target_index: pd.Index,
    esg_df: Optional[pd.DataFrame],
    publication_lag_days: int = 1,
) -> pd.DataFrame:
    """Align slow-moving ESG ratings causally onto bar index using publication-lag forward-fill."""
    out = pd.DataFrame(0.0, index=target_index, columns=ESG_FEATURE_COLS, dtype=float)
    if esg_df is None or esg_df.empty or len(target_index) == 0:
        return out

    sub = esg_df[esg_df["ticker"].astype(str).str.upper() == target_ticker.upper().strip()].copy()
    if sub.empty:
        return out

    sub["as_of_date"] = pd.to_datetime(sub["as_of_date"], errors="coerce") + pd.to_timedelta(
        int(publication_lag_days), unit="D"
    )
    sub = sub.dropna(subset=["as_of_date"]).sort_values("as_of_date")
    sub = sub.groupby("as_of_date", as_index=True).last()

    bar_dates = pd.to_datetime(target_index).tz_localize(None) if getattr(target_index, "tz", None) is not None else pd.to_datetime(target_index)
    aligned = sub.reindex(bar_dates.union(sub.index)).sort_index().ffill().reindex(bar_dates)

    mapping = {
        "env_score": "esg_env_score",
        "soc_score": "esg_soc_score",
        "gov_score": "esg_gov_score",
        "total_score": "esg_total_score",
        "controversy_level": "esg_controversy_level",
    }
    for src, dst in mapping.items():
        if src in aligned.columns:
            out[dst] = pd.to_numeric(aligned[src], errors="coerce").to_numpy(dtype=float)

    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


_ESG_KEYWORDS: Dict[str, tuple[str, ...]] = {
    "env": (
        "climate",
        "carbon",
        "emission",
        "emissions",
        "net zero",
        "net-zero",
        "renewable",
        "solar",
        "wind energy",
        "green bond",
        "pollution",
        "deforestation",
        "sustainability",
        "esg",
        "battery recycling",
        "ev transition",
        "methane",
        "water scarcity",
    ),
    "soc": (
        "layoff",
        "layoffs",
        "strike",
        "union",
        "safety",
        "worker",
        "diversity",
        "inclusion",
        "data breach",
        "privacy",
        "recall",
        "human rights",
        "labor",
        "labour",
        "wage",
        "community",
        "cyberattack",
        "outage",
    ),
    "gov": (
        "fraud",
        "sebi",
        "sec ",
        "audit",
        "whistleblower",
        "resign",
        "resigns",
        "resignation",
        "governance",
        "boardroom",
        "independent director",
        "antitrust",
        "lawsuit",
        "penalty",
        "fine",
        "investigation",
        "probe",
        "insider trading",
        "accounting",
        "compliance",
        "bribery",
        "sanction",
    ),
}


def compute_live_news_esg_proxy(
    scored_news_df: Optional[pd.DataFrame],
    as_of_date: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Derive transparent, point-in-time E/S/G proxy ratings from live scored news headlines.

    Explicitly tagged as ``source='live_news_proxy'`` so it is never confused with
    institutional MSCI/Sustainalytics scores. Neutral baseline is 50.0 (range 0–100);
    controversy_level (0–5) increases with negative E/S/G headline intensity.
    """
    if scored_news_df is None or scored_news_df.empty:
        return []

    date_str = str(as_of_date or pd.Timestamp.utcnow().strftime("%Y-%m-%d"))[:10]
    df = scored_news_df.copy()
    sent_col = "sentiment_score" if "sentiment_score" in df.columns else ("sentiment" if "sentiment" in df.columns else None)
    if sent_col is None:
        return []

    buckets: Dict[str, Dict[str, List[float]]] = {}
    for _, row in df.iterrows():
        ticker = str(row.get("ticker") or "MACRO").upper().strip()
        if not ticker or ticker == "MACRO":
            continue
        text = f"{row.get('title', '')} {row.get('summary', '')}".lower()
        try:
            sent = float(row.get(sent_col) or 0.0)
        except (TypeError, ValueError):
            sent = 0.0
        if not np.isfinite(sent):
            sent = 0.0
        sent = max(-1.0, min(1.0, sent))

        matched = False
        for pillar, kws in _ESG_KEYWORDS.items():
            if any(k in text for k in kws):
                buckets.setdefault(ticker, {"env": [], "soc": [], "gov": []})[pillar].append(sent)
                matched = True
        if not matched:
            continue

    records: List[Dict[str, Any]] = []
    for ticker, pillars in buckets.items():
        all_hits = pillars["env"] + pillars["soc"] + pillars["gov"]
        if not all_hits:
            continue

        def _pillar_score(vals: List[float]) -> float:
            if not vals:
                return 50.0
            return round(float(np.clip(50.0 + 40.0 * float(np.mean(vals)), 5.0, 95.0)), 2)

        env_s = _pillar_score(pillars["env"])
        soc_s = _pillar_score(pillars["soc"])
        gov_s = _pillar_score(pillars["gov"])
        tot_s = round((env_s + soc_s + gov_s) / 3.0, 2)
        neg_hits = [v for v in all_hits if v < -0.15]
        controversy = round(min(5.0, len(neg_hits) * 1.25 + max(0.0, -float(np.mean(neg_hits)) * 1.5 if neg_hits else 0.0)), 2)
        records.append(
            {
                "ticker": ticker,
                "as_of_date": date_str,
                "source": "live_news_proxy",
                "env_score": env_s,
                "soc_score": soc_s,
                "gov_score": gov_s,
                "total_score": tot_s,
                "controversy_level": controversy,
            }
        )
    return records


def ingest_live_news_esg_proxy(
    scored_news_df: Optional[pd.DataFrame],
    as_of_date: Optional[str] = None,
    store: Optional[ESGStore] = None,
) -> int:
    """Compute and upsert live news-derived E/S/G proxy ratings into ESGStore."""
    records = compute_live_news_esg_proxy(scored_news_df, as_of_date=as_of_date)
    if not records:
        return 0
    return (store or ESGStore()).upsert_ratings(records, source="live_news_proxy")
