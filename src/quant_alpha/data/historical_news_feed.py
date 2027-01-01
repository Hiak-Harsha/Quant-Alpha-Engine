"""Historical financial news sentiment loader and strictly causal daily feature builder."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from quant_alpha.config import DATA_CACHE_DIR
from quant_alpha.db import connect_sqlite

SENTIMENT_FEATURE_COLS = [
    "sent_score_1d",
    "sent_score_5d",
    "sent_score_21d",
    "sent_vol_5d",
    "news_count_1d",
    "news_shock_flag",
    "geo_event_flag",
    "reg_event_flag",
]


def load_historical_news_df(
    db_path: Optional[Path] = None,
    csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load persisted historical news sentiment rows from SQLite and optional local CSV."""
    frames = []
    sql_path = Path(db_path) if db_path else (DATA_CACHE_DIR / "news_history.db")
    if sql_path.exists():
        try:
            with connect_sqlite(sql_path) as conn:
                df_sql = pd.read_sql_query(
                    "SELECT published_at, ticker, sentiment, event_tags, title FROM news_events",
                    conn,
                )
            if not df_sql.empty:
                frames.append(df_sql)
        except Exception:
            pass

    cpath = Path(csv_path) if csv_path else (DATA_CACHE_DIR / "news_history.csv")
    if cpath.exists():
        try:
            df_csv = pd.read_csv(cpath)
            if not df_csv.empty:
                if "sentiment" not in df_csv.columns and "sentiment_score" in df_csv.columns:
                    df_csv["sentiment"] = df_csv["sentiment_score"]
                frames.append(df_csv)
        except Exception:
            pass

    if not frames:
        return pd.DataFrame(columns=["published_at", "ticker", "sentiment", "event_tags", "title"])
    combined = pd.concat(frames, ignore_index=True)
    # Coalesce sentiment & sentiment_score so neither SQLite nor CSV rows silently become NaN/0
    if "sentiment" in combined.columns and "sentiment_score" in combined.columns:
        combined["sentiment"] = pd.to_numeric(combined["sentiment"], errors="coerce").fillna(
            pd.to_numeric(combined["sentiment_score"], errors="coerce")
        )
    elif "sentiment_score" in combined.columns and "sentiment" not in combined.columns:
        combined["sentiment"] = pd.to_numeric(combined["sentiment_score"], errors="coerce")
    # Deduplicate overlapping SQLite/CSV titles while keeping non-null timestamp rows
    if "title" in combined.columns and "ticker" in combined.columns:
        combined = combined.drop_duplicates(subset=["title", "ticker", "published_at"], keep="first")
    return combined.reset_index(drop=True)


def build_causal_news_features(
    target_ticker: str,
    target_index: pd.Index,
    news_history_df: Optional[pd.DataFrame],
    lag_bars: int = 1,
) -> pd.DataFrame:
    """Aggregate historical news sentiment into strictly lagged daily ML features (zero look-ahead)."""
    out = pd.DataFrame(0.0, index=target_index, columns=SENTIMENT_FEATURE_COLS, dtype=float)
    if news_history_df is None or news_history_df.empty or len(target_index) == 0:
        return out

    df = news_history_df.copy()
    t_upper = target_ticker.upper().strip()
    df["ticker"] = df.get("ticker", "MACRO").astype(str).str.upper().str.strip()
    # Combine asset-specific and MACRO headlines for each stock
    sub = df[(df["ticker"] == t_upper) | (df["ticker"] == "MACRO")].copy()
    if sub.empty:
        return out

    ts_col = "published_at" if "published_at" in sub.columns else "date"
    sub["bar_date"] = (
        pd.to_datetime(sub[ts_col], format="mixed", errors="coerce", utc=True)
        .dt.tz_convert(None)
        .dt.normalize()
    )
    sub = sub.dropna(subset=["bar_date"])
    if sub.empty:
        return out

    if "sentiment" in sub.columns and "sentiment_score" in sub.columns:
        sent_raw = pd.to_numeric(sub["sentiment"], errors="coerce").fillna(
            pd.to_numeric(sub["sentiment_score"], errors="coerce")
        )
    else:
        sent_col = "sentiment" if "sentiment" in sub.columns else "sentiment_score"
        sent_raw = pd.to_numeric(sub[sent_col], errors="coerce")
    sub["sent_val"] = sent_raw.fillna(0.0).clip(-1.0, 1.0)
    tags = sub.get("event_tags", pd.Series("", index=sub.index)).fillna("").astype(str).str.lower()
    sub["geo_flag"] = tags.str.contains("geopolitical").astype(float)
    sub["reg_flag"] = tags.str.contains("regulatory_legal").astype(float)

    daily = sub.groupby("bar_date").agg(
        sent_mean=("sent_val", "mean"),
        sent_std=("sent_val", "std"),
        news_cnt=("sent_val", "count"),
        geo_flag=("geo_flag", "max"),
        reg_flag=("reg_flag", "max"),
    )
    daily["sent_std"] = daily["sent_std"].fillna(0.0)

    bar_dates = (
        pd.to_datetime(target_index).tz_localize(None).normalize()
        if getattr(target_index, "tz", None) is not None
        else pd.to_datetime(target_index).normalize()
    )
    aligned = daily.reindex(bar_dates)
    sent_s = aligned["sent_mean"].fillna(0.0)
    cnt_s = aligned["news_cnt"].fillna(0.0)

    # Shift strictly by lag_bars (>= 1) so news on date T can never leak into return from T -> T+1
    feat = pd.DataFrame(index=target_index)
    feat["sent_score_1d"] = sent_s.to_numpy(dtype=float)
    feat["sent_score_5d"] = sent_s.rolling(5, min_periods=1).mean().to_numpy(dtype=float)
    feat["sent_score_21d"] = sent_s.rolling(21, min_periods=1).mean().to_numpy(dtype=float)
    feat["sent_vol_5d"] = sent_s.rolling(5, min_periods=2).std().fillna(0.0).to_numpy(dtype=float)
    feat["news_count_1d"] = cnt_s.to_numpy(dtype=float)
    feat["news_shock_flag"] = (sent_s.abs() >= 0.45).astype(float).to_numpy(dtype=float)
    feat["geo_event_flag"] = aligned["geo_flag"].fillna(0.0).to_numpy(dtype=float)
    feat["reg_event_flag"] = aligned["reg_flag"].fillna(0.0).to_numpy(dtype=float)

    if lag_bars > 0:
        feat = feat.shift(lag_bars)

    return feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
