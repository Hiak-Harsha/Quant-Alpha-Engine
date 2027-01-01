"""Public FRED macroeconomic data ingestion with local Parquet caching."""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests

from quant_alpha.config import DATA_CACHE_DIR, FRED_SERIES, EngineSettings, ensure_directories
from quant_alpha.resilience import call_with_resilience

logger = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
_FRED_BLOCKED_UNTIL: dict[str, float] = {}
_FRED_COOLDOWN_SEC = 1800.0


def _macro_cache_path(series_id: str) -> Path:
    ensure_directories()
    folder = DATA_CACHE_DIR / "macro"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{series_id}.parquet"


def _load_cached_macro(cpath: Path) -> pd.DataFrame:
    if cpath.exists():
        try:
            cached = pd.read_parquet(cpath)
            cached.index = pd.to_datetime(cached.index)
            return cached
        except Exception:
            pass
    return pd.DataFrame()


def fetch_fred_macro(
    series_id: str,
    use_cache: bool = True,
    settings: Optional[EngineSettings] = None,
    timeout: int = 12,
) -> pd.DataFrame:
    """Fetch a single FRED series via public CSV endpoint (no API key required)."""
    settings = settings or EngineSettings()
    cpath = _macro_cache_path(series_id)

    if use_cache and cpath.exists():
        age_hours = (time.time() - cpath.stat().st_mtime) / 3600.0
        if age_hours <= settings.cache_ttl_hours_daily:
            cached = _load_cached_macro(cpath)
            if not cached.empty:
                return cached

    if time.time() < _FRED_BLOCKED_UNTIL.get(series_id, 0.0):
        return _load_cached_macro(cpath)

    url = FRED_CSV_URL.format(series_id=series_id)

    def _fetch_remote() -> pd.DataFrame:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "text/csv,text/plain,*/*",
            },
        )
        if resp.status_code in (403, 429):
            _FRED_BLOCKED_UNTIL[series_id] = time.time() + _FRED_COOLDOWN_SEC
            logger.info("FRED %s returned HTTP %s; using cached data for 30m.", series_id, resp.status_code)
            return _load_cached_macro(cpath)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        if df.shape[1] < 2:
            return _load_cached_macro(cpath)
        date_col, val_col = df.columns[0], df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[series_id] = pd.to_numeric(df[val_col], errors="coerce")
        out = df[[date_col, series_id]].dropna(subset=[date_col]).set_index(date_col)
        out.index.name = "Timestamp"
        out = out.sort_index()
        out.to_parquet(cpath)
        return out

    return call_with_resilience(
        "fred_macro",
        _fetch_remote,
        fallback=lambda: _load_cached_macro(cpath),
        max_attempts=2,
        base_delay_sec=0.4,
        failure_threshold=4,
        cooldown_sec=300.0,
    )


def load_all_macro_series(
    series_ids: Optional[Iterable[str]] = None,
    use_cache: bool = True,
    settings: Optional[EngineSettings] = None,
) -> pd.DataFrame:
    """Load and merge multiple FRED series into a single daily macro DataFrame."""
    ids = list(series_ids) if series_ids is not None else list(FRED_SERIES.keys())
    frames = []
    for sid in ids:
        df = fetch_fred_macro(sid, use_cache=use_cache, settings=settings)
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, axis=1).sort_index()
    return merged
