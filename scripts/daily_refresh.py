"""Automated daily scan, news history & prediction archive refresher for Quant Alpha Engine.

Runs `scan_market_predictions` directly in-process (no HTTP timeouts, shares cached
parquet bars across universes) and is invoked by Windows Task Scheduler:
  - QuantAlphaEngine_DailyRefresh    (16:15 IST after NSE close)
  - QuantAlphaEngine_USCloseRefresh  (03:00 IST after US close)
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
LOGS_DIR = ROOT_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "daily_refresh.log"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

TARGETS = [
    ("next_day", "india_market_gold_silver"),
    ("next_day", "india_nifty100_growth"),
    ("next_day", "india_it_leaders"),
    ("next_day", "us_equities"),
    ("next_day", "diversified_all"),
    ("swing", "india_market_gold_silver"),
    ("swing", "us_equities"),
    ("swing", "diversified_all"),
    ("longterm", "india_market_gold_silver"),
    ("intraday", "india_market_gold_silver"),
    ("intraday", "us_equities"),
    ("intraday", "diversified_all"),
]


def _log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}\n"
    with open(LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(line)
    print(line, end="", flush=True)


def main() -> int:
    from quant_alpha.config import UNIVERSES
    from quant_alpha.data.news_feed import fetch_all_news
    from quant_alpha.features.sentiment import score_news_dataframe
    from quant_alpha.features.shock_events import record_news_events
    from quant_alpha.paper.ledger import log_paper_signals
    from quant_alpha.predictor import scan_market_predictions

    _log(f"Starting in-process daily refresh for {len(TARGETS)} targets")
    failures = 0

    for horizon, universe in TARGETS:
        try:
            out = scan_market_predictions(
                horizon_name=horizon,
                universe_name=universe,
                include_trending=False,
                use_cache=True,
            )
            df = out.scan_df
            as_of_max = str(df["as_of"].max()) if (df is not None and not df.empty and "as_of" in df.columns) else None
            _log(f"OK scan {horizon}/{universe}: rows={len(df) if df is not None else 0}, latest_as_of={as_of_max}")
        except Exception as exc:
            failures += 1
            _log(f"FAIL scan {horizon}/{universe}: {exc}")

    # Persist today's fresh scored news into SQLite history & update Live E/S/G News Proxy
    try:
        from quant_alpha.data.esg_feed import ingest_live_news_esg_proxy

        tickers = list(
            dict.fromkeys(
                list(UNIVERSES["india_market_gold_silver"])
                + list(UNIVERSES["india_nifty100_growth"][:20])
                + list(UNIVERSES["us_equities"][:15])
            )
        )
        scored = score_news_dataframe(fetch_all_news(tickers, use_cache=False))
        inserted = record_news_events(scored)
        esg_upserted = ingest_live_news_esg_proxy(scored)
        _log(
            f"OK news+ESG sync: scored={len(scored)}, newly_inserted={inserted}, esg_proxy_upserted={esg_upserted}"
        )
    except Exception as exc:
        failures += 1
        _log(f"FAIL news+ESG sync: {exc}")

    # Auto-freeze today's live predictions into the archive (zero hindsight bias)
    try:
        events = log_paper_signals(
            tickers=list(UNIVERSES["india_market_gold_silver"]),
            horizons=["next_day"],
            universe_name="india_market_gold_silver",
            use_cache=True,
        )
        _log(f"OK daily prediction archive: events={len(events)}")
    except Exception as exc:
        failures += 1
        _log(f"FAIL daily prediction archive: {exc}")

    _log(f"Daily refresh finished (failures={failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
