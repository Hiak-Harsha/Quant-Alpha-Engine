"""Automated daily scan & news history refresher for Quant Alpha Engine.

Invoked daily by Windows Task Scheduler (`QuantAlphaEngine_DailyRefresh`) after
NSE market close (16:15 IST) so snapshots never stay stuck on previous days.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "daily_refresh.log"

BASE_URL = os.getenv("QUANT_ALPHA_URL", "http://127.0.0.1:8001")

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


def _fetch_json(url: str, timeout: int = 180) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    _log(f"Starting daily refresh against {BASE_URL}")
    failures = 0

    for horizon, universe in TARGETS:
        qs = urllib.parse.urlencode({"horizon": horizon, "universe": universe, "refresh": "true"})
        url = f"{BASE_URL}/api/scan?{qs}"
        try:
            data = _fetch_json(url, timeout=240)
            latest_as_of = data.get("latest_as_of")
            rows = len(data.get("scan_rows") or [])
            _log(f"OK scan {horizon}/{universe}: rows={rows}, latest_as_of={latest_as_of}")
        except Exception as exc:
            failures += 1
            _log(f"FAIL scan {horizon}/{universe}: {exc}")

    # Persist today's scored news into SQLite history (with fixed sentiment_score extraction)
    try:
        data = _fetch_json(f"{BASE_URL}/api/v1/news/history?limit=100", timeout=60)
        count = len(data.get("events") or data.get("rows") or [])
        _log(f"OK news history sync: returned={count}")
    except Exception as exc:
        failures += 1
        _log(f"FAIL news history sync: {exc}")

    # Auto-freeze today's live predictions into the archive (zero hindsight bias)
    try:
        req = urllib.request.Request(
            f"{BASE_URL}/api/paper/log-signals?horizon=next_day&universe=india_nifty100_growth",
            method="POST",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        _log(f"OK daily prediction archive: {res}")
    except Exception as exc:
        failures += 1
        _log(f"FAIL daily prediction archive: {exc}")

    _log(f"Daily refresh finished (failures={failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
