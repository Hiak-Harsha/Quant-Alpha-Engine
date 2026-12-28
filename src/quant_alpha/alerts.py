"""Opt-in Telegram / Discord webhook alerting with local SQLite audit log."""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from quant_alpha.config import DATA_CACHE_DIR, ensure_directories

logger = logging.getLogger(__name__)


def default_alerts_db_path() -> Path:
    ensure_directories()
    return DATA_CACHE_DIR / "alerts.db"


def _log_alert(event_type: str, title: str, message: str, delivered_to: str, db_path: Optional[Path] = None) -> None:
    path = Path(db_path) if db_path else default_alerts_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                event_type TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                delivered_to TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO alerts_log (ts, event_type, title, message, delivered_to) VALUES (?, ?, ?, ?, ?)",
            (time.time(), event_type, title, message, delivered_to),
        )


def dispatch_alert(
    event_type: str,
    title: str,
    message: str,
    db_path: Optional[Path] = None,
    timeout: int = 8,
) -> Dict[str, Any]:
    """Send an alert to configured Telegram/Discord webhooks and always record locally in SQLite."""
    delivered: List[str] = []
    errors: List[str] = []
    full_text = f"[{event_type}] {title}\n{message}"

    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json={"chat_id": tg_chat, "text": full_text[:3900]},
                timeout=timeout,
            )
            if r.status_code == 200:
                delivered.append("telegram")
            else:
                errors.append(f"telegram:{r.status_code}")
        except Exception as exc:
            errors.append(f"telegram:{exc}")

    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if discord_url:
        try:
            r = requests.post(
                discord_url,
                json={"content": full_text[:1900]},
                timeout=timeout,
            )
            if 200 <= r.status_code < 300:
                delivered.append("discord")
            else:
                errors.append(f"discord:{r.status_code}")
        except Exception as exc:
            errors.append(f"discord:{exc}")

    delivered_str = ",".join(delivered) if delivered else "local_only"
    try:
        _log_alert(event_type, title, message, delivered_str, db_path=db_path)
    except Exception as exc:
        logger.debug("Failed writing alert log: %s", exc)

    return {
        "event_type": event_type,
        "delivered": delivered,
        "mode": delivered_str,
        "errors": errors,
    }


def get_alerts_status(limit: int = 25, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Return configured alert channels and recent recorded alert history."""
    tg_ready = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())
    discord_ready = bool(os.environ.get("DISCORD_WEBHOOK_URL", "").strip())
    events: List[Dict[str, Any]] = []
    path = Path(db_path) if db_path else default_alerts_db_path()
    if path.exists():
        safe_limit = max(1, min(int(limit), 200))
        with sqlite3.connect(str(path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM alerts_log ORDER BY ts DESC LIMIT ?", (safe_limit,)).fetchall()
        events = [dict(r) for r in rows]
    return {
        "channels": {"telegram_configured": tg_ready, "discord_configured": discord_ready},
        "events": events,
    }
