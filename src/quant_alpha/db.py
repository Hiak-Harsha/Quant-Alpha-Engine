"""Shared SQLite hardening helpers and repository configuration."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional


def configure_sqlite_conn(conn: sqlite3.Connection, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    """Apply production-grade SQLite pragmas for safe concurrent read/write access."""
    try:
        conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA cache_size = -16000")  # ~16 MB page cache
    except sqlite3.Error:
        # Fallback cleanly if running against an older or read-only filesystem
        pass
    return conn


def connect_sqlite(db_path: Path | str, timeout: float = 15.0, row_factory: Optional[object] = None) -> sqlite3.Connection:
    """Open a WAL-hardened SQLite connection."""
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    if row_factory is not None:
        conn.row_factory = row_factory  # type: ignore[assignment]
    return configure_sqlite_conn(conn)
