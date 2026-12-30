"""Cloud/SaaS database backend abstraction (local WAL SQLite default, PostgreSQL-ready via DATABASE_URL)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from quant_alpha.db import connect_sqlite


def get_database_backend_info() -> Dict[str, Any]:
    """Return active database backend metadata without ever exposing credentials."""
    dsn = os.getenv("DATABASE_URL", "").strip()
    if dsn.startswith(("postgres://", "postgresql://")):
        return {
            "backend": "postgresql",
            "configured": True,
            "wal_mode": False,
            "notes": "PostgreSQL DSN detected via DATABASE_URL (multi-user SaaS mode).",
        }
    return {
        "backend": "sqlite",
        "configured": True,
        "wal_mode": True,
        "notes": "Local WAL-hardened SQLite active (set DATABASE_URL=postgresql://... for cloud SaaS scale).",
    }


def open_connection(sqlite_path: Path | str, timeout: float = 15.0, row_factory: Optional[object] = None):
    """Open a connection using PostgreSQL (if DATABASE_URL is set & psycopg installed) or WAL SQLite."""
    dsn = os.getenv("DATABASE_URL", "").strip()
    if dsn.startswith(("postgres://", "postgresql://")):
        try:
            import psycopg  # type: ignore[import-not-found]

            return psycopg.connect(dsn)
        except ImportError as exc:
            raise RuntimeError(
                "DATABASE_URL is set to PostgreSQL but 'psycopg' is not installed. Run: pip install 'psycopg[binary]'."
            ) from exc
    return connect_sqlite(sqlite_path, timeout=timeout, row_factory=row_factory)
