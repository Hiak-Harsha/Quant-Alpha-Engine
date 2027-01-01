"""Idempotent SQLite -> PostgreSQL migration CLI for Quant Alpha Engine (12 tables across 6 DBs).

Usage:
  python scripts/migrate_sqlite_to_postgres.py --dry-run
  python scripts/migrate_sqlite_to_postgres.py --dsn "$DATABASE_URL"
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_SQL_PATH = PROJECT_ROOT / "migrations" / "postgres_schema.sql"

# (relative_sqlite_path, table_name, conflict_target_or_none, skip_pk_col)
MIGRATION_PLAN: List[Tuple[str, str, Optional[str], Optional[str]]] = [
    ("paper_trading/paper_ledger.db", "sim_accounts", "(account_id)", None),
    ("paper_trading/paper_ledger.db", "sim_positions", "(account_id, ticker)", None),
    ("paper_trading/paper_ledger.db", "sim_orders", None, "id"),
    ("paper_trading/paper_ledger.db", "sim_equity_snapshots", "(account_id, snap_date)", None),
    ("paper_trading/paper_ledger.db", "paper_predictions", "(ticker, horizon_name, as_of_timestamp)", "id"),
    ("data_cache/esg/esg_ratings.db", "esg_ratings", "(ticker, as_of_date, source)", None),
    ("data_cache/news_history.db", "news_events", "(title)", "id"),
    ("data_cache/fundamentals/fundamentals.db", "fundamentals", "(ticker)", None),
    ("data_cache/autotrain_history.db", "autotrain_events", None, "id"),
    ("data_cache/pit_store.db", "ohlcv_pit", "(ticker, bar_date, source)", None),
    ("data_cache/pit_store.db", "delivery_volume", "(ticker, trade_date, source)", None),
    ("data_cache/pit_store.db", "universe_membership", "(universe, ticker, effective_from)", None),
]


def _read_sqlite_table(db_path: Path, table: str, skip_col: Optional[str]) -> Tuple[List[str], List[tuple]]:
    conn = sqlite3.connect(str(db_path))
    try:
        cols_info = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        cols = [str(r[1]) for r in cols_info if str(r[1]) != skip_col]
        col_sql = ", ".join(f'"{c}"' for c in cols)
        rows = conn.execute(f'SELECT {col_sql} FROM "{table}"').fetchall()
        return cols, rows
    finally:
        conn.close()


def run_migration(dsn: Optional[str], dry_run: bool = False, batch_size: int = 1000) -> int:
    if not SCHEMA_SQL_PATH.exists():
        print(f"ERROR: Schema file not found: {SCHEMA_SQL_PATH}", file=sys.stderr)
        return 1

    total_rows = 0
    if dry_run:
        print("=== DRY RUN: SQLite -> PostgreSQL Migration Plan ===")
        print(f"Schema DDL: {SCHEMA_SQL_PATH} ({SCHEMA_SQL_PATH.stat().st_size:,} bytes)")
        for rel_path, table, conflict, skip_col in MIGRATION_PLAN:
            db_path = PROJECT_ROOT / rel_path
            if not db_path.exists():
                print(f"  SKIP  {table:24s} <- {rel_path} (file missing)")
                continue
            cols, rows = _read_sqlite_table(db_path, table, skip_col)
            total_rows += len(rows)
            print(
                f"  READY {table:24s} <- {rel_path} | cols={len(cols):2d} | rows={len(rows):6d} | conflict={conflict or 'append'}"
            )
        print(f"=== TOTAL ROWS READY TO MIGRATE: {total_rows:,} ===")
        return 0

    if not dsn or not dsn.startswith(("postgres://", "postgresql://")):
        print("ERROR: Provide a valid PostgreSQL DSN via --dsn or DATABASE_URL.", file=sys.stderr)
        return 1

    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError:
        print("ERROR: psycopg is not installed. Run: pip install 'psycopg[binary]'", file=sys.stderr)
        return 1

    schema_sql = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
    with psycopg.connect(dsn) as pg_conn:
        with pg_conn.cursor() as cur:
            cur.execute(schema_sql)
            for rel_path, table, conflict, skip_col in MIGRATION_PLAN:
                db_path = PROJECT_ROOT / rel_path
                if not db_path.exists():
                    print(f"  SKIP  {table} ({rel_path} missing)")
                    continue
                cols, rows = _read_sqlite_table(db_path, table, skip_col)
                if not rows:
                    print(f"  EMPTY {table} (0 rows)")
                    continue
                col_sql = ", ".join(f'"{c}"' for c in cols)
                placeholders = ", ".join(["%s"] * len(cols))
                conflict_sql = f" ON CONFLICT {conflict} DO NOTHING" if conflict else ""
                insert_sql = f'INSERT INTO "{table}" ({col_sql}) VALUES ({placeholders}){conflict_sql}'
                for start in range(0, len(rows), batch_size):
                    cur.executemany(insert_sql, rows[start : start + batch_size])
                total_rows += len(rows)
                print(f"  DONE  {table:24s} migrated {len(rows):,} rows (conflict={conflict or 'append'})")
        pg_conn.commit()
    print(f"=== MIGRATION COMPLETE: {total_rows:,} rows processed ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate Quant Alpha SQLite databases to PostgreSQL.")
    parser.add_argument("--dsn", default=os.getenv("DATABASE_URL", ""), help="PostgreSQL DSN (defaults to $DATABASE_URL)")
    parser.add_argument("--dry-run", action="store_true", help="Validate tables and row counts without writing")
    parser.add_argument("--batch-size", type=int, default=1000, help="Insert batch size")
    args = parser.parse_args()
    return run_migration(dsn=args.dsn, dry_run=args.dry_run, batch_size=max(1, args.batch_size))


if __name__ == "__main__":
    raise SystemExit(main())
