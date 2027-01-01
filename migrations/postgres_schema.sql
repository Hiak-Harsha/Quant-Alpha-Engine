-- Quant Alpha Engine — Complete Idempotent PostgreSQL Schema (12 Tables)
-- Matches live SQLite schemas 1:1 across all 6 databases.
-- Apply via: psql "$DATABASE_URL" -f migrations/postgres_schema.sql

-- =====================================================================
-- 1. paper_trading/paper_ledger.db (5 tables)
-- =====================================================================

CREATE TABLE IF NOT EXISTS sim_accounts (
    account_id TEXT PRIMARY KEY,
    owner_name TEXT NOT NULL,
    starting_cash DOUBLE PRECISION NOT NULL,
    cash_balance DOUBLE PRECISION NOT NULL,
    created_at_utc TEXT NOT NULL,
    market TEXT NOT NULL DEFAULT 'INDIA',
    currency TEXT NOT NULL DEFAULT 'INR'
);

CREATE TABLE IF NOT EXISTS sim_positions (
    account_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    qty DOUBLE PRECISION NOT NULL,
    avg_entry_price DOUBLE PRECISION NOT NULL,
    total_fees_paid DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    stop_loss DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    take_profit DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    opened_at_utc TEXT NOT NULL,
    signal_verdict TEXT NOT NULL DEFAULT '',
    signal_ret_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    PRIMARY KEY (account_id, ticker)
);

CREATE TABLE IF NOT EXISTS sim_orders (
    id BIGSERIAL PRIMARY KEY,
    account_id TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    bar_date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    qty DOUBLE PRECISION NOT NULL,
    fill_price DOUBLE PRECISION NOT NULL,
    notional DOUBLE PRECISION NOT NULL,
    brokerage DOUBLE PRECISION NOT NULL,
    stt DOUBLE PRECISION NOT NULL,
    stamp_duty DOUBLE PRECISION NOT NULL,
    exchange_sebi DOUBLE PRECISION NOT NULL,
    gst DOUBLE PRECISION NOT NULL,
    dp_charge DOUBLE PRECISION NOT NULL,
    total_fee DOUBLE PRECISION NOT NULL,
    realized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    signal_verdict TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_sim_orders_acct_ts
    ON sim_orders (account_id, timestamp_utc DESC);

CREATE TABLE IF NOT EXISTS sim_equity_snapshots (
    account_id TEXT NOT NULL,
    snap_date TEXT NOT NULL,
    recorded_at_utc TEXT NOT NULL,
    cash_balance DOUBLE PRECISION NOT NULL,
    market_value DOUBLE PRECISION NOT NULL,
    total_equity DOUBLE PRECISION NOT NULL,
    unrealized_pnl DOUBLE PRECISION NOT NULL,
    realized_pnl DOUBLE PRECISION NOT NULL,
    total_fees_paid DOUBLE PRECISION NOT NULL,
    net_return_pct DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (account_id, snap_date)
);

CREATE TABLE IF NOT EXISTS paper_predictions (
    id BIGSERIAL PRIMARY KEY,
    logged_at_utc TEXT NOT NULL,
    ticker TEXT NOT NULL,
    horizon_name TEXT NOT NULL,
    forecast_horizon INTEGER NOT NULL,
    as_of_timestamp TEXT NOT NULL,
    entry_price DOUBLE PRECISION NOT NULL,
    verdict TEXT NOT NULL,
    direction INTEGER NOT NULL,
    quant_expected_ret_pct DOUBLE PRECISION NOT NULL,
    composite_expected_ret_pct DOUBLE PRECISION NOT NULL,
    prob_up_pct DOUBLE PRECISION NOT NULL,
    model_agreement_pct DOUBLE PRECISION NOT NULL,
    suggested_allocation_pct DOUBLE PRECISION NOT NULL,
    stop_loss_price DOUBLE PRECISION NOT NULL,
    take_profit_price DOUBLE PRECISION NOT NULL,
    garch_ann_vol_pct DOUBLE PRECISION NOT NULL,
    regime_label TEXT NOT NULL,
    news_sentiment DOUBLE PRECISION NOT NULL,
    cost_hurdle_pct DOUBLE PRECISION NOT NULL,
    model_preds_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    exit_timestamp TEXT,
    exit_price DOUBLE PRECISION,
    actual_asset_ret_pct DOUBLE PRECISION,
    direction_correct INTEGER,
    gross_strategy_ret_pct DOUBLE PRECISION,
    net_strategy_ret_pct DOUBLE PRECISION,
    risk_managed_ret_pct DOUBLE PRECISION,
    allocated_hold_pnl_pct DOUBLE PRECISION,
    allocated_risk_pnl_pct DOUBLE PRECISION,
    barrier_outcome TEXT,
    mfe_pct DOUBLE PRECISION,
    mae_pct DOUBLE PRECISION,
    evaluated_at_utc TEXT,
    model_version TEXT,
    top_drivers_json TEXT,
    headlines_json TEXT,
    review_note TEXT,
    error_tag TEXT,
    UNIQUE (ticker, horizon_name, as_of_timestamp)
);

CREATE INDEX IF NOT EXISTS idx_pred_date_horizon
    ON paper_predictions (as_of_timestamp DESC, horizon_name);
CREATE INDEX IF NOT EXISTS idx_pred_ticker_date
    ON paper_predictions (ticker, as_of_timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_pred_status_horizon
    ON paper_predictions (status, horizon_name);

-- =====================================================================
-- 2. data_cache/esg/esg_ratings.db (1 table)
-- =====================================================================

CREATE TABLE IF NOT EXISTS esg_ratings (
    ticker TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    source TEXT NOT NULL,
    env_score DOUBLE PRECISION,
    soc_score DOUBLE PRECISION,
    gov_score DOUBLE PRECISION,
    total_score DOUBLE PRECISION,
    controversy_level DOUBLE PRECISION,
    ingested_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (ticker, as_of_date, source)
);

CREATE INDEX IF NOT EXISTS idx_esg_ticker_date
    ON esg_ratings (ticker, as_of_date DESC);

-- =====================================================================
-- 3. data_cache/news_history.db (1 table)
-- =====================================================================

CREATE TABLE IF NOT EXISTS news_events (
    id BIGSERIAL PRIMARY KEY,
    recorded_ts DOUBLE PRECISION NOT NULL,
    published_at TEXT,
    ticker TEXT,
    source TEXT,
    title TEXT UNIQUE,
    sentiment DOUBLE PRECISION,
    event_tags TEXT
);

CREATE INDEX IF NOT EXISTS idx_news_ticker_published
    ON news_events (ticker, published_at DESC);

-- =====================================================================
-- 4. data_cache/fundamentals/fundamentals.db (1 table)
-- =====================================================================

CREATE TABLE IF NOT EXISTS fundamentals (
    ticker TEXT PRIMARY KEY,
    short_name TEXT,
    sector TEXT,
    industry TEXT,
    currency TEXT,
    market_cap DOUBLE PRECISION,
    pe_trailing DOUBLE PRECISION,
    pe_forward DOUBLE PRECISION,
    pb_ratio DOUBLE PRECISION,
    ev_to_ebitda DOUBLE PRECISION,
    roe_pct DOUBLE PRECISION,
    debt_to_equity DOUBLE PRECISION,
    current_ratio DOUBLE PRECISION,
    profit_margin_pct DOUBLE PRECISION,
    operating_margin_pct DOUBLE PRECISION,
    revenue_growth_pct DOUBLE PRECISION,
    earnings_growth_pct DOUBLE PRECISION,
    dividend_yield_pct DOUBLE PRECISION,
    free_cash_flow DOUBLE PRECISION,
    beta DOUBLE PRECISION,
    fifty_two_week_high DOUBLE PRECISION,
    fifty_two_week_low DOUBLE PRECISION,
    avg_volume DOUBLE PRECISION,
    updated_ts DOUBLE PRECISION NOT NULL
);

-- =====================================================================
-- 5. data_cache/autotrain_history.db (1 table)
-- =====================================================================

CREATE TABLE IF NOT EXISTS autotrain_events (
    id BIGSERIAL PRIMARY KEY,
    ts DOUBLE PRECISION NOT NULL,
    horizon TEXT NOT NULL,
    verdict TEXT NOT NULL,
    promoted INTEGER NOT NULL,
    ic_delta DOUBLE PRECISION,
    sharpe_delta DOUBLE PRECISION,
    alpha_delta_pct DOUBLE PRECISION,
    reasons TEXT,
    champion_json TEXT,
    challenger_json TEXT
);

-- =====================================================================
-- 6. data_cache/pit_store.db (3 tables)
-- =====================================================================

CREATE TABLE IF NOT EXISTS ohlcv_pit (
    ticker TEXT NOT NULL,
    bar_date TEXT NOT NULL,
    source TEXT NOT NULL,
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION NOT NULL,
    volume DOUBLE PRECISION,
    ingested_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (ticker, bar_date, source)
);

CREATE INDEX IF NOT EXISTS idx_ohlcv_pit_ticker_date
    ON ohlcv_pit (ticker, bar_date DESC);

CREATE TABLE IF NOT EXISTS delivery_volume (
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    source TEXT NOT NULL,
    traded_qty DOUBLE PRECISION,
    delivery_qty DOUBLE PRECISION,
    delivery_pct DOUBLE PRECISION,
    ingested_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (ticker, trade_date, source)
);

CREATE TABLE IF NOT EXISTS universe_membership (
    universe TEXT NOT NULL,
    ticker TEXT NOT NULL,
    effective_from TEXT NOT NULL,
    effective_to TEXT,
    PRIMARY KEY (universe, ticker, effective_from)
);
