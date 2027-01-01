-- Quant Alpha Engine — Idempotent PostgreSQL Schema for Public/SaaS Scale
-- Apply via: psql "$DATABASE_URL" -f migrations/postgres_schema.sql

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

CREATE TABLE IF NOT EXISTS news_events (
    event_id TEXT PRIMARY KEY,
    published_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    source TEXT,
    title TEXT NOT NULL,
    sentiment DOUBLE PRECISION,
    event_tags TEXT,
    ingested_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_news_ticker_published
    ON news_events (ticker, published_at DESC);

CREATE TABLE IF NOT EXISTS fundamentals (
    ticker TEXT PRIMARY KEY,
    short_name TEXT,
    sector TEXT,
    industry TEXT,
    currency TEXT,
    market_cap DOUBLE PRECISION,
    trailing_pe DOUBLE PRECISION,
    forward_pe DOUBLE PRECISION,
    pb_ratio DOUBLE PRECISION,
    roe_pct DOUBLE PRECISION,
    roa_pct DOUBLE PRECISION,
    debt_to_equity DOUBLE PRECISION,
    revenue_growth_pct DOUBLE PRECISION,
    earnings_growth_pct DOUBLE PRECISION,
    profit_margin_pct DOUBLE PRECISION,
    operating_margin_pct DOUBLE PRECISION,
    dividend_yield_pct DOUBLE PRECISION,
    free_cashflow DOUBLE PRECISION,
    beta DOUBLE PRECISION,
    updated_at DOUBLE PRECISION NOT NULL
);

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
