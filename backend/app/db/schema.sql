CREATE TABLE IF NOT EXISTS etf_metadata (
    ticker VARCHAR(16) PRIMARY KEY,
    name VARCHAR(160) NOT NULL,
    category VARCHAR(80),
    expense_ratio NUMERIC(8, 6),
    currency VARCHAR(8) DEFAULT 'USD',
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS etf_prices_daily (
    id BIGSERIAL PRIMARY KEY,
    ticker VARCHAR(16) NOT NULL REFERENCES etf_metadata(ticker) ON DELETE CASCADE,
    trade_date DATE NOT NULL,
    open NUMERIC(14, 4),
    high NUMERIC(14, 4),
    low NUMERIC(14, 4),
    close NUMERIC(14, 4),
    adj_close NUMERIC(14, 4),
    volume BIGINT,
    UNIQUE (ticker, trade_date)
);

CREATE TABLE IF NOT EXISTS ml_etf_runs (
    id BIGSERIAL PRIMARY KEY,
    model_type VARCHAR(32) NOT NULL, -- regressor | classifier | kmeans
    target_variable VARCHAR(80) NOT NULL,
    as_of_date DATE NOT NULL,
    metric_name VARCHAR(40) NOT NULL,
    metric_value NUMERIC(12, 6),
    artifacts_path TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS etf_news (
    id BIGSERIAL PRIMARY KEY,
    ticker VARCHAR(16) NOT NULL REFERENCES etf_metadata(ticker) ON DELETE CASCADE,
    title TEXT NOT NULL,
    summary TEXT,
    url TEXT NOT NULL UNIQUE,
    source VARCHAR(120),
    published_at TIMESTAMPTZ,
    fetched_at TIMESTAMPTZ DEFAULT NOW(),
    impact_score NUMERIC(6, 3) DEFAULT 0
);
