-- =============================================================================
-- Finance Intelligence Platform — DuckDB Schema
-- =============================================================================


-- -----------------------------------------------------------------------------
-- Table: macro_indicators
-- Stores time-series macroeconomic data fetched from the FRED API.
-- Each row represents a single indicator reading for a specific date.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS macro_indicators (
    date            DATE        NOT NULL,
    indicator_code  VARCHAR     NOT NULL,   -- FRED series ID, e.g. CPIAUCSL
    indicator_name  VARCHAR     NOT NULL,   -- Human-readable name, e.g. Consumer Price Index
    value           DOUBLE,
    frequency       VARCHAR,                -- e.g. monthly, quarterly, annual
    unit            VARCHAR,                -- e.g. percent, billions of dollars, index
    created_at      TIMESTAMP   DEFAULT current_timestamp,

    PRIMARY KEY (date, indicator_code)
);

-- Index to support fast filtering and aggregation by indicator code
CREATE INDEX IF NOT EXISTS idx_macro_indicator_code
    ON macro_indicators (indicator_code);


-- -----------------------------------------------------------------------------
-- Table: etf_prices
-- Stores daily OHLCV price data for tracked ETFs fetched via yfinance.
-- Each row represents one trading day for a single ETF ticker.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS etf_prices (
    date        DATE        NOT NULL,
    ticker      VARCHAR     NOT NULL,   -- ETF ticker symbol, e.g. XLF
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    adj_close   DOUBLE,
    volume      BIGINT,
    created_at  TIMESTAMP   DEFAULT current_timestamp,

    PRIMARY KEY (date, ticker)
);

-- Index to support fast filtering and time-series retrieval by ticker
CREATE INDEX IF NOT EXISTS idx_etf_prices_ticker
    ON etf_prices (ticker);


-- -----------------------------------------------------------------------------
-- Table: etf_metadata
-- Stores static reference data for each tracked ETF.
-- Each row describes one ETF: its ticker, full name, and sector classification.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS etf_metadata (
    ticker      VARCHAR     PRIMARY KEY,
    name        VARCHAR     NOT NULL,
    sector      VARCHAR     NOT NULL,
    created_at  TIMESTAMP   DEFAULT current_timestamp
);


-- =============================================================================
-- Seed Data: etf_metadata
-- =============================================================================
INSERT INTO etf_metadata (ticker, name, sector) VALUES
    ('XLF', 'Financial Select Sector SPDR Fund',    'Financials'),
    ('XLE', 'Energy Select Sector SPDR Fund',       'Energy'),
    ('XLK', 'Technology Select Sector SPDR Fund',   'Technology'),
    ('XLV', 'Health Care Select Sector SPDR Fund',  'Healthcare'),
    ('XLI', 'Industrial Select Sector SPDR Fund',   'Industrials')
ON CONFLICT (ticker) DO NOTHING;
