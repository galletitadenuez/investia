import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
import yfinance as yf
from dotenv import load_dotenv

load_dotenv("backend/.env")

US_ETFS = [
    ("VOO", "Vanguard S&P 500 ETF", "US Broad Market", 0.0003),
    ("SPY", "SPDR S&P 500 ETF Trust", "US Broad Market", 0.0009),
    ("ITOT", "iShares Core S&P Total US Stock Market ETF", "US Broad Market", 0.0003),
    ("QQQ", "Invesco QQQ Trust", "US Tech / Growth", 0.0020),
    ("VGT", "Vanguard Information Technology ETF", "US Tech / Growth", 0.0010),
    ("SCHD", "Schwab US Dividend Equity ETF", "US Dividends", 0.0006),
    ("VYM", "Vanguard High Dividend Yield ETF", "US Dividends", 0.0006),
    ("BND", "Vanguard Total Bond Market ETF", "US Bonds", 0.0003),
    ("AGG", "iShares Core US Aggregate Bond ETF", "US Bonds", 0.0003),
    ("IEF", "iShares 7-10 Year Treasury Bond ETF", "US Bonds", 0.0015),
    ("GLD", "SPDR Gold Shares", "Commodities", 0.0040),
    ("VNQ", "Vanguard Real Estate ETF", "Real Estate", 0.0012),
]


def get_connection():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("Falta DATABASE_URL en backend/.env")
    return psycopg2.connect(db_url)


def upsert_metadata(conn):
    now = datetime.now(timezone.utc)
    rows = [
        (ticker, name, category, expense_ratio, "USD", now)
        for ticker, name, category, expense_ratio in US_ETFS
    ]
    sql = """
        INSERT INTO etf_metadata (ticker, name, category, expense_ratio, currency, updated_at)
        VALUES %s
        ON CONFLICT (ticker) DO UPDATE SET
            name = EXCLUDED.name,
            category = EXCLUDED.category,
            expense_ratio = EXCLUDED.expense_ratio,
            currency = EXCLUDED.currency,
            updated_at = EXCLUDED.updated_at;
    """
    with conn.cursor() as cur:
        execute_values(cur, sql, rows)
    conn.commit()


def fetch_and_store_prices(conn, period: str = "2y"):
    tickers = [t[0] for t in US_ETFS]
    data = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=False,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    records = []
    for ticker in tickers:
        if ticker not in data.columns.get_level_values(0):
            continue
        df = data[ticker].dropna(subset=["Close"]).copy()
        for idx, row in df.iterrows():
            trade_date = idx.date()
            open_v = None if pd.isna(row.get("Open")) else float(row["Open"])
            high_v = None if pd.isna(row.get("High")) else float(row["High"])
            low_v = None if pd.isna(row.get("Low")) else float(row["Low"])
            close_v = None if pd.isna(row.get("Close")) else float(row["Close"])
            adj_v = None if pd.isna(row.get("Adj Close")) else float(row["Adj Close"])
            vol_raw = row.get("Volume")
            vol_v = None if pd.isna(vol_raw) else int(vol_raw)
            if close_v is None or not np.isfinite(close_v):
                continue
            records.append((ticker, trade_date, open_v, high_v, low_v, close_v, adj_v, vol_v))

    sql = """
        INSERT INTO etf_prices_daily (
            ticker, trade_date, open, high, low, close, adj_close, volume
        )
        VALUES %s
        ON CONFLICT (ticker, trade_date) DO UPDATE SET
            open = EXCLUDED.open,
            high = EXCLUDED.high,
            low = EXCLUDED.low,
            close = EXCLUDED.close,
            adj_close = EXCLUDED.adj_close,
            volume = EXCLUDED.volume;
    """
    with conn.cursor() as cur:
        execute_values(cur, sql, records, page_size=1000)
    conn.commit()
    return len(records)


def main():
    conn = get_connection()
    try:
        upsert_metadata(conn)
        count = fetch_and_store_prices(conn, period="2y")
        print(f"OK: {len(US_ETFS)} ETFs en metadata y {count} filas de precios guardadas.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
