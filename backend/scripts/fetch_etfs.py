from pathlib import Path
import yfinance as yf

ETF_TICKERS = [
    "SPY", "QQQ", "VTI", "IWM", "DIA",
    "XLF", "XLK", "XLV", "XLE", "XLI",
    "SCHD", "VIG", "BND", "GLD", "VNQ",
]

def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)

    df = yf.download(
        tickers=ETF_TICKERS,
        period="2y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=False,
    )
    csv_path = out_dir / "us_etfs_2y.csv"
    df.to_csv(csv_path)
    print(f"Guardado en {csv_path} (filas: {len(df)})")

if __name__ == "__main__":
    main()
