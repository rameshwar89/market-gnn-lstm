from pathlib import Path

import pandas as pd
import yfinance as yf

STOCKS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]


def download_stock_data(start: str = "2018-01-01", end: str = "2024-01-01") -> Path:
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "../../data/raw/stock_prices.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_data = []
    for ticker in STOCKS:
        data = yf.download(ticker, start=start, end=end, progress=False)
        if data.empty:
            continue
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(-1)
        data = data.reset_index()
        data = data[["Date", "Open", "High", "Low", "Close", "Volume"]]
        data["company"] = ticker
        all_data.append(data)

    if not all_data:
        raise RuntimeError("No stock data was downloaded. Check internet or ticker symbols.")

    df = pd.concat(all_data, ignore_index=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = download_stock_data()
    print(f"Saved stock data to: {path}")
