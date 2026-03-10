from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def process_stock_data() -> Path:
    script_dir = Path(__file__).resolve().parent
    input_path = (script_dir / "../../data/raw/stock_prices.csv").resolve()
    output_path = (script_dir / "../../data/processed/stock_processed.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "company"] + required).copy()
    df = df.sort_values(["company", "Date"]).reset_index(drop=True)

    df["return_1d"] = (
        df.groupby("company")["Close"]
        .pct_change()
        .replace([np.inf, -np.inf], 0.0)
        .fillna(0.0)
    )
    df["volatility_7d"] = (
        df.groupby("company")["return_1d"]
        .transform(lambda s: s.rolling(7, min_periods=1).std())
        .fillna(0.0)
    )
    df["moving_avg_7d"] = (
        df.groupby("company")["Close"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    df["market_return"] = df.groupby("Date")["return_1d"].transform("mean")

    scaler = MinMaxScaler()
    scale_cols = required + ["return_1d", "volatility_7d", "moving_avg_7d", "market_return"]
    df[scale_cols] = scaler.fit_transform(df[scale_cols])
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = process_stock_data()
    print(f"Saved processed stock data to: {path}")
