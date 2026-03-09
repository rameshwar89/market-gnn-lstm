from pathlib import Path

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

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "company"] + required).copy()

    scaler = MinMaxScaler()
    df[required] = scaler.fit_transform(df[required])
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = process_stock_data()
    print(f"Saved processed stock data to: {path}")
