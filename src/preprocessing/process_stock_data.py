from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import COMPANIES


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
    df["company"] = df["company"].astype(str).str.upper().str.strip()
    df = df[df["company"].isin(COMPANIES)].copy()
    if df.empty:
        raise ValueError("No rows remain after filtering stock data to the configured company universe.")
    missing_companies = [company for company in COMPANIES if company not in set(df["company"])]
    if missing_companies:
        print(f"  WARNING: Missing configured companies in raw stock data: {missing_companies}")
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

    # ── RSI (14-day momentum oscillator) ──────────────────────────────
    def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        return (100 - 100 / (1 + rs)).fillna(50.0)

    df["rsi_14"] = df.groupby("company")["Close"].transform(_rsi)

    # ── MACD signal line (12/26/9 EMA) ────────────────────────────────
    def _macd_signal(series: pd.Series) -> pd.Series:
        ema12 = series.ewm(span=12, min_periods=1).mean()
        ema26 = series.ewm(span=26, min_periods=1).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, min_periods=1).mean()
        return (macd_line - signal_line).fillna(0.0)  # MACD histogram

    df["macd"] = df.groupby("company")["Close"].transform(_macd_signal)

    # ── Daily volume change ────────────────────────────────────────────
    df["volume_change_1d"] = (
        df.groupby("company")["Volume"]
        .pct_change()
        .replace([np.inf, -np.inf], 0.0)
        .fillna(0.0)
    )

    scale_cols = required + [
        "return_1d", "volatility_7d", "moving_avg_7d",
        "market_return", "rsi_14", "macd", "volume_change_1d"
    ]
    df[scale_cols] = df[scale_cols].astype(float)
    # Removing destructive MinMaxScaler loop from Phase 2!
    # All features MUST remain in original distributions so they can be
    # inverted cleanly during inference. Scaling happens right before sequence building!
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    # Validate output columns
    expected = ["Date", "company", "Open", "High", "Low", "Close", "Volume",
                "return_1d", "volatility_7d", "moving_avg_7d", "market_return",
                "rsi_14", "macd", "volume_change_1d"]
    missing_final = [c for c in expected if c not in df.columns]
    if missing_final:
        raise RuntimeError(f"Processed output missing columns: {missing_final}")
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = process_stock_data()
    print(f"Saved processed stock data to: {path}")
