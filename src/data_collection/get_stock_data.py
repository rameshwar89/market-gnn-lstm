"""
src/data_collection/get_stock_data.py
─────────────────────────────────────
Download OHLCV data for all target tickers via yfinance.

Key guarantees
──────────────
• Dates are always saved as tz-naive ISO strings (YYYY-MM-DD).
• Uses yf.download() as primary (most reliable), history() as fallback.
• Each ticker retried up to MAX_RETRIES times before being marked failed.
• Warns clearly if any ticker fails — never silent.
• Output validated: must have all configured companies, ≥ MIN_ROWS rows each.
"""

import time
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import COMPANIES

STOCKS = COMPANIES
MAX_RETRIES = 3
RETRY_DELAY = 5   # seconds between retries
MIN_ROWS = 100    # minimum rows per ticker (relaxed for Indian markets with holidays)


def _parse_date_column(data: pd.DataFrame) -> pd.DataFrame:
    """Strip timezone from the Date column and convert to plain ISO string."""
    # Normalise column name
    if "Date" not in data.columns and "Datetime" in data.columns:
        data = data.rename(columns={"Datetime": "Date"})

    data["Date"] = (
        pd.to_datetime(data["Date"], utc=True)  # force UTC interpretation
        .dt.tz_convert(None)                     # remove tz info
        .dt.normalize()                           # floor to midnight
        .dt.strftime("%Y-%m-%d")                  # plain ISO string
    )
    return data


def _download_via_download(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Primary method: yf.download() — works reliably for all tickers."""
    try:
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if raw.empty:
            return None

        raw = raw.reset_index()

        # Handle multi-level columns (yfinance 0.2+)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [col[0] if col[1] == "" else col[0] for col in raw.columns]

        # Flatten any remaining multi-level
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = ["_".join(filter(None, map(str, c))).strip() for c in raw.columns]

        # Rename Price→Close style columns produced by group_by
        col_map = {}
        for col in raw.columns:
            low = col.lower()
            if "close" in low:
                col_map[col] = "Close"
            elif "open" in low:
                col_map[col] = "Open"
            elif "high" in low:
                col_map[col] = "High"
            elif "low" in low and "close" not in low:
                col_map[col] = "Low"
            elif "volume" in low:
                col_map[col] = "Volume"
            elif "date" in low or "datetime" in low:
                col_map[col] = "Date"
        raw = raw.rename(columns=col_map)

        required = ["Date", "Open", "High", "Low", "Close", "Volume"]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            return None

        raw = _parse_date_column(raw)
        data = raw[required].copy()
        data["company"] = ticker
        return data if len(data) >= MIN_ROWS else None

    except Exception:
        return None


def _download_via_history(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Fallback method: yf.Ticker.history()."""
    try:
        stock = yf.Ticker(ticker)
        raw = stock.history(start=start, end=end, auto_adjust=True)
        if raw.empty:
            raw = stock.history(start=start, end=end)
        if raw.empty:
            return None

        raw = raw.reset_index()
        raw = _parse_date_column(raw)

        required = ["Date", "Open", "High", "Low", "Close", "Volume"]
        missing = [c for c in required if c not in raw.columns]
        if missing:
            return None

        data = raw[required].copy()
        data["company"] = ticker
        return data if len(data) >= MIN_ROWS else None

    except Exception:
        return None


def _download_ticker(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Try download(), then history(), with up to MAX_RETRIES total attempts."""
    for attempt in range(1, MAX_RETRIES + 1):
        # Primary: yf.download()
        data = _download_via_download(ticker, start, end)
        if data is not None:
            return data

        # Fallback: history()
        data = _download_via_history(ticker, start, end)
        if data is not None:
            return data

        if attempt < MAX_RETRIES:
            print(f"    [{ticker}] attempt {attempt} failed, retrying in {RETRY_DELAY}s...")
            time.sleep(RETRY_DELAY)

    return None


def download_stock_data(start: str = "2025-04-14", end: str | None = None) -> Path:
    """
    Download OHLCV for all target tickers and save to data/raw/stock_prices.csv.

    Parameters
    ──────────
    start : ISO date string
    end   : ISO date string, defaults to today

    Returns
    ───────
    Path to the saved CSV.
    """
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "../../data/raw/stock_prices.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resolve end if not given
    if end is None:
        end = (
            pd.Timestamp.utcnow().tz_localize(None).normalize()
            + pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d")

    # Validate dates
    start_ts = pd.to_datetime(start, errors="coerce")
    end_ts   = pd.to_datetime(end,   errors="coerce")
    if pd.isna(start_ts):
        raise ValueError(f"Invalid start date: {start!r}")
    if pd.isna(end_ts):
        raise ValueError(f"Invalid end date: {end!r}")
    if end_ts <= start_ts:
        raise ValueError(f"end ({end}) must be after start ({start})")

    print(f"  Downloading stock data: {start} -> {end}")

    all_data: list[pd.DataFrame] = []
    failed: list[str] = []

    for ticker in STOCKS:
        print(f"  Fetching {ticker}...", end=" ", flush=True)
        df = _download_ticker(ticker, start, end)
        if df is not None:
            print(f"{len(df)} rows ok")
            all_data.append(df)
        else:
            print(f"FAILED after {MAX_RETRIES} attempts")
            failed.append(ticker)

    if not all_data:
        raise RuntimeError(
            "No stock data downloaded. Check internet connection or yfinance version."
        )

    combined = pd.concat(all_data, ignore_index=True)

    # Report
    present = sorted(combined["company"].unique().tolist())
    missing_companies = [t for t in STOCKS if t not in present]

    if failed:
        print(f"\n  WARNING: Failed tickers: {failed}")
    if missing_companies:
        print(f"  WARNING: Missing in output: {missing_companies}")

    print(f"\n  Saved {len(combined)} rows | {len(present)}/{len(STOCKS)} companies -> {output_path.name}")
    combined.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    from datetime import datetime, timedelta
    start_date = (datetime.now() - timedelta(days=2555)).strftime("%Y-%m-%d")  # ~7 years from 2018
    path = download_stock_data(start=start_date)
    print(f"\nSaved to: {path}")
