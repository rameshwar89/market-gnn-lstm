import os
import sys
import time
import argparse
import concurrent.futures
import threading
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import COMPANIES, COMPANY_NEWS_QUERIES

STOCKS = COMPANIES
GDELT_ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"
ALPHAVANTAGE_ENDPOINT = "https://www.alphavantage.co/query"
HTTP_TIMEOUT_SECONDS = 30
HTTP_HEADERS = {"User-Agent": "market-gnn-lstm/1.0"}
GDELT_QUERIES = COMPANY_NEWS_QUERIES

# Threading locks
csv_lock = threading.Lock()
api_lock = threading.Lock()
last_request_time = 0.0

def _normalize_date(value: str | pd.Timestamp | None, label: str) -> pd.Timestamp:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Invalid {label} date: {value}")
    return pd.Timestamp(parsed).normalize()

def _parse_article_date(value: str | None) -> pd.Timestamp | None:
    if value is None:
        return None

    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None

    if getattr(parsed, "tzinfo", None) is not None:
        parsed = parsed.tz_convert(None)
    return pd.Timestamp(parsed).normalize()

def _resolve_stock_window(stock_path: Path, stocks: list[str]) -> tuple[pd.Timestamp, pd.Timestamp]:
    if not stock_path.exists():
        raise FileNotFoundError(
            f"Stock data not found at {stock_path}. Run the stock downloader first or pass start/end dates explicitly."
        )

    stock_df = pd.read_csv(stock_path, usecols=["Date", "company"])
    stock_df["Date"] = pd.to_datetime(stock_df["Date"], errors="coerce")
    stock_df["company"] = stock_df["company"].astype(str).str.upper()
    stock_df = stock_df[stock_df["company"].isin(stocks)]
    stock_df = stock_df.dropna(subset=["Date"])
    if stock_df.empty:
        raise RuntimeError("No stock dates were found for the requested companies.")

    return stock_df["Date"].min().normalize(), stock_df["Date"].max().normalize()

def _select_provider(provider: str) -> str:
    requested = (provider or "auto").strip().lower()
    if requested == "auto":
        requested = os.getenv("NEWS_PROVIDER", "gdelt").strip().lower() or "gdelt"

    if requested == "alphavantage":
        if not os.getenv("ALPHAVANTAGE_API_KEY"):
            raise RuntimeError(
                "NEWS_PROVIDER=alphavantage requires the ALPHAVANTAGE_API_KEY environment variable."
            )
        return requested
    if requested != "gdelt":
        raise ValueError("provider must be one of: auto, gdelt, alphavantage")
    return requested

def _request_json(session: requests.Session, url: str, params: dict, provider: str) -> dict:
    global last_request_time
    for attempt in range(4):
        try:
            # Enforce global rate limit: gap = workers × 1s = 1 true req/s across all threads
            with api_lock:
                now = time.time()
                elapsed = now - last_request_time
                if elapsed < 3.0:
                    time.sleep(3.0 - elapsed)
                last_request_time = time.time()

            response = session.get(url, params=params, timeout=HTTP_TIMEOUT_SECONDS, headers=HTTP_HEADERS)
            if response.status_code == 429:
                print(f"    Rate limit hit (429). Sleeping longer (15s)...")
                time.sleep(15.0)
                continue
            
            response.raise_for_status()
            
            if not response.text or not response.text.strip():
                return {}
                
            try:
                data = response.json()
            except Exception:
                return {}

            if provider == "alphavantage" and isinstance(data, dict):
                note = str(data.get("Note") or data.get("Information") or "").strip()
                if note and not data.get("feed"):
                    raise RuntimeError(note)

            return data if isinstance(data, dict) else {}
        except Exception as exc:
            if attempt == 3:
                raise
            wait_time = 2.0 * (attempt + 1)
            print(f"    Request failed ({exc}). Retrying in {wait_time}s...")
            time.sleep(wait_time)

    return {}


def _normalize_article(
    ticker: str,
    title: str | None,
    raw_date: str | None,
    provider: str,
    url: str | None = None,
    source: str | None = None,
) -> dict | None:
    headline = (title or "").strip()
    if not headline:
        return None

    article_date = _parse_article_date(raw_date)
    if article_date is None:
        return None

    return {
        "headline": headline,
        "Date": article_date.strftime("%Y-%m-%d"),
        "company": ticker,
        "provider": provider,
        "source": (source or "").strip(),
        "url": (url or "").strip(),
    }


def _fetch_gdelt_window(
    session: requests.Session,
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    limit: int,
) -> list[dict]:
    params = {
        "query": GDELT_QUERIES.get(ticker, ticker),
        "mode": "ArtList",
        "format": "json",
        "sort": "DateAsc",
        "maxrecords": limit,
        "startdatetime": start.strftime("%Y%m%d000000"),
        "enddatetime": end.strftime("%Y%m%d235959"),
    }
    payload = _request_json(session, GDELT_ENDPOINT, params, provider="gdelt")
    articles = payload.get("articles") or []

    records: list[dict] = []
    for article in articles:
        record = _normalize_article(
            ticker=ticker,
            title=article.get("title"),
            raw_date=article.get("seendate") or article.get("date") or article.get("published"),
            provider="gdelt",
            url=article.get("url"),
            source=article.get("domain"),
        )
        if record is not None:
            records.append(record)

    time.sleep(2.0)
    return records


def _fetch_alphavantage_window(
    session: requests.Session,
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    limit: int,
) -> list[dict]:
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": ticker,
        "time_from": start.strftime("%Y%m%dT000000"),
        "time_to": end.strftime("%Y%m%dT235959"),
        "sort": "EARLIEST",
        "limit": limit,
        "apikey": os.getenv("ALPHAVANTAGE_API_KEY", ""),
    }
    payload = _request_json(session, ALPHAVANTAGE_ENDPOINT, params, provider="alphavantage")
    articles = payload.get("feed") or []

    records: list[dict] = []
    for article in articles:
        record = _normalize_article(
            ticker=ticker,
            title=article.get("title"),
            raw_date=article.get("time_published"),
            provider="alphavantage",
            url=article.get("url"),
            source=article.get("source"),
        )
        if record is not None:
            records.append(record)

    time.sleep(1.0)
    return records


def _fetch_window_with_split(
    fetcher,
    session: requests.Session,
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    limit: int,
) -> list[dict]:
    records = fetcher(session, ticker, start, end, limit)
    span_days = (end - start).days
    if len(records) < limit or span_days <= 0:
        return records

    midpoint = start + pd.Timedelta(days=span_days // 2)
    left = _fetch_window_with_split(fetcher, session, ticker, start, midpoint, limit)
    right = _fetch_window_with_split(fetcher, session, ticker, midpoint + pd.Timedelta(days=1), end, limit)
    return left + right


def _iter_history_chunks(
    session: requests.Session,
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    provider: str,
):
    if provider == "alphavantage":
        fetcher = _fetch_alphavantage_window
        window_days = 90
        limit = 1000
    else:
        fetcher = _fetch_gdelt_window
        window_days = 14
        limit = 250

    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + pd.Timedelta(days=window_days - 1), end)
        yield cursor, chunk_end, _fetch_window_with_split(fetcher, session, ticker, cursor, chunk_end, limit)
        cursor = chunk_end + pd.Timedelta(days=1)


def _load_existing_news(output_path: Path) -> pd.DataFrame:
    if not output_path.exists():
        return pd.DataFrame(columns=["headline", "Date", "company", "provider", "source", "url"])

    try:
        existing = pd.read_csv(output_path)
    except Exception:
        return pd.DataFrame(columns=["headline", "Date", "company", "provider", "source", "url"])
        
    if existing.empty:
        return pd.DataFrame(columns=["headline", "Date", "company", "provider", "source", "url"])

    return existing


def _prepare_news_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    if frame.empty:
        return pd.DataFrame(columns=["headline", "Date", "company", "provider", "source", "url"])

    for col in ["provider", "source", "url"]:
        if col not in frame.columns:
            frame[col] = ""

    frame["headline"] = frame["headline"].astype(str).str.strip()
    frame["company"] = frame["company"].astype(str).str.upper().str.strip()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["headline", "Date", "company"])
    
    frame = frame[frame["headline"].ne("")]
    frame = frame[frame["company"].ne("")]
    
    frame["Date"] = frame["Date"].dt.strftime("%Y-%m-%d")
    frame = (
        frame.drop_duplicates(subset=["headline", "Date", "company"])
        .sort_values(["Date", "company", "headline"])
        .reset_index(drop=True)
    )
    return frame[["headline", "Date", "company", "provider", "source", "url"]]


def _write_news(df: pd.DataFrame, output_path: Path) -> None:
    prepared = _prepare_news_frame(df)
    with csv_lock:
        prepared.to_csv(output_path, index=False)


def _existing_bounds(existing: pd.DataFrame, ticker: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if existing.empty or "company" not in existing.columns:
        return None

    ticker_rows = existing.loc[existing["company"].astype(str).str.upper() == ticker].copy()
    if ticker_rows.empty:
        return None

    ticker_rows["Date"] = pd.to_datetime(ticker_rows["Date"], errors="coerce")
    ticker_rows = ticker_rows.dropna(subset=["Date"])
    if ticker_rows.empty:
        return None

    return ticker_rows["Date"].min().normalize(), ticker_rows["Date"].max().normalize()


def _missing_ranges(
    requested_start: pd.Timestamp,
    requested_end: pd.Timestamp,
    existing_bounds: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if existing_bounds is None:
        return [(requested_start, requested_end)]

    existing_start, existing_end = existing_bounds
    if existing_end < requested_start or existing_start > requested_end:
        return [(requested_start, requested_end)]

    ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if requested_start < existing_start:
        ranges.append((requested_start, existing_start - pd.Timedelta(days=1)))
    if existing_end < requested_end:
        ranges.append((existing_end + pd.Timedelta(days=1), requested_end))
    return [(start, end) for start, end in ranges if start <= end]


def fetch_news(
    stocks: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    provider: str = "auto",
    workers: int = 3,
) -> Path:
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    stock_path = (script_dir / "../../data/raw/stock_prices.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tickers = [ticker.upper() for ticker in (stocks or STOCKS)]
    provider_name = _select_provider(provider)

    if start is None or end is None:
        stock_start, stock_end = _resolve_stock_window(stock_path, tickers)
        requested_start = _normalize_date(start or stock_start, "start")
        requested_end = _normalize_date(end or stock_end, "end")
    else:
        requested_start = _normalize_date(start, "start")
        requested_end = _normalize_date(end, "end")

    if requested_end < requested_start:
        raise ValueError("The end date must be on or after the start date.")

    def _fetch_one_ticker(ticker):
        with requests.Session() as session:
            # Reload existing news inside thread to find missing ranges accurately
            with csv_lock:
                current_news = _load_existing_news(output_path)
                
            ticker_bounds = _existing_bounds(current_news, ticker)
            ranges = _missing_ranges(requested_start, requested_end, ticker_bounds)
            if not ranges:
                print(f"  {ticker}: historical news already covers {requested_start:%Y-%m-%d} to {requested_end:%Y-%m-%d}")
                return []

            for range_start, range_end in ranges:
                print(f"  {ticker}: fetching {provider_name} news for {range_start:%Y-%m-%d} to {range_end:%Y-%m-%d}")
                for chunk_start, chunk_end, records in _iter_history_chunks(
                    session=session, ticker=ticker, start=range_start, end=range_end, provider=provider_name
                ):
                    if records:
                        # IMPORTANT: Incremental Step-Saving
                        with csv_lock:
                            existing = _load_existing_news(output_path)
                            updated = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)
                            _write_news(updated, output_path)
                    print(f"    processed {ticker} {chunk_start:%Y-%m-%d} to {chunk_end:%Y-%m-%d}: {len(records)} headlines")
        return []

    print(f"  Starting incremental news fetch with {workers} parallel threads...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_fetch_one_ticker, t): t for t in tickers}
        concurrent.futures.wait(futures)

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill historical company news.")
    parser.add_argument("--workers", type=int, default=3, help="Number of parallel threads")
    args = parser.parse_args()
    path = fetch_news(workers=args.workers)
    print(f"Saved news headlines to: {path}")
