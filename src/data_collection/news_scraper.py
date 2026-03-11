import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

STOCKS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]


def fetch_news(stocks: list[str] | None = None) -> Path:
    """Fetch labeled news headlines from yfinance for each ticker.

    The output CSV contains three columns:
      - headline : article title
      - Date     : publication date (YYYY-MM-DD, UTC)
      - company  : ticker symbol the article was fetched under
    """
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tickers = stocks or STOCKS
    records: list[dict] = []

    for ticker in tickers:
        try:
            news_items = yf.Ticker(ticker).news or []
        except Exception:
            news_items = []

        for item in news_items:
            # yfinance ≥0.2.x nests article data under item['content'];
            # older versions expose fields at the top level — handle both.
            content = item.get("content") or item
            title = (content.get("title") or "").strip()
            if not title:
                continue
            # Prefer ISO pubDate (new API), fall back to Unix providerPublishTime
            pub_date = content.get("pubDate") or content.get("displayTime")
            if pub_date:
                try:
                    date = datetime.datetime.strptime(pub_date[:10], "%Y-%m-%d").strftime("%Y-%m-%d")
                except ValueError:
                    date = datetime.datetime.utcnow().strftime("%Y-%m-%d")
            else:
                pub_time = item.get("providerPublishTime")
                if pub_time:
                    date = datetime.datetime.utcfromtimestamp(int(pub_time)).strftime("%Y-%m-%d")
                else:
                    date = datetime.datetime.utcnow().strftime("%Y-%m-%d")
            records.append({"headline": title, "Date": date, "company": ticker})

    if not records:
        raise RuntimeError(
            "No news fetched from yfinance. Check your internet connection or ticker symbols."
        )

    # Deduplicate on headline text only — the same article often appears in
    # multiple tickers' feeds; keeping source ticker metadata from the first
    # occurrence is sufficient since company relations are inferred from text.
    df = pd.DataFrame(records).drop_duplicates(subset=["headline"])
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = fetch_news()
    print(f"Saved news headlines to: {path}")
