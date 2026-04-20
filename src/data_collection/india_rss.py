"""
Fetch recent Indian market news from public RSS feeds.

This is a best-effort supplement to the historical GDELT backfill. It is meant
for recent updates from Indian business sources and skips feeds that are
unavailable instead of failing the whole pipeline.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import sys
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import (
    COMPANIES,
    COMPANY_KEYWORDS,
    COMPANY_SECTORS,
    INDIA_CONTEXT_KEYWORDS,
    MACRO_KEYWORDS,
    SECTOR_KEYWORDS,
)

HTTP_TIMEOUT = 30
HTTP_HEADERS = {"User-Agent": "market-gnn-lstm/1.0 (rss-research)"}

RSS_FEEDS = {
    "economic_times_markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "economic_times_industry": "https://economictimes.indiatimes.com/industry/rssfeeds/13352306.cms",
    "economic_times_economy": "https://economictimes.indiatimes.com/news/economy/rssfeeds/1373380680.cms",
    "the_hindu_business": "https://www.thehindu.com/business/feeder/default.rss",
    "businessline_markets": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
    "businessline_companies": "https://www.thehindubusinessline.com/companies/feeder/default.rss",
    "businessline_economy": "https://www.thehindubusinessline.com/economy/feeder/default.rss",
    "moneycontrol_latest": "https://www.moneycontrol.com/rss/latestnews.xml",
    "moneycontrol_business": "https://www.moneycontrol.com/rss/business.xml",
    "moneycontrol_markets": "https://www.moneycontrol.com/rss/marketreports.xml",
}


def _keyword_regex(keywords: set[str]) -> re.Pattern:
    alternatives = "|".join(re.escape(keyword) for keyword in sorted(keywords, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])({alternatives})(?![A-Za-z0-9])", re.I)


COMPANY_PATTERNS = {ticker: _keyword_regex(keywords) for ticker, keywords in COMPANY_KEYWORDS.items()}
SECTOR_PATTERNS = {sector: _keyword_regex(keywords) for sector, keywords in SECTOR_KEYWORDS.items()}
INDIA_CONTEXT_PATTERN = _keyword_regex(INDIA_CONTEXT_KEYWORDS)
MACRO_PATTERN = _keyword_regex(MACRO_KEYWORDS)
SECTOR_COMPANIES: dict[str, list[str]] = {}
for _company, _sector in COMPANY_SECTORS.items():
    SECTOR_COMPANIES.setdefault(_sector, []).append(_company)


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    return BeautifulSoup(text, "html.parser").get_text(" ", strip=True)


def _parse_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except Exception:
        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(parsed):
            return None
        return parsed.tz_convert(None).date().isoformat()


def _match_relevant_companies(text: str) -> list[tuple[str, str, str]]:
    direct = sorted({ticker for ticker, pattern in COMPANY_PATTERNS.items() if pattern.search(text)})
    records = [(company, "direct", "company") for company in direct]
    direct_set = set(direct)

    if not INDIA_CONTEXT_PATTERN.search(text) and not direct:
        return records

    sector_matched = False
    for sector, pattern in SECTOR_PATTERNS.items():
        if not pattern.search(text):
            continue
        sector_matched = True
        for company in SECTOR_COMPANIES.get(sector, []):
            if company not in direct_set:
                records.append((company, "sector", sector))

    if MACRO_PATTERN.search(text) and not sector_matched:
        for company in COMPANIES:
            if company not in direct_set:
                records.append((company, "macro", "india_macro"))

    priority = {"direct": 0, "sector": 1, "macro": 2}
    best: dict[str, tuple[str, str, str]] = {}
    for company, relevance, topic in records:
        current = best.get(company)
        if current is None or priority[relevance] < priority[current[1]]:
            best[company] = (company, relevance, topic)
    return sorted(best.values(), key=lambda item: (priority[item[1]], item[0], item[2]))


def _iter_rss_items(feed_xml: bytes) -> list[dict]:
    try:
        root = ET.fromstring(feed_xml)
        items = root.findall(".//item")
    except Exception:
        return []
        
    parsed_items = []
    for item in items:
        title = _clean_text(item.findtext("title"))
        description = _clean_text(item.findtext("description"))
        link = (item.findtext("link") or "").strip()
        date = _parse_date(item.findtext("pubDate") or item.findtext("published"))
        if not title or not date:
            continue
        parsed_items.append({
            "title": title,
            "description": description,
            "link": link,
            "date": date,
        })
    return parsed_items


def _load_existing(output_path: Path) -> pd.DataFrame:
    if not output_path.exists():
        return pd.DataFrame(columns=["headline", "Date", "company", "provider", "source", "url", "relevance", "topic"])
    return pd.read_csv(output_path)


def _save_combined(existing: pd.DataFrame, records: list[dict], output_path: Path) -> pd.DataFrame:
    if not records:
        return existing
    combined = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)
    for col in ["headline", "Date", "company", "provider", "source", "url", "relevance", "topic"]:
        if col not in combined.columns:
            combined[col] = ""
    combined["headline"] = combined["headline"].astype(str).str.strip()
    combined["company"] = combined["company"].astype(str).str.upper().str.strip()
    combined = combined[combined["headline"].ne("")]
    combined = combined[combined["company"].isin(COMPANIES)]
    combined = (
        combined.drop_duplicates(subset=["headline", "Date", "company"], keep="first")
        .sort_values(["Date", "company", "headline"])
        .reset_index(drop=True)
    )
    combined.to_csv(output_path, index=False)
    return combined


def fetch_india_rss_news(feeds: dict[str, str] | None = None, workers: int = 15) -> Path:
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected_feeds = feeds or RSS_FEEDS
    all_records: list[dict] = []
    
    def _fetch_one_feed(source_name, url):
        with requests.Session() as session:
            try:
                response = session.get(url, timeout=HTTP_TIMEOUT, headers=HTTP_HEADERS)
                response.raise_for_status()
                items = _iter_rss_items(response.content)
            except Exception as exc:
                print(f"  {source_name}: skipped ({exc})")
                return []

            matched_count = 0
            feed_records = []
            for item in items:
                text = f"{item['title']} {item['description']}"
                for company, relevance, topic in _match_relevant_companies(text):
                    feed_records.append({
                        "headline": item["title"],
                        "Date": item["date"],
                        "company": company,
                        "provider": "india_rss",
                        "source": source_name,
                        "url": item["link"],
                        "relevance": relevance,
                        "topic": topic,
                    })
                    matched_count += 1
            print(f"  {source_name}: {matched_count} matched company-news rows")
            return feed_records

    print(f"  Fetching RSS feeds in parallel (workers={workers})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_fetch_one_feed, name, url): name for name, url in selected_feeds.items()}
        for future in concurrent.futures.as_completed(futures):
            all_records.extend(future.result())

    existing = _load_existing(output_path)
    combined = _save_combined(existing, all_records, output_path)
    print(f"  RSS complete. Added candidates: {len(all_records)} | total rows: {len(combined)}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch recent Indian market RSS news.")
    parser.add_argument("--workers", type=int, default=15, help="Number of parallel threads")
    args = parser.parse_args()
    path = fetch_india_rss_news(workers=args.workers)
    print(f"Saved news headlines to: {path}")
