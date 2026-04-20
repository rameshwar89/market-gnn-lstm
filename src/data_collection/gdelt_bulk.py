"""
src/data_collection/gdelt_bulk.py
─────────────────────────────────
Bulk-download GDELT GKG v2 raw files to extract company news headlines.

This bypasses the GDELT DOC 2.0 API entirely — no rate limits, no 429 errors.
GDELT publishes raw data files every 15 minutes at predictable URLs. This
module downloads one file per day, filters for target companies, extracts
English headlines from the PAGE_TITLE XML field, and saves them in the same
CSV format the rest of the pipeline expects.

Usage (standalone):
    python src/data_collection/gdelt_bulk.py
    python src/data_collection/gdelt_bulk.py --start 2023-01-01 --end 2024-12-31

Usage (from main.py):
    python main.py --bulk-news
"""

import io
import re
import time
import zipfile
import argparse
import concurrent.futures
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import (
    COMPANIES,
    COMPANY_KEYWORDS,
    COMPANY_SECTORS,
    INDIA_CONTEXT_KEYWORDS,
    MACRO_KEYWORDS,
    SECTOR_KEYWORDS,
    TRUSTED_NEWS_DOMAINS,
)

STOCKS = COMPANIES
GDELT_V2_BASE = "http://data.gdeltproject.org/gdeltv2/"
HTTP_TIMEOUT = 60
HTTP_HEADERS = {"User-Agent": "market-gnn-lstm/1.0 (academic-research)"}

# GKG v2 tab-separated column indices
COL_DATE = 1
COL_SOURCE = 3
COL_URL = 4
COL_ORGS_V1 = 13
COL_ORGS_V2 = 14
COL_TRANSLATION = 25
COL_EXTRAS = 26
MIN_COLUMNS = 27

def _keyword_regex(keywords: set[str]) -> re.Pattern:
    alternatives = "|".join(re.escape(keyword) for keyword in sorted(keywords, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])({alternatives})(?![A-Za-z0-9])", re.I)


# Company patterns for strict headline matching
COMPANY_PATTERNS = {
    ticker: _keyword_regex(keywords)
    for ticker, keywords in COMPANY_KEYWORDS.items()
}
SECTOR_PATTERNS = {
    sector: _keyword_regex(keywords)
    for sector, keywords in SECTOR_KEYWORDS.items()
}
INDIA_CONTEXT_PATTERN = _keyword_regex(INDIA_CONTEXT_KEYWORDS)
MACRO_PATTERN = _keyword_regex(MACRO_KEYWORDS)
SECTOR_COMPANIES: dict[str, list[str]] = {}
for _company, _sector in COMPANY_SECTORS.items():
    SECTOR_COMPANIES.setdefault(_sector, []).append(_company)

# GDELT publishes files every 15 minutes. Pulling every file is expensive for a
# 3-year backfill, so sample every 3 hours instead of only one file per day.
CANDIDATE_TIMES = [
    "000000", "030000", "060000", "090000",
    "120000", "150000", "180000", "210000",
]

_TITLE_RE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.DOTALL)


def _is_likely_english(text: str) -> bool:
    """Heuristic: >80% ASCII chars suggests English."""
    if not text:
        return False
    ascii_count = sum(1 for c in text if ord(c) < 128)
    return (ascii_count / len(text)) > 0.8


def _match_companies(title: str) -> list[str]:
    """Match our target tickers strictly against the headline text."""
    return [t for t, pat in COMPANY_PATTERNS.items() if pat.search(title)]


def _trusted_source(source: str) -> bool:
    domain = str(source or "").lower().strip()
    return any(domain == trusted or domain.endswith("." + trusted) for trusted in TRUSTED_NEWS_DOMAINS)


def _match_relevant_companies(title: str, source: str) -> list[tuple[str, str, str]]:
    """
    Return (company, relevance, matched_topic) records for direct, sector, and
    macro headlines.

    Sector/macro assignment is intentionally gated by India context or a trusted
    finance/news source so broad global headlines do not get sprayed across the
    entire Indian universe.
    """
    direct = sorted(set(_match_companies(title)))
    records = [(company, "direct", "company") for company in direct]
    direct_set = set(direct)

    has_india_context = bool(INDIA_CONTEXT_PATTERN.search(title))
    source_is_trusted = _trusted_source(source)
    if not (has_india_context or source_is_trusted):
        return records

    sector_matched = False
    for sector, pattern in SECTOR_PATTERNS.items():
        if not pattern.search(title):
            continue
        sector_matched = True
        for company in SECTOR_COMPANIES.get(sector, []):
            if company not in direct_set:
                records.append((company, "sector", sector))

    if MACRO_PATTERN.search(title) and not sector_matched:
        for company in COMPANIES:
            if company not in direct_set:
                records.append((company, "macro", "india_macro"))

    deduped: dict[str, tuple[str, str, str]] = {}
    priority = {"direct": 0, "sector": 1, "macro": 2}
    for company, relevance, topic in records:
        current = deduped.get(company)
        if current is None or priority[relevance] < priority[current[1]]:
            deduped[company] = (company, relevance, topic)
    return sorted(deduped.values(), key=lambda item: (priority[item[1]], item[0], item[2]))


def _extract_title(extras: str) -> str | None:
    """Extract PAGE_TITLE from GKG Extras XML field."""
    if not extras:
        return None
    match = _TITLE_RE.search(extras)
    if match:
        title = match.group(1).strip()
        return title if len(title) >= 10 else None
    return None


def _download_gkgs(session: requests.Session, date_str: str) -> list[bytes]:
    """Download sampled GKG zips for the given YYYYMMDD date."""
    zips: list[bytes] = []
    for ts in CANDIDATE_TIMES:
        url = f"{GDELT_V2_BASE}{date_str}{ts}.gkg.csv.zip"
        try:
            resp = session.get(url, timeout=HTTP_TIMEOUT, headers=HTTP_HEADERS)
            if resp.status_code == 200:
                zips.append(resp.content)
        except requests.RequestException:
            continue
    return zips


def _parse_gkg_zip(zip_bytes: bytes, tickers: list[str]) -> list[dict]:
    """Parse a GKG zip in memory, returning matching headline records."""
    records: list[dict] = []
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for name in zf.namelist():
                if not name.endswith(".csv"):
                    continue
                with zf.open(name) as f:
                    for raw_line in f:
                        try:
                            line = raw_line.decode("utf-8", errors="replace")
                        except Exception:
                            continue

                        fields = line.rstrip("\n\r").split("\t")
                        if len(fields) < MIN_COLUMNS:
                            continue

                        # Skip translated (non-English) articles
                        if fields[COL_TRANSLATION].strip():
                            continue

                        title = _extract_title(fields[COL_EXTRAS])
                        if not title or not _is_likely_english(title):
                            continue

                        # Parse date
                        raw_date = fields[COL_DATE][:8]
                        try:
                            date_str = pd.to_datetime(raw_date, format="%Y%m%d").strftime("%Y-%m-%d")
                        except Exception:
                            continue

                        source = fields[COL_SOURCE]
                        url = fields[COL_URL]
                        matches = _match_relevant_companies(title, source)
                        if not matches:
                            continue

                        for company, relevance, topic in matches:
                            if company in tickers:
                                records.append({
                                    "headline": title,
                                    "Date": date_str,
                                    "company": company,
                                    "provider": "gdelt_bulk",
                                    "source": source,
                                    "url": url,
                                    "relevance": relevance,
                                    "topic": topic,
                                })
    except zipfile.BadZipFile:
        pass
    return records


def _load_existing(output_path: Path) -> pd.DataFrame:
    """Load existing headlines CSV (if any)."""
    if not output_path.exists():
        return pd.DataFrame(columns=["headline", "Date", "company", "provider", "source", "url"])
    df = pd.read_csv(output_path)
    if df.empty:
        return pd.DataFrame(columns=["headline", "Date", "company", "provider", "source", "url"])
    return df


def _save_combined(existing: pd.DataFrame, new_records: list[dict], output_path: Path) -> pd.DataFrame:
    """Merge new records with existing data, deduplicate, and save."""
    new_df = pd.DataFrame(new_records)
    combined = pd.concat([existing, new_df], ignore_index=True)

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


def _already_covered_dates(existing: pd.DataFrame) -> set[str]:
    """Return set of dates already covered by bulk data."""
    if existing.empty or "provider" not in existing.columns:
        return set()
    bulk = existing[existing["provider"] == "gdelt_bulk"]
    return set(bulk["Date"].astype(str).unique())


def fetch_news_bulk(
    stocks: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    force_refresh: bool = False,
) -> Path:
    """
    Bulk download GDELT GKG files to extract company news headlines.

    Downloads one raw GKG file per day from GDELT's public archive,
    filters for target companies, extracts English PAGE_TITLE headlines,
    and saves to data/raw/news_headlines.csv. Fully resumable by default.
    Pass force_refresh=True after changing the ticker universe so every date is
    reprocessed while existing headline rows are still deduplicated.
    """
    script_dir = Path(__file__).resolve().parent
    output_path = (script_dir / "../../data/raw/news_headlines.csv").resolve()
    stock_path = (script_dir / "../../data/raw/stock_prices.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tickers = [t.upper() for t in (stocks or STOCKS)]

    def _parse_tz_naive(dt_val) -> pd.Timestamp:
        """Parse any date value into a timezone-naive, midnight-aligned Timestamp."""
        ts = pd.to_datetime(dt_val)
        if getattr(ts, 'tz', None) is not None:
            ts = ts.tz_convert(None)
        return ts.normalize()

    # Resolve date range from stock data if not specified
    if start is None or end is None:
        if not stock_path.exists():
            raise FileNotFoundError(
                f"Stock data not found at {stock_path}. "
                "Run get_stock_data.py first or pass --start/--end dates."
            )
        stock_df = pd.read_csv(stock_path, usecols=["Date"])
        stock_dates = pd.to_datetime(stock_df["Date"], errors="coerce").dropna()
        range_start = _parse_tz_naive(stock_dates.min())
        range_end = _parse_tz_naive(stock_dates.max())
        
        start_date = _parse_tz_naive(start) if start else range_start
        end_date = _parse_tz_naive(end) if end else range_end
    else:
        start_date = _parse_tz_naive(start)
        end_date = _parse_tz_naive(end)

    existing = _load_existing(output_path)
    covered = set() if force_refresh else _already_covered_dates(existing)

    all_dates = pd.date_range(start_date, end_date, freq="D")
    dates_to_fetch = [d for d in all_dates if d.strftime("%Y-%m-%d") not in covered]

    if not dates_to_fetch:
        print(f"  All {len(all_dates)} dates already covered by bulk data.")
        return output_path

    print(
        f"  Bulk download: {len(dates_to_fetch)} dates to fetch "
        f"({start_date:%Y-%m-%d} -> {end_date:%Y-%m-%d}), "
        f"{len(covered)} already done"
        + (" (force refresh)" if force_refresh else "")
    )

    new_records: list[dict] = []
    def _fetch_and_parse(date):
        with requests.Session() as s:
            zips = _download_gkgs(s, date.strftime("%Y%m%d"))
            if not zips:
                return date, None
            records: list[dict] = []
            for z_bytes in zips:
                records.extend(_parse_gkg_zip(z_bytes, tickers))
            return date, records

    print(f"  Starting Stable Multi-Threaded Download (Max Workers: 10)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        future_to_date = {executor.submit(_fetch_and_parse, d): d for d in dates_to_fetch}
        for i, future in enumerate(concurrent.futures.as_completed(future_to_date), 1):
            date = future_to_date[future]
            try:
                result_date, records = future.result()
                if records is None:
                    if i % 100 == 0:
                        print(f"    [{i}/{len(dates_to_fetch)}] {date:%Y-%m-%d}: no file found")
                    continue
                
                new_records.extend(records)
                if i % 5 == 0 or i == len(dates_to_fetch):
                    print(
                        f"    [{i}/{len(dates_to_fetch)}] {date:%Y-%m-%d}: "
                        f"{len(records)} headlines (batch total: {len(new_records)})"
                    )

                if i % 7 == 0 and new_records:
                    existing = _save_combined(existing, new_records, output_path)
                    new_records.clear()
            except Exception as exc:
                print(f"    [{i}/{len(dates_to_fetch)}] {date:%Y-%m-%d} generated an exception: {exc}")

    # Final save
    if new_records:
        existing = _save_combined(existing, new_records, output_path)

    final_count = len(pd.read_csv(output_path)) if output_path.exists() else 0
    print(f"  Bulk download complete. Total headlines in file: {final_count}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bulk-download GDELT GKG data for company news headlines."
    )
    parser.add_argument("--start", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Reprocess every date even if bulk news rows already exist; duplicates are still removed.",
    )
    args = parser.parse_args()
    path = fetch_news_bulk(start=args.start, end=args.end, force_refresh=args.force_refresh)
    print(f"Saved news headlines to: {path}")
